import ast
import subprocess
import sys
import tempfile
import asyncio
import os
import logging
import json
import re
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Any, List, Optional

import httpx

from app.config.settings import settings
from app.core.internal_sdk_auth import issue_sdk_task_token
from app.services.agent.sandbox_slot_limiter import SandboxSlotLimiter

logger = logging.getLogger(__name__)

# Allowlist imports — chỉ các module này được phép trong model-generated code
ALLOWED_IMPORTS = {
    "json", "re", "math", "datetime", "collections",
    "itertools", "functools", "pathlib", "typing",
    "asyncio", "os", "app.sdk",  # only the public SDK package is importable
}

# Blocked built-ins và call patterns — reject ngay nếu xuất hiện trong AST
BLOCKED_CALLS = {
    "eval", "exec", "compile", "__import__",
    "open",   # filesystem access phải qua STATE_DIR, không phải bare open()
    "breakpoint", "input", "getattr", "setattr", "vars", "globals", "locals", "dir",
}

# Blocked dangerous OS attributes/methods — ngăn chặn toàn bộ các lệnh can thiệp hệ điều hành
BLOCKED_OS_ATTRIBUTES = {
    "system", "popen", "Popen", "spawn", "spawnl", "spawnv", "spawnlp", "spawnvp",
    "spawnle", "spawnve", "spawnlpe", "spawnvpe", "execl", "execv", "execle", "execve",
    "execlp", "execvp", "execlpe", "execvpe", "create_subprocess_exec", "create_subprocess_shell",
    "remove", "unlink", "rmdir", "removedirs", "rename", "replace", "chmod", "chown",
    "kill", "killpg", "fork", "forkpty", "posix_spawn", "posix_spawnp",
    "symlink", "link", "listdir", "scandir", "walk", "open", "stat", "lstat",
    "readlink", "symlink_to", "hardlink_to", "lstat",
}

@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    returncode: int
    # Phase 2 settlement reported by the runner:
    # completed | timed_out | cancelled | killed | failed
    settlement: str = "completed"

class ASTValidator(ast.NodeVisitor):
    """
    Validate model-generated code trước khi execute.
    Chạy trên AST tree — không thể bị bypass bằng string tricks.
    """
    def __init__(self):
        self.errors: List[str] = []

    def _is_allowed(self, module_name: str) -> bool:
        if not module_name:
            return False
        top = module_name.split(".")[0]
        return (
            module_name in ALLOWED_IMPORTS
            or (top in ALLOWED_IMPORTS and top != "app")
            or module_name == "app.sdk"
        )

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            if not self._is_allowed(alias.name):
                self.errors.append(f"Blocked import: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if not self._is_allowed(node.module or ""):
            self.errors.append(f"Blocked import: {node.module}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        # Detect bare calls: eval(...), exec(...), open(...)
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            self.errors.append(f"Blocked call: {node.func.id}()")
        # Detect attribute calls: os.system(...), subprocess.run(...)
        if isinstance(node.func, ast.Attribute):
            full = f"{getattr(node.func.value, 'id', '?')}.{node.func.attr}"
            attr = node.func.attr
            # Block dangerous OS and system operations
            if attr in BLOCKED_OS_ATTRIBUTES:
                self.errors.append(f"Blocked call: {full}()")
            # Block run and call specifically on subprocess-like prefix objects
            elif attr in {"run", "call"} and getattr(node.func.value, 'id', '?') in {"subprocess", "sp"}:
                self.errors.append(f"Blocked call: {full}()")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if node.id in {"sys", "__builtins__", "__loader__"}:
            self.errors.append(f"Blocked name: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith("__"):
            self.errors.append(f"Blocked dunder attribute: {node.attr}")
        self.generic_visit(node)

def validate_code(code: str) -> List[str]:
    """
    Parse và validate code bằng AST.
    Trả về list errors — empty list = code hợp lệ.
    Phải gọi TRƯỚC khi execute, không phải sau.
    """
    # Bọc tạm thời code vào hàm async để cho phép cú pháp 'await' ở mức top-level
    validation_code = "async def __validation_main():\n" + "\n".join("    " + line for line in code.splitlines())
    try:
        tree = ast.parse(validation_code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    validator = ASTValidator()
    validator.visit(tree)
    return validator.errors

def to_posix_mount_path(path_str: str) -> str:
    r"""
    Convert Windows path (e.g. C:\path\to\dir) to POSIX-compatible format for Docker volume mount (e.g. /c/path/to/dir)
    """
    path_str = os.path.abspath(path_str)
    match = re.match(r'^([a-zA-Z]):(.*)', path_str)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace('\\', '/')
        return f"/{drive}{rest}"
    return path_str.replace('\\', '/')

def _classify_docker_error(returncode: int, stdout: str, stderr: str) -> ExecutionResult:
    stderr_lower = stderr.lower()
    if "cannot connect to the docker daemon" in stderr_lower or "docker daemon is not running" in stderr_lower:
        return ExecutionResult(stdout=stdout, stderr=f"DockerDaemonError: {stderr.strip()}", returncode=-3)
    if "unknown runtime" in stderr_lower:
        return ExecutionResult(stdout=stdout, stderr=f"DockerRuntimeError: {stderr.strip()}", returncode=-3)
    if "unable to find image" in stderr_lower or "repository does not exist" in stderr_lower or "pull access denied" in stderr_lower:
        return ExecutionResult(stdout=stdout, stderr=f"DockerImageError: {stderr.strip()}", returncode=-3)
    if "permission denied" in stderr_lower:
        return ExecutionResult(stdout=stdout, stderr=f"DockerPermissionError: {stderr.strip()}", returncode=-3)
    
    if returncode in {125, 126, 127}:
        return ExecutionResult(stdout=stdout, stderr=f"DockerEngineError: {stderr.strip()}", returncode=-3)
        
    return ExecutionResult(stdout=stdout, stderr=stderr, returncode=returncode)

# Phase 2: one shared httpx client per event loop for runner calls
# (connection pooling; a client must never cross loops). Keyed by the loop
# object itself — never by id(loop), whose value can be recycled after the
# loop is garbage-collected and would resurrect a dead-loop client.
_RUNNER_CLIENTS: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}
_PENDING_CANCEL_POSTS: set[asyncio.Task] = set()


def _get_runner_http_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    # Prune buckets of closed loops so the registry cannot grow unboundedly
    # in long-lived test/dev processes with many short-lived loops.
    for stale_loop in [item for item in _RUNNER_CLIENTS if item.is_closed()]:
        _RUNNER_CLIENTS.pop(stale_loop, None)
    client = _RUNNER_CLIENTS.get(loop)
    if client is None:
        client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            timeout=httpx.Timeout(connect=10.0, read=130.0, write=10.0, pool=10.0),
        )
        _RUNNER_CLIENTS[loop] = client
    return client


async def _post_runner_cancel(client: httpx.AsyncClient, task_id: str, headers: dict) -> None:
    """POST /cancel/{task_id} — explicit kill fallback (Phase 2)."""
    try:
        runner_url = settings.SANDBOX_RUNNER_URL.rstrip("/")
        await client.post(
            f"{runner_url}/cancel/{task_id}", headers=headers, timeout=5.0
        )
    except Exception:
        logger.debug(
            "Runner cancel fallback failed task_id=%s", task_id, exc_info=True
        )


def _is_cancel_requested(cancel_event: Any) -> bool:
    """Accept asyncio.Event or CancellationController-like objects."""
    if cancel_event is None:
        return False
    flag = getattr(cancel_event, "is_cancelled", None)
    if flag is not None:
        return bool(flag() if callable(flag) else flag)
    is_set = getattr(cancel_event, "is_set", None)
    return bool(is_set()) if callable(is_set) else False


def _cancel_waiter(cancel_event: Any) -> asyncio.Task:
    return asyncio.create_task(cancel_event.wait())


class SandboxExecutor:
    def __init__(self, task_id: str, state_dir: Path, project_id: Optional[str] = None, user_id: Optional[str] = None, evidence_dir: Optional[Path] = None):
        self.task_id = task_id
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_id = project_id
        self.user_id = user_id
        self.evidence_dir = Path(evidence_dir) if evidence_dir else self.state_dir
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

    async def execute(
        self,
        code: str,
        timeout: int = 60,
        turn_number: int = 1,
        cancel_event: Any = None,
    ) -> ExecutionResult:
        """
        Execute model-generated Python code trong sandbox.
        AST validation chạy TRƯỚC subprocess — không bao giờ execute code chưa được validate.

        Phase 2: ``cancel_event`` (asyncio.Event or CancellationController)
        makes runner execution stop promptly — the in-flight HTTP request is
        aborted and ``POST /cancel/{task_id}`` is fired as the explicit
        fallback, and the sandbox slot is always released in ``finally``.
        """
        if _is_cancel_requested(cancel_event):
            return ExecutionResult(
                "", "Sandbox execution cancelled.", -4, settlement="cancelled"
            )

        # Bước 1: AST validation — reject sớm, không tốn subprocess
        errors = validate_code(code)
        if errors:
            return ExecutionResult(
                stdout="",
                stderr="\n".join(errors),
                returncode=2,  # 2 = validation failure (phân biệt với runtime error)
            )

        # Bước 2: Wrap code với SDK imports và state dir injection
        wrapped_code = self._wrap_with_sdk(code)

        if settings.SANDBOX_RUNTIME == "runner":
            if not settings.SANDBOX_RUNNER_URL or not settings.SANDBOX_RUNNER_TOKEN:
                return ExecutionResult("", "Sandbox runner is not configured.", -3)
            if not settings.INTERNAL_SDK_BASE_URL or not settings.INTERNAL_SDK_TOKEN_SECRET:
                return ExecutionResult("", "Internal SDK is not configured.", -3)
            if not self.project_id or not self.user_id:
                return ExecutionResult("", "Task ownership context is required for runner execution.", -3)
            limiter = SandboxSlotLimiter()
            try:
                slot_id = await asyncio.to_thread(limiter.acquire, self.user_id, self.task_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unable to acquire sandbox execution slot task_id=%s", self.task_id)
                return ExecutionResult("", "Sandbox capacity service unavailable.", -3, settlement="failed")
            if slot_id is None:
                return ExecutionResult("", "Sandbox execution capacity reached; retry shortly.", 429)
            exec_task: asyncio.Task | None = None
            headers = {
                "Content-Type": "application/json",
                "X-Runner-Token": settings.SANDBOX_RUNNER_TOKEN,
            }
            try:
                if _is_cancel_requested(cancel_event):
                    return ExecutionResult(
                        "", "Sandbox execution cancelled.", -4, settlement="cancelled"
                    )
                sdk_token = issue_sdk_task_token(
                    task_id=uuid.UUID(self.task_id),
                    user_id=uuid.UUID(self.user_id),
                    project_id=uuid.UUID(self.project_id),
                    turn_number=turn_number,
                )
                payload = {
                    "task_id": self.task_id,
                    "turn_number": turn_number,
                    "script": wrapped_code,
                    "timeout_seconds": min(max(int(timeout), 1), settings.SANDBOX_RUNNER_TIMEOUT_SECONDS),
                    "sdk_url": settings.INTERNAL_SDK_BASE_URL,
                    "sdk_token": sdk_token,
                }
                client = _get_runner_http_client()
                exec_task = asyncio.create_task(
                    client.post(
                        f"{settings.SANDBOX_RUNNER_URL.rstrip('/')}/exec",
                        json=payload,
                        headers=headers,
                        timeout=settings.SANDBOX_RUNNER_TIMEOUT_SECONDS + 10,
                    )
                )
                cancel_task = (
                    _cancel_waiter(cancel_event) if cancel_event is not None else None
                )
                try:
                    if cancel_task is not None:
                        done, _pending = await asyncio.wait(
                            {exec_task, cancel_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    else:
                        await exec_task
                        done = {exec_task}
                finally:
                    if cancel_task is not None and not cancel_task.done():
                        cancel_task.cancel()
                if cancel_task is not None and cancel_task in done and exec_task not in done:
                    # Cancellation won: abort the HTTP call and explicitly
                    # tell the runner to kill the process group.
                    exec_task.cancel()
                    cancel_post = asyncio.create_task(
                        _post_runner_cancel(client, self.task_id, headers)
                    )
                    await asyncio.gather(exec_task, return_exceptions=True)
                    try:
                        await asyncio.wait_for(asyncio.shield(cancel_post), timeout=5.0)
                    except Exception:
                        pass
                    return ExecutionResult(
                        "", "Sandbox execution cancelled.", -4, settlement="cancelled"
                    )
                response = exec_task.result()
                if response.status_code != 200:
                    raise RuntimeError(f"runner HTTP {response.status_code}")
                result = response.json()
                settlement = str(result.get("settlement") or "completed")
                if settlement in {"cancelled", "killed"}:
                    returncode = -4
                elif settlement == "timed_out":
                    returncode = -1
                else:
                    returncode = int(result.get("returncode", -3))
                return ExecutionResult(
                    stdout=str(result.get("stdout", "")),
                    stderr=str(result.get("stderr", "")),
                    returncode=returncode,
                    settlement=settlement,
                )
            except asyncio.CancelledError:
                # Outer task cancelled (ASGI disconnect/graceful abort): the
                # HTTP request may still be open, so fire the explicit runner
                # cancel endpoint and drop the in-flight request.
                if exec_task is not None and not exec_task.done():
                    exec_task.cancel()
                try:
                    client = _get_runner_http_client()
                except RuntimeError:
                    client = None
                if client is not None:
                    pending = asyncio.create_task(
                        _post_runner_cancel(client, self.task_id, headers)
                    )
                    _PENDING_CANCEL_POSTS.add(pending)
                    pending.add_done_callback(_PENDING_CANCEL_POSTS.discard)
                raise
            except Exception as exc:
                logger.exception("Sandbox runner request failed task_id=%s", self.task_id)
                return ExecutionResult("", f"Sandbox runner unavailable: {type(exc).__name__}", -3, settlement="failed")
            finally:
                # Shielded: the slot release must run even when the awaiting
                # task was cancelled (the worker thread completes it).
                try:
                    await asyncio.shield(
                        asyncio.to_thread(limiter.release, self.user_id, slot_id)
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Unable to release sandbox execution slot task_id=%s", self.task_id)

        if settings.SANDBOX_RUNTIME == "docker":
            # Pre-flight check: Docker daemon online and runtime registration
            try:
                proc_info = await asyncio.create_subprocess_exec(
                    "docker", "info", "--format", "{{json .Runtimes}}",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout_info, stderr_info = await proc_info.communicate()
                if proc_info.returncode != 0:
                    err_msg = stderr_info.decode().strip()
                    logger.error(f"Docker is not running or available: {err_msg}")
                    return ExecutionResult(
                        stdout="",
                        stderr=f"DockerDaemonError: Cannot connect to the Docker daemon. Detail: {err_msg}",
                        returncode=-3
                    )
                # Verify runtime if configured
                if settings.SANDBOX_DOCKER_RUNTIME:
                    runtimes = {}
                    try:
                        runtimes = json.loads(stdout_info.decode().strip())
                    except Exception:
                        stdout_str = stdout_info.decode().strip()
                        if settings.SANDBOX_DOCKER_RUNTIME not in stdout_str:
                            return ExecutionResult(
                                stdout="",
                                stderr=f"DockerRuntimeError: Docker runtime '{settings.SANDBOX_DOCKER_RUNTIME}' is not configured in Docker daemon.",
                                returncode=-3
                            )
                    if settings.SANDBOX_DOCKER_RUNTIME and settings.SANDBOX_DOCKER_RUNTIME not in runtimes:
                        return ExecutionResult(
                            stdout="",
                            stderr=f"DockerRuntimeError: Docker runtime '{settings.SANDBOX_DOCKER_RUNTIME}' is not configured in Docker daemon. Available: {list(runtimes.keys())}",
                            returncode=-3
                        )
            except FileNotFoundError:
                return ExecutionResult(
                    stdout="",
                    stderr="DockerCLIError: 'docker' command line tool not found in host PATH.",
                    returncode=-3
                )

            # Write script to state_dir so it is accessible inside container mount
            script_filename = f"script_{uuid.uuid4().hex}.py"
            script_path = self.state_dir / script_filename
            try:
                script_path.write_text(wrapped_code, encoding="utf-8")

                app_source = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
                app_source_posix = to_posix_mount_path(app_source)
                state_dir_posix = to_posix_mount_path(self.state_dir)
                evidence_dir_posix = to_posix_mount_path(self.evidence_dir)
                script_path_posix = f"/workspace/{script_filename}"

                docker_args = [
                    "run", "--rm",
                    "--network", settings.SANDBOX_DOCKER_NETWORK,
                    "--memory", settings.SANDBOX_MEMORY,
                    "--cpus", str(settings.SANDBOX_CPU),
                    "--user", settings.SANDBOX_USER,
                    "--read-only",
                    "--tmpfs", "/tmp",
                    "--cap-drop=ALL",
                    "--security-opt", "no-new-privileges:true",
                    "--pids-limit", "50",
                    # Never bind-mount the backend root: it contains local .env secrets.
                    "-v", f"{app_source_posix}:/app:ro",
                    "-v", f"{state_dir_posix}:/workspace:rw,noexec",
                    "-v", f"{evidence_dir_posix}:/evidence:rw,noexec",
                    "-w", "/app",
                    "-e", "PYTHONPATH=/app",
                    "-e", "STATE_DIR=/workspace",
                    "-e", "SAC_EVIDENCE_DIR=/evidence",
                    # Sandbox output is captured for the chat transcript. Keep SQL
                    # echo disabled so Unicode query parameters cannot break the
                    # container's output stream or flood the execution log.
                    "-e", "APP_DEBUG=false",
                    "-e", "PYTHONIOENCODING=utf-8:backslashreplace",
                    "-e", f"TASK_ID={self.task_id}",
                    "-e", f"TURN_NUMBER={turn_number}",
                    "-e", f"PROJECT_ID={self.project_id or ''}",
                ]
                if settings.SANDBOX_DOCKER_RUNTIME:
                    docker_args.extend(["--runtime", settings.SANDBOX_DOCKER_RUNTIME])

                docker_args.extend([
                    settings.SANDBOX_DOCKER_IMAGE,
                    "python", script_path_posix
                ])

                logger.info(f"Running sandbox in Docker: docker {' '.join(docker_args)}")
                
                # Execute asynchronously
                proc = await asyncio.create_subprocess_exec(
                    "docker", *docker_args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=settings.SANDBOX_DOCKER_TIMEOUT
                    )
                    stdout_str = stdout_bytes.decode(errors="replace")
                    stderr_str = stderr_bytes.decode(errors="replace")
                    returncode = proc.returncode
                    
                    return _classify_docker_error(returncode, stdout_str, stderr_str)
                except asyncio.TimeoutError:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return ExecutionResult(
                        stdout="",
                        stderr=f"TimeoutExpired: Sandbox container execution timed out after {settings.SANDBOX_DOCKER_TIMEOUT} seconds",
                        returncode=-1
                    )
            finally:
                if script_path.exists():
                    try:
                        script_path.unlink()
                    except Exception:
                        pass
        else:
            # Write to temp file (Windows requires delete=False during write because subprocess needs to open it)
            fd, script_path = tempfile.mkstemp(suffix='.py', text=True)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(wrapped_code)

                project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

                # Prefer the HTTP SDK client in the subprocess: importing the
                # service-backed SDK pulls the whole LLM gateway chain
                # (~10s on Windows) into every turn, while the API process
                # is already warm. Falls back to in-process imports when a
                # task token cannot be issued (missing ownership context).
                sdk_env: dict[str, str] = {}
                if self.user_id and self.project_id:
                    try:
                        sdk_token = issue_sdk_task_token(
                            task_id=uuid.UUID(self.task_id),
                            user_id=uuid.UUID(self.user_id),
                            project_id=uuid.UUID(self.project_id),
                            turn_number=turn_number,
                        )
                        sdk_base_url = (
                            settings.INTERNAL_SDK_BASE_URL
                            or f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/api/v1/internal/sdk"
                        ).rstrip("/")
                        sdk_env = {
                            "SAC_SDK_URL": sdk_base_url,
                            "SAC_SDK_TOKEN": sdk_token,
                        }
                    except Exception:
                        logger.debug(
                            "Local sandbox SDK token unavailable; "
                            "falling back to in-process SDK imports",
                            exc_info=True,
                        )

                def run_subprocess():
                    try:
                        custom_env = {
                            key: os.environ[key]
                            for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT")
                            if key in os.environ
                        }
                        custom_env.update({
                            "PYTHONPATH": project_root,
                            "STATE_DIR": str(self.state_dir),
                            # The subprocess is isolated from the API's debug
                            # environment; SQL echo logs Vietnamese query values
                            # and can fail on Windows' legacy console encoding.
                            "APP_DEBUG": "false",
                            "PYTHONIOENCODING": "utf-8:backslashreplace",
                            "PYTHONUTF8": "1",
                            "TASK_ID": self.task_id,
                            "TURN_NUMBER": str(turn_number),
                            "PROJECT_ID": self.project_id or "",
                            "SAC_EVIDENCE_DIR": str(self.evidence_dir),
                        })
                        custom_env.update(sdk_env)
                        return subprocess.run(
                            [sys.executable, script_path],
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=timeout,
                            env=custom_env
                        )
                    except subprocess.TimeoutExpired as e:
                        stdout_str = e.stdout.decode() if e.stdout else ""
                        stderr_str = e.stderr.decode() if e.stderr else f"TimeoutExpired: Command timed out after {timeout} seconds"
                        return subprocess.CompletedProcess(
                            args=e.cmd,
                            returncode=-1,
                            stdout=stdout_str,
                            stderr=stderr_str
                        )
                    except Exception as e:
                        return subprocess.CompletedProcess(
                            args=["python", script_path],
                            returncode=-2,
                            stdout="",
                            stderr=f"SubprocessError: {str(e)}"
                        )

                result = await asyncio.to_thread(run_subprocess)

                return ExecutionResult(
                    stdout=result.stdout or "",
                    stderr=result.stderr or "",
                    returncode=result.returncode,
                )
            finally:
                try:
                    os.unlink(script_path)
                except Exception:
                    pass

    def _wrap_with_sdk(self, code: str) -> str:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        indented_code = "\n".join("    " + line for line in code.splitlines())
        return f"""
import sys
import os
import asyncio

if os.path.exists("/app"):
    sys.path.insert(0, "/app")
else:
    sys.path.insert(0, r"{project_root}")

try:
    from app.sdk import sdk
except ImportError:
    sdk = None

from pathlib import Path
import json

STATE_DIR = Path(os.environ.get("STATE_DIR", r"{self.state_dir}"))
STATE_DIR = STATE_DIR.resolve()

# Constrain Path-based file access to this task's workspace. Trusted retrieval
# artifacts are mounted separately for the SDK and are not readable by generated code.
_original_path_methods = {{
    name: getattr(Path, name)
    for name in ("open", "iterdir", "glob", "rglob", "exists", "is_file", "is_dir", "is_symlink")
}}

def _safe_workspace_path(path):
    resolved = Path(path).resolve()
    if resolved != STATE_DIR and STATE_DIR not in resolved.parents:
        raise PermissionError("Path is outside this task workspace")
    return resolved

def _guard_path_method(name):
    original = _original_path_methods[name]
    def guarded(self, *args, **kwargs):
        _safe_workspace_path(self)
        return original(self, *args, **kwargs)
    return guarded

for _path_method in _original_path_methods:
    setattr(Path, _path_method, _guard_path_method(_path_method))

async def __async_sandbox_main():
{indented_code}

if __name__ == "__main__":
    asyncio.run(__async_sandbox_main())
"""
