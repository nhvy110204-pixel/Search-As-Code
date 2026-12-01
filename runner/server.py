from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import secrets
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
RUNNER_TOKEN = os.environ.get("SANDBOX_RUNNER_TOKEN", "")
WORKSPACE_ROOT = Path(os.environ.get("SANDBOX_WORKSPACE_ROOT", "/workspace")).resolve()
MAX_CODE_BYTES = 256_000


class ExecRequest(BaseModel):
    task_id: uuid.UUID
    turn_number: int = Field(ge=1, le=100)
    script: str = Field(min_length=1, max_length=MAX_CODE_BYTES)
    timeout_seconds: int = Field(default=60, ge=1, le=120)
    sdk_url: str = Field(min_length=8, max_length=500)
    sdk_token: str = Field(min_length=20, max_length=4096)


def _require_runner_token(token: str | None) -> None:
    if not RUNNER_TOKEN or not token or not hmac.compare_digest(token, RUNNER_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/exec")
async def execute(payload: ExecRequest, x_runner_token: str | None = Header(default=None)):
    _require_runner_token(x_runner_token)
    if not re.fullmatch(r"https?://[a-zA-Z0-9._:-]+(?:/[a-zA-Z0-9._/-]*)?", payload.sdk_url):
        raise HTTPException(status_code=422, detail="Invalid SDK endpoint")
    task_dir = (WORKSPACE_ROOT / str(payload.task_id)).resolve()
    if WORKSPACE_ROOT not in task_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid task workspace")
    task_dir.mkdir(parents=True, exist_ok=True)
    script_path = task_dir / f"runner_{payload.turn_number}_{secrets.token_hex(8)}.py"
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(task_dir),
        "PYTHONPATH": "/app",
        "STATE_DIR": str(task_dir),
        "TASK_ID": str(payload.task_id),
        "TURN_NUMBER": str(payload.turn_number),
        "SAC_SDK_URL": payload.sdk_url.rstrip("/"),
        "SAC_SDK_TOKEN": payload.sdk_token,
    }
    script_path.write_text(payload.script, encoding="utf-8")
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(script_path),
            cwd=str(task_dir), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), payload.timeout_seconds)
            return {
                "stdout": stdout.decode(errors="replace")[-100_000:],
                "stderr": stderr.decode(errors="replace")[-100_000:],
                "returncode": proc.returncode,
            }
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return {"stdout": "", "stderr": "Sandbox execution timed out.", "returncode": -1}
    finally:
        script_path.unlink(missing_ok=True)

