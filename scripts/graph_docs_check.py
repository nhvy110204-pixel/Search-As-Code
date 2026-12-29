import argparse
import ast
import collections
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
GRAPH = ROOT / "docs" / "graph"
GENERATED_MD = ["reference-env.md", "reference-routes.md", "reference-tables.md", "reference-tests.md", "reference-tools.md"]
GENERATED_JSON = "graph.json"

SPECIFIC = {
    "main.py": "01",
    "app_environment.py": "01",
    "app/__init__.py": "19",
    "app/services/agent/steps/memory_extractor.py": "15",
    "app/services/agent/tools/catalog/memory.py": "15",
    "app/services/agent/tools/catalog/sandbox.py": "17",
    "app/services/chat/stage_timing.py": "18",
    "app/api/controllers/admin_runtime_config.py": "01",
    "app/api/controllers/user_llm_keys.py": "08",
    "app/tasks/celery_app.py": "01",
}
PREFIX = [
    ("app/config/", "01"), ("app/api/routes/", "01"), ("app/services/admin/", "01"),
    ("app/services/user/user_llm_key_service.py", "08"), ("app/services/user/llm_key_resolver.py", "08"),
    ("app/core/llm/", "08"), ("app/services/llm/", "08"), ("app/core/llm_factory.py", "08"), ("app/core/encryption.py", "08"), ("app/core/rate_limiter.py", "08"),
    ("app/api/controllers/auth.py", "02"), ("app/api/controllers/users.py", "02"), ("app/api/controllers/settings.py", "02"),
    ("app/api/controllers/usage.py", "02"), ("app/api/dependencies/", "02"), ("app/core/security.py", "02"), ("app/core/internal_sdk_auth.py", "02"),
    ("app/services/user/", "02"),
    ("app/models/user.py", "02"), ("app/models/user_preference.py", "02"), ("app/models/auth_refresh_token.py", "02"),
    ("app/repositories/user.py", "02"), ("app/repositories/user_preference.py", "02"),
    ("app/schemas/dto/user.py", "02"), ("app/schemas/dto/settings.py", "02"),
    ("app/models/api_key.py", "02"), ("app/repositories/api_key.py", "02"),
    ("app/schemas/dto/usage.py", "02"), ("app/services/settings/settings_service.py", "02"),
    ("app/models/system_config.py", "01"), ("app/repositories/system_config.py", "01"), ("app/schemas/dto/runtime_config.py", "01"),
    ("app/services/project/", "03"), ("app/services/document/", "03"),
    ("app/api/controllers/project.py", "03"), ("app/api/controllers/document.py", "03"), ("app/api/controllers/document_chunk.py", "03"),
    ("app/models/project.py", "03"), ("app/models/document.py", "03"), ("app/models/document_chunk_link.py", "03"),
    ("app/repositories/project.py", "03"), ("app/repositories/document.py", "03"), ("app/repositories/document_chunk.py", "03"), ("app/repositories/document_chunk_link.py", "03"),
    ("app/schemas/dto/project.py", "03"), ("app/schemas/dto/document.py", "03"), ("app/schemas/dto/document_chunk.py", "03"),
    ("app/rag/ingestion/", "04"), ("app/services/rag/ingestion/", "04"), ("app/api/controllers/ingestion.py", "04"),
    ("app/models/ingestion_task.py", "04"), ("app/repositories/ingestion_task.py", "04"), ("app/schemas/dto/ingestion.py", "04"),
    ("app/rag/parsing/", "05"),
    ("app/rag/embeddings/", "06"), ("app/core/qdrant.py", "06"), ("app/services/rag/document_chunk_embedding.py", "06"), ("app/schemas/dto/chunk_embedding.py", "06"),
    ("app/services/rag/", "07"), ("app/services/search/", "07"),
    ("app/api/controllers/search.py", "07"), ("app/api/controllers/source_preview.py", "07"),
    ("app/sdk/low_level/retrieval.py", "07"), ("app/sdk/low_level/retrieval_fanout.py", "07"),
    ("app/sdk/low_level/retrieval_outline.py", "07"), ("app/sdk/low_level/retrieval_search.py", "07"),
    ("app/shared/retrieval_artifacts.py", "07"), ("app/schemas/dto/search.py", "07"), ("app/schemas/dto/source.py", "07"),
    ("app/api/controllers/llm_catalog.py", "08"), ("app/api/controllers/llm_discovery.py", "08"), ("app/api/controllers/models.py", "08"),
    ("app/models/user_llm_key.py", "08"), ("app/models/llm_usage_call.py", "08"), ("app/repositories/user_llm_key.py", "08"),
    ("app/schemas/dto/llm_catalog.py", "08"), ("app/schemas/dto/llm_discovery.py", "08"), ("app/schemas/dto/models.py", "08"), ("app/schemas/dto/user_llm_key.py", "08"),
    ("app/services/chat/", "09"), ("app/api/controllers/chat.py", "09"), ("app/api/controllers/chat_message.py", "09"), ("app/api/controllers/chat_session.py", "09"),
    ("app/models/chat_message.py", "09"), ("app/models/chat_session.py", "09"), ("app/models/chat_stream_event.py", "09"), ("app/models/chat_stream_run.py", "09"),
    ("app/models/chat_history_checkpoint.py", "09"), ("app/models/session_event.py", "09"), ("app/models/session_event_archive.py", "09"),
    ("app/models/session_input.py", "09"), ("app/models/message_feedback.py", "09"),
    ("app/repositories/chat_message.py", "09"), ("app/repositories/chat_session.py", "09"), ("app/repositories/chat_stream_event.py", "09"),
    ("app/repositories/chat_stream_run.py", "09"), ("app/repositories/chat_history_checkpoint.py", "09"),
    ("app/repositories/session_event.py", "09"), ("app/repositories/session_event_archive.py", "09"),
    ("app/schemas/dto/chat.py", "09"), ("app/schemas/dto/chat_message.py", "09"), ("app/schemas/dto/chat_session.py", "09"),
    ("app/services/agent/runtime/", "10"),
    ("app/services/agent/budget_service.py", "10"), ("app/services/agent/evidence_registry.py", "10"),
    ("app/services/agent/facet_tracker.py", "10"), ("app/services/agent/task_artifact_service.py", "10"),
    ("app/services/agent/tool_call_audit.py", "10"), ("app/services/agent/sandbox_slot_limiter.py", "10"),
    ("app/api/controllers/task_artifacts.py", "10"),
    ("app/models/agent_tool_call.py", "10"), ("app/models/task_artifact.py", "10"),
    ("app/repositories/agent_tool_call.py", "10"), ("app/repositories/task_artifact.py", "10"),
    ("app/schemas/dto/agent_tool_call.py", "10"),
    ("app/services/agent/modes/", "11"),
    ("app/services/agent/commands.py", "12"),
    ("app/services/agent/steps/", "13"),
    ("app/services/agent/tools/", "14"), ("app/services/agent/prompts/", "14"),
    ("app/services/agent/memory_service.py", "15"), ("app/services/agent/memory_consolidator.py", "15"), ("app/services/agent/memory_stamps.py", "15"),
    ("app/api/controllers/memory.py", "15"), ("app/models/user_memory.py", "15"), ("app/models/memory_event.py", "15"),
    ("app/repositories/user_memory.py", "15"), ("app/repositories/memory_event.py", "15"), ("app/schemas/dto/memory.py", "15"),
    ("app/sdk/", "16"), ("runner/", "16"), ("app/api/controllers/internal_sdk.py", "16"),
    ("app/models/sac_task.py", "16"), ("app/models/sdk_operation.py", "16"),
    ("app/repositories/sac_task.py", "16"), ("app/repositories/sdk_operation.py", "16"), ("app/schemas/dto/sac.py", "16"),
    ("app/guardrails/", "17"),
    ("app/observability/", "18"), ("app/core/audit.py", "18"), ("app/core/langfuse_tracing.py", "18"),
    ("app/core/trace.py", "18"), ("app/core/logger.py", "18"),
    ("app/models/audit_log.py", "18"), ("app/models/trace.py", "18"), ("app/models/span.py", "18"), ("app/repositories/audit_log.py", "18"),
    ("app/models/base.py", "19"), ("app/models/__init__.py", "19"), ("app/repositories/base.py", "19"),
    ("app/core/unit_of_work.py", "19"), ("app/shared/enums.py", "19"),
    ("app/core/compression.py", "20"), ("app/core/constants.py", "20"), ("app/core/exceptions.py", "20"),
    ("app/core/retry.py", "20"), ("app/core/utils.py", "20"), ("app/core/validators.py", "20"), ("app/core/database.py", "01"),
    ("app/services/core/", "20"), ("app/shared/language.py", "20"), ("app/shared/text_content.py", "20"),
    ("app/schemas/dto/__init__.py", "20"),
    ("app/tasks/", "21"),
]


def node_of(path):
    if path in SPECIFIC:
        return SPECIFIC[path]
    best = None
    for pref, node in PREFIX:
        if path.startswith(pref) and (best is None or len(pref) > len(best[0])):
            best = (pref, node)
    return best[1] if best else None


def py_files():
    out = set()
    for target in [ROOT / "app", ROOT / "runner"]:
        out.update(target.rglob("*.py"))
    out.add(ROOT / "main.py")
    return sorted(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in out
        if "__pycache__" not in str(p)
    )


def md_by_node():
    result = {}
    for p in GRAPH.glob("[0-9][0-9]-*.md"):
        result[p.name[:2]] = p.name
    return result


def imports_app_of(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (node.module == "app" or node.module.startswith("app.")):
            mods.add(node.module)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("app."):
                    mods.add(a.name)
    return sorted(mods)


def module_to_path(mod, file_set):
    p = mod.replace(".", "/") + ".py"
    if p in file_set:
        return p
    p2 = mod.replace(".", "/") + "/__init__.py"
    return p2 if p2 in file_set else None


def assignment(files):
    assign, unassigned = {}, []
    for f in files:
        n = node_of(f)
        if n:
            assign[f] = n
        else:
            unassigned.append(f)
    return assign, unassigned


def gen_graph_json(files, assign):
    file_set = set(files)
    mdmap = md_by_node()
    nodes = {}
    for f in sorted(files):
        n = assign.get(f)
        if not n:
            continue
        nodes.setdefault(n, {"md": mdmap.get(n, ""), "files": []})["files"].append(f)
    edges = collections.Counter()
    for f in files:
        src = assign.get(f)
        if not src:
            continue
        for mod in imports_app_of(f):
            tp = module_to_path(mod, file_set)
            if tp and assign.get(tp) and assign[tp] != src:
                edges[(src, assign[tp])] += 1
    data = {
        "generated_by": "scripts/graph_docs_check.py --write-all",
        "nodes": nodes,
        "edges": [
            {"from": a, "to": b, "imports": c}
            for (a, b), c in sorted(edges.items())
        ],
        "files": {f: assign[f] for f in sorted(files) if f in assign},
    }
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def cell(s, limit=90):
    s = " ".join(str(s).split()).replace("|", "\\|")
    return s[:limit] + ("…" if len(s) > limit else "")


def gen_ref_header(title):
    return (
        f"# {title}\n\n"
        "> LƯU Ý: File này được SINH TỰ ĐỘNG bởi `scripts/graph_docs_check.py --write-all`. "
        "Đừng sửa tay — sửa code nguồn rồi chạy lại lệnh trên. "
        "Kiểm tra độ tươi: `python scripts/graph_docs_check.py`.\n"
    )


def gen_env_ref():
    tree = ast.parse((ROOT / "app/config/settings.py").read_text(encoding="utf-8"))
    rows = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Settings":
            for m in node.body:
                if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                    ann = cell(ast.unparse(m.annotation), 50)
                    default = "—" if m.value is None else cell(ast.unparse(m.value), 80)
                    rows.append(f"| `{m.target.id}` | {ann} | {default} |")
    return (
        gen_ref_header(f"Reference — Biến cấu hình (Settings, {len(rows)} trường)")
        + "\nNguồn: `app/config/settings.py` (lớp `Settings`). Field nào nằm trong runtime-config động "
        "thì xem thêm node [01](01-bootstrap-config.md).\n\n"
        "| Field | Kiểu | Mặc định |\\n|---|---|---|\\n"
        + "\n".join(rows)
        + "\n"
    ).replace("\\n", "\n")


def gen_routes_ref(files, assign):
    rows = []
    ctrl_dir = ROOT / "app/api/controllers"
    for p in sorted(ctrl_dir.glob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        tree = ast.parse(p.read_text(encoding="utf-8"))
        prefixes = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "APIRouter":
                prefix = ""
                for kw in node.value.keywords:
                    if kw.arg == "prefix" and isinstance(kw.value, ast.Constant):
                        prefix = str(kw.value.value)
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        prefixes[t.id] = prefix
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for d in node.decorator_list:
                if not (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)):
                    continue
                method = d.func.attr.upper()
                if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "WEBSOCKET"}:
                    continue
                var = getattr(d.func.value, "id", "router")
                path_arg = ""
                if d.args and isinstance(d.args[0], ast.Constant):
                    path_arg = str(d.args[0].value)
                base = "/api/v1" + prefixes.get(var, "")
                full = base.rstrip("/") + ("/" + path_arg.lstrip("/") if path_arg else "")
                rows.append((full, method, rel, node.name, assign.get(rel, "?")))
    rows.sort()
    body = "\n".join(
        f"| `{cell(method)}` | `{cell(path, 70)}` | `{cell(f, 55)}` | `{cell(fn)}` | [{node}]({md_by_node().get(node, '')}) |"
        for path, method, f, fn, node in rows
    )
    return (
        gen_ref_header(f"Reference — API routes ({len(rows)} route)")
        + "\nNguồn: decorator trong `app/api/controllers/` cộng tiền tố `/api/v1` "
        "(xem [01](01-bootstrap-config.md) `routers.py`). Handler là hàm trong controller; nghiệp vụ nằm ở service của node sở hữu.\n\n"
        "| Method | Path | File | Handler | Node |\\n|---|---|---|---|---|\\n"
        + body
        + "\n"
    ).replace("\\n", "\n")


def gen_tables_ref(files, assign):
    rows = []
    models_dir = ROOT / "app/models"
    for p in sorted(models_dir.glob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            table = None
            fks, rels = [], []
            for stmt in node.body:
                value = stmt.value if isinstance(stmt, (ast.AnnAssign, ast.Assign)) else None
                if isinstance(stmt, ast.Assign) and getattr(stmt.targets[0], "id", "") == "__tablename__" and isinstance(value, ast.Constant):
                    table = str(value.value)
                if value is not None:
                    txt = ast.unparse(value)
                    fks.extend(re.findall(r'ForeignKey\(\s*"([^"]+)"\)', txt))
                    rels.extend(re.findall(r'relationship\(\s*"([^"]+)"\)', txt))
            if table:
                rows.append((
                    table, node.name, rel, assign.get(rel, "?"),
                    ", ".join(sorted(set(fks))) or "—",
                    ", ".join(sorted(set(rels))) or "—",
                ))
    rows.sort()
    body = "\n".join(
        f"| `{cell(t)}` | `{cell(m)}` | `{cell(f, 45)}` | [{n}]({md_by_node().get(n, '')}) | {cell(fk, 60)} | {cell(r, 60)} |"
        for t, m, f, n, fk, r in rows
    )
    migrations = sorted(p.name for p in (ROOT / "migrations/versions").glob("*.py"))
    mig = "\n".join(f"- `{m}`" for m in migrations)
    return (
        gen_ref_header(f"Reference — Bảng DB & Migrations ({len(rows)} bảng, {len(migrations)} migration)")
        + "\nNguồn: `__tablename__` + `ForeignKey`/`relationship` trong `app/models/`. "
        "Quan hệ đầy đủ hơn xem thuộc tính `relationship` ở từng model (node sở hữu ở cột Node).\n\n"
        "| Bảng | Model | File | Node | Khóa ngoại tới | relationship |\\n|---|---|---|---|---|---|\\n"
        + body
        + "\n\n## Migrations (`migrations/versions/`)\n\n"
        + mig
        + "\n"
    ).replace("\\n", "\n")


def gen_tests_ref():
    rows = []
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
            doc = (ast.get_docstring(tree) or "").strip().splitlines()[0] if ast.get_docstring(tree) else "—"
        except Exception:
            doc = "—"
        group = p.stem.removeprefix("test_").split("_")[0]
        rows.append(f"| `{p.name}` | {group} | {cell(doc, 100)} |")
    return (
        gen_ref_header(f"Reference — Danh mục test ({len(rows)} file)")
        + "\nNguồn: liệt kê `tests/test_*.py` + dòng đầu docstring của module. "
        "Ánh xạ test → node xem ở [22](22-testing-eval-ops.md).\n\n"
        "| File | Nhóm (từ đầu tên) | Mô tả đầu docstring |\\n|---|---|---|\\n"
        + "\n".join(rows)
        + "\n"
    ).replace("\\n", "\n")


def gen_tools_ref(files, assign):
    rows = []
    catalog_dir = ROOT / "app/services/agent/tools/catalog"
    for p in sorted(catalog_dir.glob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ToolDefinition":
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                name = kw.get("name")
                if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                    continue
                desc = kw.get("description")
                desc = desc.value if isinstance(desc, ast.Constant) else ""
                mode = ast.unparse(kw["mode"]) if "mode" in kw else "—"
                handler = ast.unparse(kw["handler"]) if "handler" in kw else "—"
                args = ast.unparse(kw["args_model"]) if "args_model" in kw else "—"
                rows.append((name.value, str(desc), mode, handler, args, rel, assign.get(rel, "?")))
    rows.sort()
    seen = set()
    body_lines = []
    for name, desc, mode, handler, args, rel, node in rows:
        if name in seen:
            continue
        seen.add(name)
        body_lines.append(
            f"| `{cell(name, 40)}` | {cell(desc, 110)} | {cell(mode, 40)} | `{cell(handler, 40)}` | `{cell(args, 40)}` | `{cell(rel, 48)}` | [{node}]({md_by_node().get(node, '')}) |"
        )
    tools_body = "\n".join(body_lines)

    reg_path = ROOT / "app/services/agent/modes/registry.py"
    reg_tree = ast.parse(reg_path.read_text(encoding="utf-8"))
    funcs = {n.name: n for n in reg_tree.body if isinstance(n, ast.FunctionDef)}
    resolved = {}

    def const_strs(expr):
        if isinstance(expr, ast.Tuple):
            return [e.value for e in expr.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return []

    def resolve_tools(fn_name, depth=0):
        if fn_name in resolved or depth > 6 or fn_name not in funcs:
            return []
        fn = funcs[fn_name]
        var_base = {}
        result = []
        for stmt in fn.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                var_base[getattr(stmt.targets[0], "id", "")] = getattr(stmt.value.func, "id", "")
            if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                fname = getattr(call.func, "id", "")
                base_tools = []
                if fname == "ModeDefinition":
                    for k in call.keywords:
                        if k.arg == "tools_used":
                            base_tools = const_strs(k.value)
                elif fname == "replace" and call.args:
                    arg0 = call.args[0]
                    base_name = getattr(arg0, "id", "") if isinstance(arg0, ast.Name) else getattr(arg0.func, "id", "")
                    if base_name in var_base:
                        base_name = var_base[base_name]
                    base_tools = resolve_tools(base_name, depth + 1)
                    for k in call.keywords:
                        if k.arg == "tools_used":
                            base_tools = const_strs(k.value)
                result = base_tools
        resolved[fn_name] = result
        return result

    mode_rows = []
    for node in reg_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_default_mode_registry":
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Call) and getattr(stmt.func, "attr", "") == "register" and len(stmt.args) >= 2:
                    mode_id = stmt.args[0].value if isinstance(stmt.args[0], ast.Constant) else "?"
                    factory = getattr(stmt.args[1], "id", "?")
                    tools = resolve_tools(factory)
                    mode_rows.append(f"| `{mode_id}` | {factory} | {cell(', '.join(tools), 1000)} |")
    mode_rows.sort()
    modes_body = "\n".join(mode_rows)

    return (
        gen_ref_header(f"Reference — Tool & Mode tools_used ({len(seen)} tool, {len(mode_rows)} mode)")
        + "\nNguồn: `ToolDefinition(...)` trong `app/services/agent/tools/catalog/` và `tools_used` trong "
        "`app/services/agent/modes/registry.py`. Đây là bề mặt model nhìn thấy được sau khi mount "
        "([14](14-agent-tools.md)); tool pipeline-only cũng nằm ở đây — cột Mode phân biệt "
        "`MODEL_CALLABLE` (model gọi trực tiếp) với các mode khác.\n\n"
        "## Tool catalog\n\n"
        "| Tool | Mô tả | Mode | Handler | Args model | File | Node |\\n|---|---|---|---|---|---|---|\\n"
        + tools_body
        + "\n\n## Tool theo mode (khai báo `tools_used`)\n\n"
        "| Mode | Factory | tools_used |\\n|---|---|---|\\n"
        + modes_body
        + "\n"
    ).replace("\\n", "\n")


def generated_contents(files, assign):
    return {
        GENERATED_JSON: gen_graph_json(files, assign),
        "reference-env.md": gen_env_ref(),
        "reference-routes.md": gen_routes_ref(files, assign),
        "reference-tables.md": gen_tables_ref(files, assign),
        "reference-tests.md": gen_tests_ref(),
        "reference-tools.md": gen_tools_ref(files, assign),
    }


def write_all():
    files = py_files()
    assign, unassigned = assignment(files)
    if unassigned:
        print("UNASSIGNED (chưa có node — thêm mapping trong script này):")
        for u in unassigned:
            print(" ", u)
    for name, content in generated_contents(files, assign).items():
        dest = GRAPH / name
        dest.write_bytes(content.encode("utf-8"))
        print(f"wrote {dest.relative_to(ROOT)} ({len(content.splitlines())} lines)")


def check():
    files = py_files()
    assign, unassigned = assignment(files)
    problems = []

    for u in unassigned:
        problems.append(f"file chưa thuộc node nào: {u}")

    md_text = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(GRAPH.glob("*.md"))
        if p.name not in GENERATED_MD
    )
    for f in files:
        if f not in md_text:
            problems.append(f"file chưa được nhắc trong docs/graph: {f}")

    for p in sorted(GRAPH.glob("*.md")):
        for target in re.findall(r"\]\(([^)]+\.md)(?:#[^)]*)?\)", p.read_text(encoding="utf-8")):
            if not (GRAPH / target).exists():
                problems.append(f"link hỏng trong {p.name}: {target}")

    for name, content in generated_contents(files, assign).items():
        dest = GRAPH / name
        if not dest.exists():
            problems.append(f"thiếu file sinh: docs/graph/{name} (chạy --write-all)")
        elif dest.read_bytes().decode("utf-8") != content:
            problems.append(f"file sinh đã lỗi thời: docs/graph/{name} (chạy --write-all)")

    if problems:
        print(f"FAIL: {len(problems)} vấn đề")
        for x in problems[:60]:
            print(" -", x)
        return 1
    print(
        f"OK: {len(files)} file .py đều thuộc node và được nhắc trong docs; "
        f"link nội bộ sạch; {GENERATED_JSON} + {len(GENERATED_MD)} bảng reference đều tươi."
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra docs graph và sinh lại graph.json + bảng reference.")
    parser.add_argument("--write-all", action="store_true", help="sinh lại graph.json và các bảng reference")
    args = parser.parse_args()
    if args.write_all:
        write_all()
        return 0
    return check()


if __name__ == "__main__":
    sys.exit(main())
