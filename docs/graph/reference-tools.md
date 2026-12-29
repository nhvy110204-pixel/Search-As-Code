# Reference — Tool & Mode tools_used (20 tool, 4 mode)

> LƯU Ý: File này được SINH TỰ ĐỘNG bởi `scripts/graph_docs_check.py --write-all`. Đừng sửa tay — sửa code nguồn rồi chạy lại lệnh trên. Kiểm tra độ tươi: `python scripts/graph_docs_check.py`.

Nguồn: `ToolDefinition(...)` trong `app/services/agent/tools/catalog/` và `tools_used` trong `app/services/agent/modes/registry.py`. Đây là bề mặt model nhìn thấy được sau khi mount ([14](14-agent-tools.md)); tool pipeline-only cũng nằm ở đây — cột Mode phân biệt `MODEL_CALLABLE` (model gọi trực tiếp) với các mode khác.

## Tool catalog

| Tool | Mô tả | Mode | Handler | Args model | File | Node |
|---|---|---|---|---|---|---|
| `answer.compose_facet` | Compose the answer segment for exactly one facet from its filtered evidence entries, citing every factual clai… | ToolMode.PIPELINE | `compose_facet_handler` | `ComposeFacetArgs` | `app/services/agent/tools/catalog/compose.py` | [14](14-agent-tools.md) |
| `ask.user` | Ask the user one blocking question when you cannot continue without their input (ambiguity, missing choice, pe… | ToolMode.MODEL_CALLABLE | `_ask_user_handler` | `AskUserArgs` | `app/services/agent/tools/catalog/ask_user.py` | [14](14-agent-tools.md) |
| `citation.verify_facet` | Verify one facet segment against its excerpts: deterministic marker/claim checks plus a narrowed LLM entailmen… | ToolMode.PIPELINE | `verify_facet_handler` | `VerifyFacetArgs` | `app/services/agent/tools/catalog/verify.py` | [14](14-agent-tools.md) |
| `document.list` | List the current project's documents with status, chunk count, page count, and mime type. | ToolMode.MODEL_CALLABLE | `document_list_handler` | `DocumentListArgs` | `app/services/agent/tools/catalog/document_read.p…` | [14](14-agent-tools.md) |
| `document.outline` | Return the deterministic heading outline of the project's documents: one entry per document with its headings … | ToolMode.MODEL_CALLABLE | `document_outline_handler` | `DocumentOutlineArgs` | `app/services/agent/tools/catalog/document.py` | [14](14-agent-tools.md) |
| `document.read` | Read specific chunks directly by chunk_id, or by document_id with an optional page_number, in chunk_index orde… | ToolMode.MODEL_CALLABLE | `document_read_handler` | `DocumentReadArgs` | `app/services/agent/tools/catalog/document_read.p…` | [14](14-agent-tools.md) |
| `document.summaries` | Return generated per-document summaries with their freshness status for the current project. | ToolMode.PIPELINE | `document_summaries_handler` | `DocumentSummariesArgs` | `app/services/agent/tools/catalog/document.py` | [14](14-agent-tools.md) |
| `facet.plan` | Decompose the current directive into atomic sub-questions that must be answered from the project documents. Pi… | ToolMode.PIPELINE | `facet_plan_handler` | `FacetPlanArgs` | `app/services/agent/tools/catalog/plan.py` | [14](14-agent-tools.md) |
| `facets.check` | Deterministically check which question facets are covered by retrieved hits. Returns coverage plus per-facet c… | ToolMode.MODEL_CALLABLE | `facets_check_handler` | `FacetsCheckArgs` | `app/services/agent/tools/catalog/facets.py` | [14](14-agent-tools.md) |
| `memory.recall_context` | Recall the user's layered long-term memory for this run: recent activity (L1), project-scoped facts (L2), glob… | ToolMode.PIPELINE | `_handler` | `MemoryRecallArgs` | `app/services/agent/tools/catalog/memory.py` | [15](15-memory.md) |
| `memory.remember` | Store one durable memory about the user (a fact or a preference), either globally or scoped to the current pro… | ToolMode.MODEL_CALLABLE | `memory_remember_handler` | `MemoryRememberArgs` | `app/services/agent/tools/catalog/skills_memory_t…` | [14](14-agent-tools.md) |
| `retrieval.fanout` | Run several query variants in parallel and return merged, deduplicated hits plus a degraded flag when any vari… | ToolMode.MODEL_CALLABLE | `retrieval_fanout_handler` | `RetrievalFanoutArgs` | `app/services/agent/tools/catalog/retrieval.py` | [14](14-agent-tools.md) |
| `retrieval.query` | Retrieve the most relevant chunks for one query from the current project's documents. Returns ranked hits with… | ToolMode.MODEL_CALLABLE | `retrieval_query_handler` | `RetrievalQueryArgs` | `app/services/agent/tools/catalog/retrieval.py` | [14](14-agent-tools.md) |
| `sandbox.exec` | Execute generated Python in the validated, slot-limited sandbox and return stdout/stderr plus produced files. … | ToolMode.MODEL_CALLABLE | `sandbox_exec_handler` | `SandboxExecArgs` | `app/services/agent/tools/catalog/sandbox.py` | [17](17-guardrails-sandbox.md) |
| `skill.list` | List the names of available skills, each backed by a SKILL.md in the agent skills directory. | ToolMode.MODEL_CALLABLE | `skill_list_handler` | `SkillListArgs` | `app/services/agent/tools/catalog/skills_memory_t…` | [14](14-agent-tools.md) |
| `skill.read` | Read a named skill's SKILL.md guidance (bounded to 8000 characters) so you can follow its procedure for this t… | ToolMode.MODEL_CALLABLE | `skill_read_handler` | `SkillReadArgs` | `app/services/agent/tools/catalog/skills_memory_t…` | [14](14-agent-tools.md) |
| `spill.read` | Read a bounded slice of sandbox output that was spilled to disk earlier in this run because it exceeded the in… | ToolMode.MODEL_CALLABLE | `spill_read_handler` | `SpillReadArgs` | `app/services/agent/tools/catalog/spill.py` | [14](14-agent-tools.md) |
| `todo.write` | Replace the current task list with the complete, updated list and track multi-step progress visibly. | ToolMode.MODEL_CALLABLE | `todo_write_handler` | `TodoWriteArgs` | `app/services/agent/tools/catalog/skills_memory_t…` | [14](14-agent-tools.md) |
| `web.fetch` | Fetch one public http/https page, strip it to readable text (HTML script/style removed), and return it capped … | ToolMode.MODEL_CALLABLE | `web_fetch_handler` | `WebFetchArgs` | `app/services/agent/tools/catalog/web.py` | [14](14-agent-tools.md) |
| `web.search` | Search the public web for current/external information. Returns titled sources with snippets (and published da… | ToolMode.MODEL_CALLABLE | `web_search_handler` | `WebSearchArgs` | `app/services/agent/tools/catalog/web.py` | [14](14-agent-tools.md) |

## Tool theo mode (khai báo `tools_used`)

| Mode | Factory | tools_used |
|---|---|---|
| `chat` | _chat_definition |  |
| `normal` | _normal_definition | memory.recall_context, facet.plan, retrieval.query, retrieval.fanout, document.outline, document.summaries, facets.check, spill.read, answer.compose_facet, citation.verify_facet |
| `plan` | _plan_definition | memory.recall_context, facet.plan, retrieval.query, retrieval.fanout, document.outline, document.summaries, facets.check, spill.read, answer.compose_facet, citation.verify_facet, sandbox.exec |
| `sac` | _sac_definition | memory.recall_context, facet.plan, retrieval.query, retrieval.fanout, document.outline, document.summaries, facets.check, spill.read, answer.compose_facet, citation.verify_facet, sandbox.exec |
