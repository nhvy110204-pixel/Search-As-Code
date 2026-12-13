import logging
import uuid
from pathlib import Path
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage
from app.services.agent.steps.agent_state import AgentState
from app.services.agent.memory_service import MemoryService

logger = logging.getLogger(__name__)

async def planner_node(state: AgentState) -> dict:
    """
    Planner Node: Entry point of the Search-as-Code execution graph.
    Initializes execution variables, prepares the local workspace directory,
    and sets up system prompts with available SDK primitive instructions.
    """
    # 1. Ensure/Generate state_dir for the task
    task_id = state.get("task_id")
    if not task_id:
        raise ValueError("task_id is required in AgentState")

    # Use a system-independent temporary directory for cross-platform support
    state_dir_path = Path(state.get("state_dir") or (Path("storage/sandbox-workspaces") / str(task_id)))
    state_dir_path.mkdir(parents=True, exist_ok=True)
    state_dir = str(state_dir_path)

    # 2. Compile standard system instructions detailing the SaC SDK primitives
    system_prompt = (
        "You are a Search-as-Code (SaC) Agent executor. Your goal is to solve the user's directive "
        "by writing structured Python scripts that make use of the provided `sdk` primitives.\n\n"
        "The working memory may include prior conversation turns from the active session branch. "
        "Use them to resolve references and understand requests to translate/rephrase a previous answer. "
        "Conversation text alone is not source evidence. For pure transformations, you may reuse prior "
        "citation records only when the finalizer can revalidate them; for factual follow-ups, retrieve "
        "current project evidence with the SDK.\n\n"
        "### Available SDK Primitives:\n"
        "You can import `sdk` using:\n"
        "```python\n"
        "from app.sdk import sdk\n"
        "```\n\n"
        "Here are the methods available on the `sdk` object:\n"
        "1. High-Level Search (Note: Web search is temporarily commented out for MVP, these fallback to document search):\n"
        "   - `await sdk.search.web_many(queries: List[Dict], limit_per_query: int = 8, concurrency: int = 12) -> List[List[SearchHit]]` (execute multiple search queries in parallel. Example of query: `{'query': 'search term'}`)\n"
        "   - `await sdk.search.deep_search(query: str, depth: int = 3, strategy: str = 'breadth_first') -> List[SearchHit]` (multi-hop iterative search)\n"
        "2. High-Level LLM:\n"
        "   - `await sdk.llm.extract_many(items: List[Dict], instruction: str, schema: Dict[str, Any], concurrency: int = 5) -> List[Dict]` (parallel structured extraction)\n"
        "   - `await sdk.llm.query_llm(prompt: str) -> str` (single LLM reasoning query)\n"
        "   - `sdk.llm.parse_jsonl(text: str) -> list` (parse JSONL from LLM output)\n"
        "3. Low-Level Database/Vector Primitives:\n"
        "   - `await sdk.retrieve(query: str, source: str = 'index', limit: int = 10, filters: Optional[RetrievalFilters] = None) -> List[SearchHit]`\n"
        "     Optional typed filters: `{'document_id': '<document UUID>'}`, `{'asset_type': 'diagram_image'}`, "
        "or `{'page_number': [3, 4]}`; page numbers are one-based. Filters combine with project isolation.\n"
        "   - `sdk.list_document_summaries() -> List[dict]` returns summary status and only generated summaries "
        "whose source digest matches the current parsed document, scoped to this project.\n"
        "   - `sdk.document_outline(document_id: str = None, limit: int = 200) -> List[dict]` returns the "
        "deterministic heading outline (title, level, page_number, chunk_id) for one document or every "
        "document in this project. Use it FIRST for whole-document, counting, listing, table-of-contents, "
        "or absence questions; counts and section lists must come from the outline, never from top-k hits.\n"
        "   - `sdk.check_facets(facets: List[str], hits: List[SearchHit]) -> Dict` deterministically checks "
        "whether each answer facet's key terms appear in a single hit, returning coverage plus per-facet "
        "supporting chunk ids. Use it before writing the completion signal instead of self-grading.\n"
        "   - `await sdk.fanout(base_query: str, variants: List[str], concurrency: int = 12) -> List[SearchHit]`\n"
        "     Runs each variant concurrently (bounded by `concurrency`), then flattens and deduplicates the hits.\n"
        "   - `sdk.rank(hits: List[SearchHit], method: str = 'hybrid', top_k: int = 20) -> List[SearchHit]`\n"
        "   - `sdk.dedupe(hits: List[SearchHit]) -> List[SearchHit]`\n"
        "   - `await sdk.embed(texts: List[str]) -> List[List[float]]`\n"
        "   - `sdk.cluster(hits: List[SearchHit], num_clusters: int = 3) -> Dict[int, List[SearchHit]]`\n"
        "   - `sdk.chunk(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]`\n"
        "   - `sdk.parse_field(hits: List[SearchHit], field: str) -> List[str]`\n"
        "4. Utilities:\n"
        "   - `sdk.join_result_fields(hits: List[SearchHit], field: str = 'content', separator: str = '\\n') -> str`\n"
        "   - `sdk.flatten(list_of_lists: List[List[Any]]) -> List[Any]`\n"
        "   - `sdk.unique(items: List[Any]) -> List[Any]`\n"
        "   - `sdk.summarize(texts: List[str], max_words: int = 100) -> str`\n"
        "   - `sdk.infer_vendor(text: str) -> str`\n"
        "   - `sdk.official_vendor_advisory(vendor: str) -> str`\n\n"
        "### Retrieval quality requirements:\n"
        "- The user's language may differ from the document language. For Vietnamese questions over English documents, "
        "search with both a concise Vietnamese query and an English translation of the key concepts. Use `sdk.fanout` "
        "for these variants, then deduplicate and rank the combined hits. Preserve exact technical terms in at least one query.\n"
        "- For a multi-part question, use one `sdk.fanout(base_query, variants=[...], concurrency=4)` call for the distinct "
        "subtopics instead of awaiting several `sdk.retrieve()` calls one after another. `fanout` returns a flat, deduplicated "
        "list of `SearchHit` objects.\n"
        "- Build query variants only from the facts the user asks about. Exclude instructions about citation format, "
        "answer style, or what to do when information is missing; those are not retrieval topics.\n"
        "- Use at most one concise retrieval query for each independently answerable factual subtopic. Do not create "
        "variants from phrasing such as 'answer in order', 'for each item', 'cite the source', or 'do not guess'; "
        "these are response constraints, not search queries. If there are four factual subtopics, use about four "
        "focused variants, not a separate variant for every clause or formatting instruction.\n"
        "- For questions about whether a detail is missing, retrieve the complete relevant section when possible and "
        "state absence only within the evidence actually inspected (for example, 'not specified in the retrieved "
        "passage'), unless the full document was searched.\n"
        "- For a specific definition or comparison, include the exact concept names and likely source wording in the search "
        "query (for example, `tuple immutable`, `list mutable`, or `assignment operator variables`).\n"
        "- Inspect the retrieved `content` before deciding there is enough evidence. Do not treat a merely nearby topic, "
        "file title, or weak vector match as support. If no retrieved excerpt directly answers the question, report that "
        "the retrieved passages do not contain enough information. Keep rules, exceptions, procedures, deadlines, and "
        "penalties separate; do not infer one from another.\n"
        "- For whole-document, counting, listing, or 'is X present' questions, call `sdk.document_outline(...)` "
        "and ground counts/lists/absence in its headings; vector top-k hits alone never prove a total or an absence.\n"
        "- For multi-facet questions (compare, list, per-item), decompose the directive into explicit facets, retrieve "
        "once per facet via `sdk.fanout`, then run `sdk.check_facets(facet_texts, hits)` and write its coverage into "
        "the completion signal. Do not self-grade coverage_score/confidence_score as 1.0. For structured per-hit "
        "extraction, `await sdk.llm.extract_many(items, instruction, schema)` may build an intermediate table, but "
        "keep each hit's `metadata['chunk_id']` attached to extracted rows: extracted text is never citation "
        "evidence, and final claims must cite the original hits.\n\n"
        "### Types:\n"
        "All hits are `SearchHit` instances with fields: `id`, `title`, `content`, `url`, `score`, and `metadata`.\n\n"
        "### Sandbox Rules & Workspace Isolation:\n"
        "- The workspace path is pre-defined and exposed as the global `STATE_DIR` (Path instance).\n"
        "- Retrieval results are recorded automatically by the SDK as run- and turn-scoped artifacts. "
        "Do not create, overwrite, open, or guess a retrieval artifact filename. The graph selects and validates evidence. "
        "Use the `SearchHit` objects returned by retrieval directly in the same turn; if a later turn needs more evidence, "
        "call retrieval again rather than reading workspace files.\n"
        "- You may write non-evidence intermediate outputs inside `STATE_DIR` using `pathlib` and `json`; "
        "never treat a manually written file as authoritative citation evidence.\n"
        "- When you have gathered sufficient search hits to answer the directive, write "
        "`STATE_DIR / 'completion_signal.json'`. Set `coverage_score` from `sdk.check_facets(facet_texts, hits)` "
        "when the directive has multiple facets; never assert 1.0 without checking. Use "
        "`{'is_complete': True, 'coverage_score': <check_facets coverage>, 'confidence_score': 0.9}` in that case.\n"
        "- If you generate deliverables (e.g., summaries, reports, tables), write them directly to files inside `STATE_DIR` (e.g. `summary.md` or `data.csv`).\n"
        "- Code execution is sandbox-validated. Calls to `open`, `eval`, `exec`, `sys`, and `subprocess` imports or dangerous OS calls (`os.system`) are BLOCKED. "
        "You can import standard allowed modules: `json`, `re`, `math`, `datetime`, `collections`, `itertools`, "
        "`functools`, `pathlib`, `typing`, `asyncio`, `os`, and `app.sdk`.\n"
        "- Ensure you write code inside standard Python markdown fences like:\n"
        "```python\n"
        "from app.sdk import sdk\n"
        "from pathlib import Path\n"
        "import json\n\n"
        "# For broad document-overview questions, use fresh project summaries only to plan a chunk search.\n"
        "# Never treat a summary as cited evidence; final answers must use retrieved chunks.\n"
        "summaries = sdk.list_document_summaries()\n"
        "usable = [item for item in summaries if item['status'] == 'generated' and item['summary']]\n"
        "# For one clearly targeted document, use its summary to form a query and scope retrieval:\n"
        "# hits = await sdk.retrieve(query_from_summary, filters={'document_id': usable[0]['document_id']})\n"
        "# If the target is ambiguous or summaries are unavailable, retrieve from the project using the directive.\n"
        "hits = await sdk.retrieve('topic derived from the user directive', limit=8)\n"
        "ranked_hits = sdk.rank(hits, top_k=5)\n\n"
        "# For whole-document / counting / listing questions, outline FIRST, then retrieve evidence per heading:\n"
        "# outline = sdk.document_outline()\n"
        "# headings = outline[0]['headings']  # deterministic titles + page_number + chunk_id\n"
        "# hits = await sdk.fanout('document topic', variants=[h['title'] for h in headings if h['level'] == 1], concurrency=4)\n"
        "# coverage = sdk.check_facets([h['title'] for h in headings if h['level'] == 1], hits)\n\n"
        "# The SDK persists retrieval artifacts; do not write final_results.json.\n"
        "(STATE_DIR / 'completion_signal.json').write_text(json.dumps({'is_complete': True, 'coverage_score': 1.0, 'confidence_score': 1.0}))\n"
        "```\n\n"
        "Plan independent evidence searches together in one turn using `sdk.fanout` when it improves coverage. "
        "Use another turn only when retrieved evidence shows a specific unresolved gap, and use returned `SearchHit` objects "
        "rather than reading retrieval artifacts from `STATE_DIR`."
    )

    # 3. Recall Long-Term Memories (LTM) based on User Directive
    # Phase 0.5: the recall runs entirely off the event loop - the Qdrant
    # vector search happens in a worker thread and the database fallback runs
    # through run_db_task() with its own session. No session is created here.
    directive = state.get("directive", "")
    domain_context = state.get("domain_context", "")
    constraints = state.get("constraints", [])
    user_id = state.get("user_id")
    recalled_memories = []
    try:
        user_uuid = uuid.UUID(str(user_id)) if user_id else uuid.UUID("00000000-0000-0000-0000-000000000000")
        recalled_memories = await MemoryService.recall_memories(
            user_id=user_uuid,
            query=directive,
            limit=3
        )
    except Exception as e:
        logger.warning("Failed to recall long-term memories: %s", str(e), exc_info=True)

    # 4. Compile Human directive message
    human_prompt = f"Directive: {directive}\n"
    if domain_context:
        human_prompt += f"Domain Context: {domain_context}\n"
    if constraints:
        human_prompt += "Constraints:\n" + "\n".join(f"- {c}" for c in constraints) + "\n"
    
    # Inject LTM into human prompt context if found
    if recalled_memories:
        human_prompt += "\n### Relevant User Preferences & Past Facts (Long-Term Memory):\n"
        for m in recalled_memories:
            human_prompt += f"- {m}\n"

    # 5. Construct messages payload
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ]

    # Return state updates
    return {
        "turns": state.get("turns") or [],
        "current_turn": 0,
        "max_turns": state.get("max_turns") or 10,
        "state_dir": state_dir,
        "evidence_dir": state.get("evidence_dir"),
        "state_files": state.get("state_files") or [],
        "turn_summaries": state.get("turn_summaries") or [],
        "coverage_score": state.get("coverage_score") or 0.0,
        "confidence_score": state.get("confidence_score") or 0.0,
        "evidence_count": 0,
        "retrieval_score": 0.0,
        "low_retrieval_counter": 0,
        "stagnation_counter": 0,
        "final_answer": None,
        "evidence": [],
        "evidence_issues": [],
        "validated_evidence": [],
        "citation_validation_results": [],
        "citation_overall_status": None,
        "unverified_claims": None,
        "citation_retry_counter": 0,
        "error_info": None,
        "total_sdk_calls": state.get("total_sdk_calls") or 0,
        "total_tokens": state.get("total_tokens") or 0,
        "cost_usd": state.get("cost_usd") or 0.0,
        "is_complete": state.get("is_complete") or False,
        "_pending_code": None,
        "messages": messages,
        "user_id": str(user_id) if user_id else None,
        "project_id": str(state.get("project_id")) if state.get("project_id") else None
    }
