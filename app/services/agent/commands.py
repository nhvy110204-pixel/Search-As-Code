"""Command registry (SPEED_ACCURACY_PLAN slice G).

The backend is the source of truth for the composer command list
(DeepTutor capability-manifest / harness slash-command style): each
available command is a registry entry carrying a formatting
instruction template, an optional ``citation_mode`` suggestion and an
``exhaustive`` flag. Commands that do not exist yet are registered
with ``available=False`` so the frontend can render them disabled
with a beta tooltip instead of inventing its own list.

The backend never parses a command prefix out of the message text
(that is the frozen slice-F rule for ``/cite``); the frontend strips
the command and sends the structured ``command`` field per turn.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CommandDefinition:
    id: str
    label: str
    detail: str
    instruction: str = ""
    citation_mode: str | None = None
    exhaustive: bool = False
    mode: str | None = None
    available: bool = True
    #: Modes in which the command's effect actually runs. ``None`` = every
    #: mode; an empty tuple hides the command everywhere (e.g. ``sac``,
    #: kept only so the id still resolves for direct API callers).
    applicable_modes: tuple[str, ...] | None = None


_BETA_DETAIL = "Sẽ có trong bản beta — chưa có lệnh này"

COMMAND_REGISTRY: dict[str, CommandDefinition] = {
    "explain": CommandDefinition(
        id="explain",
        label="Giải thích",
        detail="Giải thích có cấu trúc và trích dẫn cho từng ý.",
        instruction=(
            "Trình bày theo cấu trúc: trích dẫn/định nghĩa gốc, giải thích "
            "ý nghĩa, cách áp dụng thực tế, trường hợp ngoại lệ nếu có. "
            "Mỗi ý một câu kèm trích dẫn."
        ),
        citation_mode="verified",
        applicable_modes=("normal", "plan"),
    ),
    "compare": CommandDefinition(
        id="compare",
        label="So sánh",
        detail="So sánh theo bảng với trích dẫn trong từng hàng.",
        instruction=(
            "So sánh theo bảng markdown: mỗi hàng một tiêu chí, có trích "
            "dẫn trong từng hàng; sau bảng kết luận khác biệt chính và ý "
            "nghĩa thực tế, câu kết luận cũng phải kết thúc bằng marker "
            "trích dẫn của cả hai văn bản đã nêu."
        ),
        citation_mode="verified",
        applicable_modes=("normal", "plan"),
    ),
    "find": CommandDefinition(
        id="find",
        label="Tìm điều khoản",
        detail="Liệt kê mọi điều khoản liên quan, không bỏ sót.",
        instruction=(
            "Liệt kê mọi điều khoản liên quan đến chủ đề, mỗi điều khoản "
            "một mục kèm trích dẫn; không bỏ sót điều khoản liên quan "
            "trong tài liệu."
        ),
        citation_mode="verified",
        exhaustive=True,
        applicable_modes=("normal", "plan"),
    ),
    "table": CommandDefinition(
        id="table",
        label="Bảng",
        detail="Trả lời chủ yếu dạng bảng markdown.",
        instruction=(
            "Trả lời chủ yếu dạng bảng markdown: mỗi hàng một mục, cột "
            "cuối 'Nguồn' chứa marker trích dẫn của hàng đó; hạn chế văn "
            "xuôi ngoài bảng."
        ),
        citation_mode=None,
    ),
    "compact": CommandDefinition(
        id="compact",
        label="Compact",
        detail="Thu gọn lịch sử hội thoại cũ rồi trả lời tiếp từ lịch sử đã nén.",
        instruction="",
        citation_mode=None,
        applicable_modes=("normal", "chat", "plan"),
    ),
    "sac": CommandDefinition(
        id="sac",
        label="SaC sâu",
        detail="Tìm kiếm sâu bằng agent viết mã (Search-as-Code), chạy trong sandbox.",
        instruction="",
        mode="sac",
        available=True,
        applicable_modes=(),
    ),
    "goal": CommandDefinition(
        id="goal", label="Goal", detail=_BETA_DETAIL, available=False,
    ),
    "plan": CommandDefinition(
        id="plan",
        label="Plan",
        detail="Lập kế hoạch trước, chờ bạn duyệt rồi mới thực thi.",
        mode="plan",
        available=True,
        applicable_modes=("normal", "chat", "sac"),
    ),
    "browser": CommandDefinition(
        id="browser", label="Browser", detail=_BETA_DETAIL, available=False,
    ),
    "debug": CommandDefinition(
        id="debug", label="Debug", detail=_BETA_DETAIL, available=False,
    ),
    "terminal": CommandDefinition(
        id="terminal", label="Terminal", detail=_BETA_DETAIL, available=False,
    ),
}


def resolve_command(command_id: str | None) -> CommandDefinition | None:
    """Look a command up case-insensitively; unknown ids return None."""
    if not isinstance(command_id, str):
        return None
    return COMMAND_REGISTRY.get(command_id.strip().lower())


def command_applicable(definition: CommandDefinition, mode_id: str | None) -> bool:
    """Whether ``definition``'s effect runs under ``mode_id``.

    ``mode_id=None`` keeps legacy behaviour (no filtering) for callers that
    do not carry a mode; an empty ``applicable_modes`` hides the command in
    every mode (``sac`` — reachable only via a direct ``mode`` field).
    """
    if mode_id is None:
        return True
    if definition.applicable_modes is None:
        return True
    return str(mode_id).strip().lower() in definition.applicable_modes


def resolve_commands(command_ids, mode_id: str | None = None) -> list[CommandDefinition]:
    """Resolve several command ids for one turn, in registry order.

    Only available commands participate; unknown/unavailable/duplicate
    ids are dropped. Registry order (not client order) decides template
    stacking order, so merges are deterministic for a given id set.
    When ``mode_id`` is given, commands not applicable to that mode are
    dropped too (defence in depth behind the frontend popup filtering).
    """
    if not command_ids:
        return []
    wanted = {
        str(cid).strip().lower()
        for cid in command_ids
        if isinstance(cid, str) and cid.strip()
    }
    return [
        definition
        for definition in COMMAND_REGISTRY.values()
        if definition.id in wanted
        and definition.available
        and command_applicable(definition, mode_id)
    ]


def merge_command_instructions(definitions) -> str:
    """Join command templates in registry order for prompt injection."""
    parts = [d.instruction for d in definitions if d.instruction]
    return "\n".join(parts)


def merge_command_citation_mode(definitions) -> str | None:
    """Strongest citation suggestion wins (verified beats off beats None)."""
    suggestions = {
        d.citation_mode.strip().lower()
        for d in definitions
        if isinstance(d.citation_mode, str) and d.citation_mode.strip()
    }
    if "verified" in suggestions:
        return "verified"
    if "off" in suggestions:
        return "off"
    return None


def merge_command_exhaustive(definitions) -> bool:
    """Exhaustive evidence loading is OR-merged across commands."""
    return any(bool(d.exhaustive) for d in definitions)


def merge_command_mode(definitions) -> str | None:
    """Return the first non-None mode in registry order, or None.

    ``definitions`` is expected in registry order (as returned by
    ``resolve_commands``); the first definition specifying a mode wins,
    so the result is deterministic for a given command id set.
    """
    for definition in definitions:
        mode = definition.mode
        if isinstance(mode, str) and mode.strip():
            return mode.strip()
    return None


def _public_entry(definition: CommandDefinition) -> dict[str, object]:
    return {
        "id": definition.id,
        "label": definition.label,
        "detail": definition.detail,
        "mode": definition.mode,
        "available": definition.available,
        "applicable_modes": (
            list(definition.applicable_modes)
            if definition.applicable_modes is not None
            else None
        ),
    }


def list_commands() -> dict:
    """Frontend menu payload: usable commands plus beta placeholders."""
    commands = [
        _public_entry(definition)
        for definition in COMMAND_REGISTRY.values()
        if definition.available
    ]
    unavailable = [
        _public_entry(definition)
        for definition in COMMAND_REGISTRY.values()
        if not definition.available
    ]
    return {"commands": commands, "unavailable": unavailable}


__all__ = [
    "COMMAND_REGISTRY",
    "CommandDefinition",
    "list_commands",
    "merge_command_citation_mode",
    "merge_command_exhaustive",
    "merge_command_instructions",
    "merge_command_mode",
    "resolve_command",
    "resolve_commands",
]
