import uuid
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.agent_tool_call import AgentToolCall
from app.repositories.base import BaseRepository
from app.schemas.dto.agent_tool_call import AgentToolCallCreateDTO, AgentToolCallUpdateDTO


class AgentToolCallRepository(
    BaseRepository[AgentToolCall, AgentToolCallCreateDTO, AgentToolCallUpdateDTO]
):
    def __init__(self, db: Session):
        super().__init__(AgentToolCall, db)

    def list_for_run(self, run_id: uuid.UUID, limit: int = 200) -> list[AgentToolCall]:
        stmt = (
            select(AgentToolCall)
            .where(AgentToolCall.run_id == run_id)
            .order_by(AgentToolCall.created_at.asc(), AgentToolCall.call_index.asc())
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())

    def list_for_batch(self, batch_id: uuid.UUID) -> list[AgentToolCall]:
        stmt = (
            select(AgentToolCall)
            .where(AgentToolCall.batch_id == batch_id)
            .order_by(AgentToolCall.call_index.asc(), AgentToolCall.created_at.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def settle(
        self,
        call_id: uuid.UUID,
        *,
        status: str,
        duration_ms: Optional[int] = None,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
        result_summary: Optional[dict] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        attempt: Optional[int] = None,
    ) -> bool:
        values: dict = {"status": status}
        if duration_ms is not None:
            values["duration_ms"] = duration_ms
        if error_type is not None:
            values["error_type"] = error_type
        if error_message is not None:
            values["error_message"] = error_message
        if result_summary is not None:
            values["result_summary"] = result_summary
        if input_tokens is not None:
            values["input_tokens"] = input_tokens
        if output_tokens is not None:
            values["output_tokens"] = output_tokens
        if attempt is not None:
            values["attempt"] = attempt
        result = self.db.execute(
            update(AgentToolCall).where(AgentToolCall.id == call_id).values(**values)
        )
        self.db.flush()
        return (result.rowcount or 0) > 0
