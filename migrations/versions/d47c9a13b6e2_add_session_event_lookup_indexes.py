"""Add indexes used by session-event retention and branch projection.

Revision ID: d47c9a13b6e2
Revises: c9d8e7f6a5b4
Create Date: 2026-12-27
"""

from alembic import op
import sqlalchemy as sa

revision = "d47c9a13b6e2"
down_revision = "c9d8e7f6a5b4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_session_events_created_at",
        "session_events",
        ["created_at"],
    )
    op.create_index(
        "ix_session_events_payload_message_id",
        "session_events",
        [sa.text("(payload ->> 'message_id')")],
    )
    op.create_index(
        "ix_session_events_payload_covered_through_id",
        "session_events",
        [sa.text("(payload ->> 'covered_through_id')")],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_session_events_payload_covered_through_id",
        table_name="session_events",
    )
    op.drop_index(
        "ix_session_events_payload_message_id",
        table_name="session_events",
    )
    op.drop_index("ix_session_events_created_at", table_name="session_events")
