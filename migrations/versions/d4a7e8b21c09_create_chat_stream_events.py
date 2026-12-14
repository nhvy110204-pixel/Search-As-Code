"""create chat_stream_events journal table

Revision ID: d4a7e8b21c09
Revises: d9a3f7c41b8e
Create Date: 2026-12-14
"""

from alembic import op
import sqlalchemy as sa


revision = "d4a7e8b21c09"
down_revision = "d9a3f7c41b8e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_stream_events",
        sa.Column("run_id", sa.UUID(), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("event", sa.String(length=64), nullable=False),
        sa.Column("data", sa.Text(), nullable=False),
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["chat_stream_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", "seq", name="uq_chat_stream_events_run_seq"),
    )
    op.create_index("ix_chat_stream_events_run_id", "chat_stream_events", ["run_id"])
    op.create_index("ix_chat_stream_events_run_seq", "chat_stream_events", ["run_id", "seq"])


def downgrade() -> None:
    op.drop_index("ix_chat_stream_events_run_seq", table_name="chat_stream_events")
    op.drop_index("ix_chat_stream_events_run_id", table_name="chat_stream_events")
    op.drop_table("chat_stream_events")
