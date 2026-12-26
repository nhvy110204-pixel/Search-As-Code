"""history compaction: create chat_history_checkpoints table (Migration A, additive)

Revision ID: d5a9c2e7f401
Revises: c3e9a1b4d702
Create Date: 2026-12-25
"""

import sqlalchemy as sa
from alembic import op

revision = "d5a9c2e7f401"
down_revision = "c3e9a1b4d702"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_history_checkpoints",
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("covered_through_id", sa.Uuid(), nullable=False),
        sa.Column("covered_count", sa.Integer(), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("char_length(summary) <= 16000", name=op.f("ck_chat_history_checkpoints_summary_max_length")),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("session_id"),
    )
    op.create_index("ix_chat_history_checkpoints_updated_at", "chat_history_checkpoints", ["updated_at"])


def downgrade() -> None:
    op.drop_table("chat_history_checkpoints")
