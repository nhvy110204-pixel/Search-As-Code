"""usage ledger: create llm_usage_calls table (SPEED_ACCURACY_PLAN token aggregation)

Revision ID: b2d8f4a6c501
Revises: a1c9e7f3b502
Create Date: 2026-12-16
"""

import sqlalchemy as sa
from alembic import op

revision = "b2d8f4a6c501"
down_revision = "a1c9e7f3b502"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "llm_usage_calls",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("session_id", sa.Uuid(), nullable=True),
        sa.Column("user_id", sa.Uuid(), nullable=True),
        sa.Column("project_id", sa.Uuid(), nullable=True),
        sa.Column("node", sa.String(length=100), nullable=False),
        sa.Column("provider", sa.String(length=50), nullable=False, server_default=""),
        sa.Column("model", sa.String(length=100), nullable=False, server_default=""),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="ok"),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cached_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["run_id"], ["chat_stream_runs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_llm_usage_calls_created_at"), "llm_usage_calls", ["created_at"])
    op.create_index(op.f("ix_llm_usage_calls_run_id"), "llm_usage_calls", ["run_id"])
    op.create_index(op.f("ix_llm_usage_calls_session_id"), "llm_usage_calls", ["session_id"])
    op.create_index(op.f("ix_llm_usage_calls_user_id"), "llm_usage_calls", ["user_id"])
    op.create_index(op.f("ix_llm_usage_calls_project_id"), "llm_usage_calls", ["project_id"])
    op.create_index(op.f("ix_llm_usage_calls_node"), "llm_usage_calls", ["node"])
    op.create_index("idx_llm_usage_calls_run_created", "llm_usage_calls", ["run_id", "created_at"])
    op.create_index("idx_llm_usage_calls_user_created", "llm_usage_calls", ["user_id", "created_at"])
    op.create_index("idx_llm_usage_calls_node_created", "llm_usage_calls", ["node", "created_at"])


def downgrade() -> None:
    op.drop_table("llm_usage_calls")
