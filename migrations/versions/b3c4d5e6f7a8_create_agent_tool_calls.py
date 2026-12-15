"""agent tools: agent_tool_calls audit table (AGENT_TOOLS_PROD_PLAN.md T0)

Revision ID: b3c4d5e6f7a8
Revises: 9c4e7a1b2d3f
Create Date: 2026-12-15
"""

import sqlalchemy as sa
from alembic import op

revision = "b3c4d5e6f7a8"
down_revision = "9c4e7a1b2d3f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_tool_calls",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("run_id", sa.UUID(), nullable=True),
        sa.Column("task_id", sa.UUID(), nullable=True),
        sa.Column("user_id", sa.UUID(), nullable=True),
        sa.Column("project_id", sa.UUID(), nullable=True),
        sa.Column("tool_name", sa.String(length=100), nullable=False),
        sa.Column("tool_mode", sa.String(length=20), nullable=False, server_default="pipeline"),
        sa.Column("batch_id", sa.UUID(), nullable=True),
        sa.Column("call_index", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="started"),
        sa.Column("args_summary", sa.dialects.postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("result_summary", sa.dialects.postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("error_type", sa.String(length=100), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], name="fk_agent_tool_calls_project_id_projects", ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["run_id"], ["chat_stream_runs.id"], name="fk_agent_tool_calls_run_id_chat_stream_runs", ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name="fk_agent_tool_calls_user_id_users", ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_agent_tool_calls"),
    )
    op.create_index("ix_agent_tool_calls_created_at", "agent_tool_calls", ["created_at"])
    op.create_index("ix_agent_tool_calls_run_id", "agent_tool_calls", ["run_id"])
    op.create_index("ix_agent_tool_calls_task_id", "agent_tool_calls", ["task_id"])
    op.create_index("ix_agent_tool_calls_user_id", "agent_tool_calls", ["user_id"])
    op.create_index("ix_agent_tool_calls_project_id", "agent_tool_calls", ["project_id"])
    op.create_index("ix_agent_tool_calls_tool_name", "agent_tool_calls", ["tool_name"])
    op.create_index("ix_agent_tool_calls_batch_id", "agent_tool_calls", ["batch_id"])
    op.create_index("ix_agent_tool_calls_status", "agent_tool_calls", ["status"])
    op.create_index("idx_agent_tool_calls_run_created", "agent_tool_calls", ["run_id", "created_at"])
    op.create_index("idx_agent_tool_calls_tool_created", "agent_tool_calls", ["tool_name", "created_at"])
    op.create_index("idx_agent_tool_calls_user_created", "agent_tool_calls", ["user_id", "created_at"])
    op.create_index("idx_agent_tool_calls_batch_order", "agent_tool_calls", ["batch_id", "call_index"])


def downgrade() -> None:
    op.drop_table("agent_tool_calls")
