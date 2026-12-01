"""link SaC task lifecycle to chat stream runs

Revision ID: f2a4b6c8d0e2
Revises: e7f1a2b3c4d5
Create Date: 2026-11-30
"""

from alembic import op
import sqlalchemy as sa


revision = "f2a4b6c8d0e2"
down_revision = "e7f1a2b3c4d5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "chat_stream_runs",
        sa.Column("sac_task_id", sa.Uuid(), nullable=True),
    )
    op.create_foreign_key(
        "fk_chat_stream_runs_sac_task_id_sac_tasks",
        "chat_stream_runs",
        "sac_tasks",
        ["sac_task_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_chat_stream_runs_sac_task_id",
        "chat_stream_runs",
        ["sac_task_id"],
    )
    op.create_index(
        "uq_chat_stream_runs_sac_task_id",
        "chat_stream_runs",
        ["sac_task_id"],
        unique=True,
        postgresql_where=sa.text("sac_task_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_chat_stream_runs_sac_task_id", table_name="chat_stream_runs")
    op.drop_index("ix_chat_stream_runs_sac_task_id", table_name="chat_stream_runs")
    op.drop_constraint(
        "fk_chat_stream_runs_sac_task_id_sac_tasks",
        "chat_stream_runs",
        type_="foreignkey",
    )
    op.drop_column("chat_stream_runs", "sac_task_id")
