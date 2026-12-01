"""track token usage for task budgets

Revision ID: f4c6e8a0b2d4
Revises: f3b5d7e9a1c3
Create Date: 2026-11-30
"""

from alembic import op
import sqlalchemy as sa

revision = "f4c6e8a0b2d4"
down_revision = "f3b5d7e9a1c3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "sac_tasks",
        sa.Column("total_tokens", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    op.create_index(
        "uq_user_llm_keys_active_default_provider",
        "user_llm_keys",
        ["user_id", "provider"],
        unique=True,
        postgresql_where=sa.text("is_default = true AND is_active = true AND is_deleted = false"),
    )


def downgrade() -> None:
    op.drop_index("uq_user_llm_keys_active_default_provider", table_name="user_llm_keys")
    op.drop_column("sac_tasks", "total_tokens")
