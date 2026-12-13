"""drop is_default from user_llm_keys

Revision ID: d9a3f7c41b8e
Revises: c4d7e2a91f03
Create Date: 2026-12-14
"""

from alembic import op
import sqlalchemy as sa


revision = "d9a3f7c41b8e"
down_revision = "c4d7e2a91f03"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index("uq_user_llm_keys_active_default_provider", table_name="user_llm_keys")
    op.drop_column("user_llm_keys", "is_default")


def downgrade() -> None:
    op.add_column(
        "user_llm_keys",
        sa.Column("is_default", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    op.create_index(
        "uq_user_llm_keys_active_default_provider",
        "user_llm_keys",
        ["user_id", "provider"],
        unique=True,
        postgresql_where=sa.text("is_default = true AND is_active = true AND is_deleted = false"),
    )
