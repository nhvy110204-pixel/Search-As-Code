"""add discovered_models to user_llm_keys

Revision ID: c4d7e2a91f03
Revises: b7c9e1f3a5d2
Create Date: 2026-12-14
"""

from alembic import op
import sqlalchemy as sa


revision = "c4d7e2a91f03"
down_revision = "b7c9e1f3a5d2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "user_llm_keys",
        sa.Column("discovered_models", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
    )
    op.add_column(
        "user_llm_keys",
        sa.Column("discovered_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("user_llm_keys", "discovered_at")
    op.drop_column("user_llm_keys", "discovered_models")
