"""add user plan tier and BYOK key per chat session

Revision ID: b7c9e1f3a5d2
Revises: a9b1c3d5e7f9
Create Date: 2026-12-05
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "b7c9e1f3a5d2"
down_revision = "a9b1c3d5e7f9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(
            "plan",
            sa.String(length=20),
            server_default=sa.text("'free'"),
            nullable=False,
        ),
    )
    op.create_index("ix_users_plan", "users", ["plan"])

    op.add_column(
        "chat_sessions",
        sa.Column("llm_key_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_index("ix_chat_sessions_llm_key_id", "chat_sessions", ["llm_key_id"])
    op.create_foreign_key(
        "fk_chat_sessions_llm_key_id",
        "chat_sessions",
        "user_llm_keys",
        ["llm_key_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint("fk_chat_sessions_llm_key_id", "chat_sessions", type_="foreignkey")
    op.drop_index("ix_chat_sessions_llm_key_id", table_name="chat_sessions")
    op.drop_column("chat_sessions", "llm_key_id")
    op.drop_index("ix_users_plan", table_name="users")
    op.drop_column("users", "plan")
