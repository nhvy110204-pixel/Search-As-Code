"""session event lifecycle: create session_event_archives table (additive)

Revision ID: c9d8e7f6a5b4
Revises: a7c3e9d2f501
Create Date: 2026-12-27
"""

import sqlalchemy as sa
from alembic import op

revision = "c9d8e7f6a5b4"
down_revision = "a7c3e9d2f501"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "session_event_archives",
        sa.Column("id", sa.Uuid(), nullable=False, server_default=sa.text("gen_random_uuid()")),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("archive_key", sa.String(length=512), nullable=False),
        sa.Column("storage_backend", sa.String(length=32), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("bytes", sa.BigInteger(), nullable=False),
        sa.Column("event_count", sa.Integer(), nullable=False),
        sa.Column("seq_from", sa.BigInteger(), nullable=False),
        sa.Column("seq_to", sa.BigInteger(), nullable=False),
        sa.Column("archived_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("status", sa.String(length=32), server_default=sa.text("'complete'"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("archive_key", name=op.f("uq_session_event_archives_archive_key")),
        sa.UniqueConstraint(
            "session_id", "seq_from", "seq_to",
            name=op.f("uq_session_event_archives_session_seq_range"),
        ),
    )
    op.create_index("ix_session_event_archives_session_id", "session_event_archives", ["session_id"])


def downgrade() -> None:
    op.drop_table("session_event_archives")
