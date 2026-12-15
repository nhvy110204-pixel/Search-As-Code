"""memory upgrade M1: L2/L3 fields on user_memories + memory_events (L1)

Revision ID: 9c4e7a1b2d3f
Revises: d4a7e8b21c09
Create Date: 2026-12-14
"""

import hashlib

import sqlalchemy as sa
from alembic import op

revision = "9c4e7a1b2d3f"
down_revision = "d4a7e8b21c09"
branch_labels = None
depends_on = None

_ZERO_UUID = "00000000-0000-0000-0000-000000000000"


def _content_hash(content: str) -> str:
    """Must mirror memory_content_hash() in app/services/agent/memory_service.py."""
    normalized = " ".join((content or "").strip().casefold().split())
    try:
        from blake3 import blake3

        return blake3(normalized.encode("utf-8")).hexdigest()
    except Exception:
        return hashlib.blake2b(normalized.encode("utf-8"), digest_size=32).hexdigest()


def upgrade() -> None:
    # --- user_memories: L2/L3 columns --------------------------------------
    op.add_column(
        "user_memories",
        sa.Column("project_id", sa.UUID(), nullable=True),
    )
    op.add_column(
        "user_memories",
        sa.Column(
            "memory_layer", sa.String(length=20), nullable=False,
            server_default="l3_global",
        ),
    )
    op.add_column(
        "user_memories",
        sa.Column("source_task_id", sa.UUID(), nullable=True),
    )
    op.add_column(
        "user_memories",
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "user_memories",
        sa.Column(
            "is_active", sa.Boolean(), nullable=False, server_default="true",
        ),
    )
    op.add_column(
        "user_memories",
        sa.Column(
            "content_hash", sa.String(length=64), nullable=False,
            server_default="",
        ),
    )
    op.create_foreign_key(
        "fk_user_memories_project_id_projects",
        "user_memories", "projects", ["project_id"], ["id"],
        ondelete="CASCADE",
    )
    op.create_index(
        "ix_user_memories_project_id", "user_memories", ["project_id"]
    )
    op.create_index(
        "ix_user_memories_source_task_id", "user_memories", ["source_task_id"]
    )

    # Backfill: every pre-upgrade memory is global L3 and active; compute the
    # content hash in Python (no blake3 in SQL).
    bind = op.get_bind()
    rows = bind.execute(
        sa.text("SELECT id, content FROM user_memories")
    ).fetchall()
    for row_id, content in rows:
        bind.execute(
            sa.text(
                "UPDATE user_memories SET content_hash = :h, "
                "memory_layer = 'l3_global', is_active = true WHERE id = :id"
            ),
            {"h": _content_hash(content or ""), "id": row_id},
        )

    # Deactivate pre-existing duplicates so the active-only unique index can
    # be built (keep the earliest row per user/project/hash).
    op.execute(
        f"""
        UPDATE user_memories AS m
        SET is_active = false
        FROM (
            SELECT id,
                   ROW_NUMBER() OVER (
                       PARTITION BY user_id,
                                    COALESCE(project_id, '{_ZERO_UUID}'::uuid),
                                    content_hash
                       ORDER BY created_at, id
                   ) AS rn
            FROM user_memories
        ) ranked
        WHERE m.id = ranked.id AND ranked.rn > 1
        """
    )

    op.create_index(
        "uq_user_memories_user_project_hash_active",
        "user_memories",
        ["user_id", sa.text(f"COALESCE(project_id, '{_ZERO_UUID}'::uuid)"), "content_hash"],
        unique=True,
        postgresql_where=sa.text("is_active = true"),
    )
    op.create_index(
        "idx_user_memories_user_layer", "user_memories", ["user_id", "memory_layer"]
    )
    op.create_index(
        "idx_user_memories_user_project_layer",
        "user_memories", ["user_id", "project_id", "memory_layer"],
    )

    # --- memory_events: L1 stamps ------------------------------------------
    op.create_table(
        "memory_events",
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("project_id", sa.UUID(), nullable=True),
        sa.Column("surface", sa.String(length=20), nullable=False),
        sa.Column("label", sa.String(length=200), nullable=False),
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True),
            server_default=sa.func.now(), nullable=False,
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_memory_events_user_id", "memory_events", ["user_id"])
    op.create_index(
        "ix_memory_events_project_id", "memory_events", ["project_id"]
    )
    op.create_index(
        "ix_memory_events_created_at", "memory_events", ["created_at"]
    )
    op.create_index(
        "ix_memory_events_user_created",
        "memory_events",
        ["user_id", sa.text("created_at DESC")],
    )


def downgrade() -> None:
    op.drop_index("ix_memory_events_user_created", table_name="memory_events")
    op.drop_index("ix_memory_events_created_at", table_name="memory_events")
    op.drop_index("ix_memory_events_project_id", table_name="memory_events")
    op.drop_index("ix_memory_events_user_id", table_name="memory_events")
    op.drop_table("memory_events")

    op.drop_index(
        "idx_user_memories_user_project_layer", table_name="user_memories"
    )
    op.drop_index("idx_user_memories_user_layer", table_name="user_memories")
    op.drop_index(
        "uq_user_memories_user_project_hash_active", table_name="user_memories"
    )
    op.drop_index("ix_user_memories_source_task_id", table_name="user_memories")
    op.drop_index("ix_user_memories_project_id", table_name="user_memories")
    op.drop_constraint(
        "fk_user_memories_project_id_projects", "user_memories", type_="foreignkey"
    )
    op.drop_column("user_memories", "content_hash")
    op.drop_column("user_memories", "is_active")
    op.drop_column("user_memories", "last_accessed_at")
    op.drop_column("user_memories", "source_task_id")
    op.drop_column("user_memories", "memory_layer")
    op.drop_column("user_memories", "project_id")
