"""Add a partial GIN index for project-scoped lexical chunk search."""

from alembic import op


revision = "f5a7c9e1b3d5"
down_revision = "f4c6e8a0b2d4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Concurrent creation avoids blocking chat and ingestion during rollout.
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_document_chunks_content_fts "
            "ON document_chunks USING gin (to_tsvector('simple', content)) "
            "WHERE is_deleted IS FALSE"
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_content_fts")
