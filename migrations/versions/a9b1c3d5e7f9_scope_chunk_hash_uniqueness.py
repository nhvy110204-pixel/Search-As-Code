"""Scope chunk hash uniqueness per document and repair cross-document links.

Revision ID: a9b1c3d5e7f9
Revises: f5a7c9e1b3d5
Create Date: 2026-12-05 10:00:00.000000

"""

from alembic import op


revision = "a9b1c3d5e7f9"
down_revision = "f5a7c9e1b3d5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Chunk rows are owned by exactly one document: their Qdrant payload carries
    # the owning document/project, so identical content may exist in many
    # documents without sharing a single row.
    op.execute('DROP INDEX IF EXISTS "idx_chunks_hash_unique"')
    op.execute(
        'CREATE UNIQUE INDEX IF NOT EXISTS "idx_chunks_document_hash_unique" '
        'ON "document_chunks" ("document_id", "chunk_hash") '
        'WHERE "is_deleted" IS FALSE'
    )

    # Links pointing at a chunk owned by another document are unreachable:
    # retrieval filters vectors by the payload project/document of the chunk.
    op.execute(
        """
        DELETE FROM document_chunk_links l
        USING document_chunks c
        WHERE l.chunk_id = c.id
          AND l.document_id <> c.document_id
        """
    )

    # chunk_count previously counted foreign chunks, so resync it with the
    # chunks each document actually owns.
    op.execute(
        """
        UPDATE documents d
        SET chunk_count = c.cnt
        FROM (
            SELECT document_id, COUNT(*) AS cnt
            FROM document_chunks
            WHERE is_deleted IS FALSE
            GROUP BY document_id
        ) c
        WHERE d.id = c.document_id
          AND d.chunk_count <> c.cnt
        """
    )
    op.execute(
        """
        UPDATE documents d
        SET chunk_count = 0
        WHERE d.chunk_count <> 0
          AND NOT EXISTS (
              SELECT 1
              FROM document_chunks c
              WHERE c.document_id = d.id
                AND c.is_deleted IS FALSE
          )
        """
    )


def downgrade() -> None:
    # Global uniqueness can only be restored by dropping the duplicated rows.
    op.execute(
        """
        DELETE FROM document_chunk_links l
        USING document_chunks c
        WHERE l.chunk_id = c.id
          AND c.id NOT IN (
              SELECT DISTINCT ON (chunk_hash) id
              FROM document_chunks
              WHERE is_deleted IS FALSE
              ORDER BY chunk_hash, created_at, id
          )
        """
    )
    op.execute(
        """
        DELETE FROM document_chunks c
        WHERE c.is_deleted IS FALSE
          AND c.id NOT IN (
              SELECT DISTINCT ON (chunk_hash) id
              FROM document_chunks
              WHERE is_deleted IS FALSE
              ORDER BY chunk_hash, created_at, id
          )
        """
    )
    op.execute('DROP INDEX IF EXISTS "idx_chunks_document_hash_unique"')
    op.execute(
        'CREATE UNIQUE INDEX IF NOT EXISTS "idx_chunks_hash_unique" '
        'ON "document_chunks" ("chunk_hash")'
    )
