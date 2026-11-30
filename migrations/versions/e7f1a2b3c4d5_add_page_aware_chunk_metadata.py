"""add page-aware chunk metadata

Revision ID: e7f1a2b3c4d5
Revises: fc49b22aec3b
Create Date: 2026-11-05 14:30:50.971000
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "e7f1a2b3c4d5"
down_revision = ("fc49b22aec3b", "1bd0446f1053")
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("page_index", sa.Integer(), nullable=True))
    op.add_column("document_chunks", sa.Column("crop", postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.add_column(
        "document_chunks",
        sa.Column("asset_type", sa.String(length=30), nullable=False, server_default=sa.text("'text'")),
    )
    op.add_column(
        "document_chunks",
        sa.Column(
            "image_refs",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column("document_chunks", sa.Column("source_digest", sa.String(length=64), nullable=True))
    op.add_column("document_chunks", sa.Column("parser_signature", sa.String(length=64), nullable=True))
    op.add_column(
        "document_chunks",
        sa.Column("source_schema_version", sa.Integer(), nullable=False, server_default=sa.text("1")),
    )
    op.create_index(
        "idx_document_chunks_document_page_index",
        "document_chunks",
        ["document_id", "page_index"],
    )
    op.create_index(
        "idx_document_chunks_document_asset_type",
        "document_chunks",
        ["document_id", "asset_type"],
    )


def downgrade() -> None:
    op.drop_index("idx_document_chunks_document_asset_type", table_name="document_chunks")
    op.drop_index("idx_document_chunks_document_page_index", table_name="document_chunks")
    op.drop_column("document_chunks", "source_schema_version")
    op.drop_column("document_chunks", "parser_signature")
    op.drop_column("document_chunks", "source_digest")
    op.drop_column("document_chunks", "image_refs")
    op.drop_column("document_chunks", "asset_type")
    op.drop_column("document_chunks", "crop")
    op.drop_column("document_chunks", "page_index")
