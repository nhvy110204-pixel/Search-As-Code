"""agent tools: add cached_tokens to agent_tool_calls audit table (SPEED_ACCURACY_PLAN Lát A)

Revision ID: a1c9e7f3b502
Revises: b3c4d5e6f7a8
Create Date: 2026-12-15
"""

import sqlalchemy as sa
from alembic import op

revision = "a1c9e7f3b502"
down_revision = "b3c4d5e6f7a8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agent_tool_calls",
        sa.Column("cached_tokens", sa.Integer(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("agent_tool_calls", "cached_tokens")
