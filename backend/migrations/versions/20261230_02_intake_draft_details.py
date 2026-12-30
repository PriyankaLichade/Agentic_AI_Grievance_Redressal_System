"""Persist structured intake fields and per-field follow-up attempts.

Revision ID: 20261230_02
Revises: 20261227_01
"""

from alembic import context, op
import sqlalchemy as sa
from sqlalchemy import inspect

revision = "20261230_02"
down_revision = "20261227_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if context.is_offline_mode() or not inspect(bind).has_table("intake_draft_details"):
        op.create_table(
            "intake_draft_details",
            sa.Column(
                "draft_id",
                sa.String(),
                sa.ForeignKey("intake_drafts.id", ondelete="CASCADE"),
                primary_key=True,
            ),
            sa.Column("structured_data", sa.JSON(), nullable=False),
            sa.Column("field_attempts", sa.JSON(), nullable=False),
            sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )


def downgrade() -> None:
    # Keep draft state during downgrade; the table may have been created by
    # metadata.create_all before this revision was applied.
    pass
