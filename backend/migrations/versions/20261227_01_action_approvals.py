"""Add persisted supervisor action approvals.

This is an incremental adoption migration. Existing deployments may already
have the table because the application currently runs metadata.create_all().
The upgrade therefore leaves an existing table intact.

Revision ID: 20261227_01
Revises:
Create Date: 2026-12-27
"""

from alembic import context, op
import sqlalchemy as sa
from sqlalchemy import inspect

revision = "20261227_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if context.is_offline_mode() or not inspect(bind).has_table("action_approvals"):
        op.create_table(
            "action_approvals",
            sa.Column(
                "grievance_id",
                sa.Integer(),
                sa.ForeignKey("grievances.id"),
                primary_key=True,
            ),
            sa.Column("status", sa.String(), nullable=False),
            sa.Column("reason", sa.Text(), nullable=False),
            sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("decided_by", sa.String(), nullable=True),
            sa.Column("decision_reason", sa.Text(), nullable=True),
            sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
            sa.CheckConstraint(
                "status IN ('PENDING', 'APPROVED', 'REJECTED')",
                name="valid_action_approval_status",
            ),
        )
        op.create_index(
            "ix_action_approvals_status",
            "action_approvals",
            ["status"],
            unique=False,
        )


def downgrade() -> None:
    # The table can predate Alembic tracking. Keep its rows during downgrade.
    pass
