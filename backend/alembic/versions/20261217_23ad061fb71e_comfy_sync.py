"""ComfyUI saved workflow bindings and undo history."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "23ad061fb71e"
down_revision = "3086dd44af5b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "comfy_sync",
        sa.Column("template_id", sa.BigInteger(), sa.ForeignKey("comfy_templates.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("binding", JSONB(), nullable=False),
        sa.Column("history", JSONB(), nullable=False),
        sa.Column("error", sa.String(300)),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_table("comfy_sync")
