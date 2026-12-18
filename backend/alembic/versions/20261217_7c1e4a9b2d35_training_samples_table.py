"""Move training samples into their own table (schema record only).

Production does not run Alembic: tables come from create_all and legacy JSON rows are
copied by services.training_datasets.migrate_legacy_samples() on startup.
"""

from alembic import op
import sqlalchemy as sa

revision = "7c1e4a9b2d35"
down_revision = "3086dd44af5b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "training_folders",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("dataset_id", sa.String(32), sa.ForeignKey("training_datasets.id"), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.UniqueConstraint("dataset_id", "name", name="uq_training_folders_dataset_name"),
        if_not_exists=True,
    )
    op.create_index("ix_training_folders_dataset_id", "training_folders", ["dataset_id"], if_not_exists=True)
    op.create_table(
        "training_samples",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("dataset_id", sa.String(32), sa.ForeignKey("training_datasets.id"), nullable=False),
        sa.Column("folder_id", sa.String(32), sa.ForeignKey("training_folders.id", ondelete="SET NULL")),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("stem", sa.String(255), nullable=False),
        sa.Column("file", sa.String(64), nullable=False),
        sa.Column("caption", sa.Text(), nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("size", sa.Integer()),
        sa.Column("sha256", sa.String(64)),
        sa.Column("dhash", sa.String(16)),
        sa.Column("caption_model", sa.Text()),
        sa.Column("caption_instruction", sa.Text()),
        sa.Column("caption_error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("dataset_id", "stem", name="uq_training_samples_dataset_stem"),
        if_not_exists=True,
    )
    op.create_index("ix_training_samples_dataset_id", "training_samples", ["dataset_id"], if_not_exists=True)


def downgrade() -> None:
    op.drop_table("training_samples")
    op.drop_table("training_folders")
