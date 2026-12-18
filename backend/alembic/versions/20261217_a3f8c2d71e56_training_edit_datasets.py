"""Add edit-dataset columns (mode, slots, slot, group_key).

Production does not run Alembic: the same columns are added by the matching
statements in api.main._MICRO_MIGRATIONS.
"""

from alembic import op

revision = "a3f8c2d71e56"
down_revision = "7c1e4a9b2d35"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE training_datasets ADD COLUMN IF NOT EXISTS mode VARCHAR(8) NOT NULL DEFAULT 'image'")
    op.execute("ALTER TABLE training_datasets ADD COLUMN IF NOT EXISTS slots JSON")
    op.execute("ALTER TABLE training_samples ADD COLUMN IF NOT EXISTS slot INTEGER")
    op.execute("ALTER TABLE training_samples ADD COLUMN IF NOT EXISTS group_key VARCHAR(255)")


def downgrade() -> None:
    op.drop_column("training_samples", "group_key")
    op.drop_column("training_samples", "slot")
    op.drop_column("training_datasets", "slots")
    op.drop_column("training_datasets", "mode")
