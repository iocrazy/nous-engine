"""Training queue order (reordering queued runs).

Production does not run Alembic: the same change is made by the matching
statement in api.main._MICRO_MIGRATIONS.
"""

from alembic import op

revision = "e2b9d4c61f07"
down_revision = "c7e4f1a92b30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS queue_order DOUBLE PRECISION")


def downgrade() -> None:
    op.drop_column("training_runs", "queue_order")
