"""Training runs without a dataset (LoRA tester) and run notes.

Production does not run Alembic: the same changes are made by the matching
statements in api.main._MICRO_MIGRATIONS.
"""

import sqlalchemy as sa
from alembic import op

revision = "c7e4f1a92b30"
down_revision = "a3f8c2d71e56"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE training_runs ALTER COLUMN dataset_id DROP NOT NULL")
    op.execute("ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS notes TEXT")


def downgrade() -> None:
    op.drop_column("training_runs", "notes")
    # 有测试器任务(dataset_id 为 NULL)时这一步会失败:先删掉那些任务再降级。
    op.alter_column("training_runs", "dataset_id", existing_type=sa.String(32), nullable=False)
