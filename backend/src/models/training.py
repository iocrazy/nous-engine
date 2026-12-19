from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.database import Base


class TrainingDataset(Base):
    __tablename__ = "training_datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    # 旧的素材 JSON 列:素材已迁到 training_samples,这里只留给启动迁移读取,搬完写成 []。
    legacy_samples: Mapped[list[dict]] = mapped_column("samples", JSON, default=list)
    # 建后不可改:'image' 普通数据集,'edit' 编辑数据集(1–4 路输入 → 一路输出)。
    mode: Mapped[str] = mapped_column(String(8), default="image", server_default="image")
    # 输入分类名列表(编辑模式);普通模式为 NULL。
    slots: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class TrainingFolder(Base):
    __tablename__ = "training_folders"
    __table_args__ = (UniqueConstraint("dataset_id", "name", name="uq_training_folders_dataset_name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("training_datasets.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    position: Mapped[int] = mapped_column(Integer, default=0)


class TrainingSample(Base):
    __tablename__ = "training_samples"
    __table_args__ = (UniqueConstraint("dataset_id", "stem", name="uq_training_samples_dataset_stem"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("training_datasets.id"), index=True)
    folder_id: Mapped[str | None] = mapped_column(ForeignKey("training_folders.id", ondelete="SET NULL"))
    position: Mapped[int] = mapped_column(Integer, default=0)
    name: Mapped[str] = mapped_column(String(255))
    stem: Mapped[str] = mapped_column(String(255))
    file: Mapped[str] = mapped_column(String(64))
    caption: Mapped[str] = mapped_column(Text, default="")
    origin: Mapped[str] = mapped_column(String(16))
    type: Mapped[str] = mapped_column(String(32))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    size: Mapped[int | None] = mapped_column(Integer)
    sha256: Mapped[str | None] = mapped_column(String(64))
    dhash: Mapped[str | None] = mapped_column(String(16))
    caption_model: Mapped[str | None] = mapped_column(Text)
    caption_instruction: Mapped[str | None] = mapped_column(Text)
    caption_error: Mapped[str | None] = mapped_column(Text)
    # NULL = 普通模式,0 = 输出,1..n = 第 n 路输入。
    slot: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # NULL = 用 stem 推导的组键;手动归组时写入。
    group_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # NULL = 不属于任何数据集(LoRA 测试器任务)。
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("training_datasets.id"), nullable=True)
    name: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    spec: Mapped[dict] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    notes: Mapped[str | None] = mapped_column(Text)
    # 排队顺序:小的先跑。NULL(旧行、自动样图)按 created_at 的 epoch 秒排,与新任务同一刻度。
    queue_order: Mapped[float | None] = mapped_column(Float)


class TrainingDownload(Base):
    __tablename__ = "training_downloads"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    source: Mapped[str] = mapped_column(String(20))
    state: Mapped[str] = mapped_column(String(24))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
