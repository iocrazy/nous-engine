"""音色库:一个音色 = 一个名字 + 若干段参考音(各带逐字稿),所有能克隆的模型共用。

与旧的 `voice_presets`(绑定单个引擎的参数预设)是两回事,互不引用。
参考音的字节直接存库:片段很短(每段上限见 `services/voice_library.py`),
省掉一个要跟着备份、跟着部署走的文件目录。
"""
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger, Column, DateTime, Float, ForeignKey, Integer, JSON, LargeBinary, String,
)
from sqlalchemy.orm import deferred

from src.models.database import Base
from src.utils.snowflake import snowflake_id


def _now() -> datetime:
    return datetime.now(timezone.utc)


class LibraryVoice(Base):
    __tablename__ = "library_voices"

    id = Column(BigInteger, primary_key=True, default=snowflake_id)
    name = Column(String(100), nullable=False, unique=True)
    description = Column(String(500), nullable=False, default="")
    tags = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), default=_now)
    updated_at = Column(DateTime(timezone=True), default=_now, onupdate=_now)


class LibraryVoiceClip(Base):
    __tablename__ = "library_voice_clips"

    id = Column(BigInteger, primary_key=True, default=snowflake_id)
    voice_id = Column(
        BigInteger, ForeignKey("library_voices.id", ondelete="CASCADE"),
        nullable=False, index=True)
    text = Column(String(1000), nullable=False)
    mime = Column(String(64), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    seconds = Column(Float, nullable=True)  # 只有 WAV 算得出来,其余格式为 NULL
    audio = deferred(Column(LargeBinary, nullable=False))  # 列表查询不捞字节
    created_at = Column(DateTime(timezone=True), default=_now)
