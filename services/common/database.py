from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, Text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from services.common.config import get_settings


class Base(DeclarativeBase):
    pass


class StreamRecord(Base):
    __tablename__ = "streams"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), default="stopped")
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class DetectionRecord(Base):
    __tablename__ = "detections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    stream_id: Mapped[str] = mapped_column(ForeignKey("streams.id", ondelete="CASCADE"))
    type: Mapped[str] = mapped_column(String(64))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    confidence: Mapped[float] = mapped_column(Float)


class LogRecord(Base):
    __tablename__ = "logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    service_name: Mapped[str] = mapped_column(String(64))
    message: Mapped[str] = mapped_column(Text)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class ProfanityTerm(Base):
    __tablename__ = "profanity_terms"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    term: Mapped[str] = mapped_column(Text)
    normalized_term: Mapped[str] = mapped_column(Text, index=True, unique=True)
    compact_term: Mapped[str] = mapped_column(Text, index=True)
    language: Mapped[str] = mapped_column(String(16), default="mixed")
    source: Mapped[str] = mapped_column(String(64), default="seed")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


def build_sessionmaker(service_name: str) -> async_sessionmaker[AsyncSession]:
    settings = get_settings(service_name)
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    return async_sessionmaker(engine, expire_on_commit=False)


def build_engine(service_name: str) -> AsyncEngine:
    settings = get_settings(service_name)
    return create_async_engine(settings.database_url, pool_pre_ping=True)
