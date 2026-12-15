"""SQLAlchemy ORM 模型：api_keys / request_logs / tasks / runtime_config / pipeline_runs。"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    key_prefix: Mapped[str] = mapped_column(String(16))          # 只用于展示
    name: Mapped[str] = mapped_column(String(128), default="")
    note: Mapped[str] = mapped_column(Text, default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    rate_limit_per_min: Mapped[int] = mapped_column(Integer, default=0)   # 0 = 不限
    daily_quota: Mapped[int] = mapped_column(Integer, default=0)          # 0 = 不限
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_calls: Mapped[int] = mapped_column(Integer, default=0)


class RequestLog(Base):
    """每次 /v1/* 调用一行（含被鉴权拒绝的）。"""

    __tablename__ = "request_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    api_key_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    api_key_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    endpoint: Mapped[str] = mapped_column(String(64))
    method: Mapped[str] = mapped_column(String(8), default="POST")
    status_code: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)          # 总耗时
    score_ms: Mapped[int] = mapped_column(Integer, default=0)            # 其中打分耗时
    model: Mapped[str | None] = mapped_column(String(32), nullable=True)  # 模型包版本
    date: Mapped[str | None] = mapped_column(String(10), nullable=True)   # 实际打分日
    n_instruments: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_scored: Mapped[int | None] = mapped_column(Integer, nullable=True)
    task_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (Index("ix_request_logs_ts_status", "ts", "status_code"),)


class TaskRecord(Base):
    """异步评分任务（/v1/score/async 提交，/v1/tasks/{id} 查询）。"""

    __tablename__ = "tasks"

    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    api_key_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)   # queued|running|succeeded|failed
    model: Mapped[str] = mapped_column(String(32), default="")
    params: Mapped[str | None] = mapped_column(Text, nullable=True)     # JSON
    result: Mapped[str | None] = mapped_column(Text, nullable=True)     # JSON
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    queue_ms: Mapped[float] = mapped_column(Float, default=0.0)
    score_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class RuntimeConfigRow(Base):
    __tablename__ = "runtime_config"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)                            # JSON
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class PipelineRun(Base):
    """每次流水线（每日同步）一行。"""

    __tablename__ = "pipeline_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)       # run_<UTC 时间戳>
    trigger: Mapped[str] = mapped_column(String(16), default="cron")    # cron|manual|catchup|bootstrap
    status: Mapped[str] = mapped_column(String(16), default="running", index=True)
    target_date: Mapped[str | None] = mapped_column(String(10), nullable=True)
    ready_date: Mapped[str | None] = mapped_column(String(10), nullable=True)
    stage: Mapped[str] = mapped_column(String(32), default="")
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)    # JSON
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
