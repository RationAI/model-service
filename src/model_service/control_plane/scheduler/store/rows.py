"""Map durable execution records and their JSON values to PostgreSQL columns.

Constraints enforce replay uniqueness and valid lease/error combinations. ORM rows stay
inside persistence; the scheduler and worker receive domain records.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    DateTime,
    Enum,
    Integer,
    LargeBinary,
    Text,
    UniqueConstraint,
    false,
    func,
    literal,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from model_service.contracts.json_values import JsonValue
from model_service.contracts.scheduling import ExecutionStatus
from model_service.control_plane.scheduler.internal_state import WorkKind


DEFAULT_SCHEMA = "model_service"


class Base(DeclarativeBase):
    """Collect execution ORM mappings for schema-name translation; Yoyo owns DDL."""


class ExecutionRow(Base):
    """Map one execution, including encrypted context, replay identity, pending work, counters, leases, and stored outcomes."""

    __tablename__ = "executions"
    __table_args__ = (
        UniqueConstraint("provider", "submission_key"),
        {"schema": DEFAULT_SCHEMA},
    )

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True)
    provider: Mapped[str] = mapped_column(Text)
    submission_key: Mapped[str] = mapped_column(Text)
    request_fingerprint: Mapped[str] = mapped_column(Text)
    pipeline_id: Mapped[str] = mapped_column(Text)
    models: Mapped[list[str]] = mapped_column(ARRAY(Text))
    pipeline_digest: Mapped[str] = mapped_column(Text)
    pipeline: Mapped[dict[str, JsonValue]] = mapped_column(JSONB)
    status: Mapped[ExecutionStatus] = mapped_column(
        Enum(
            ExecutionStatus,
            native_enum=False,
            create_constraint=True,
            length=None,
            values_callable=lambda enum: [status.value for status in enum],
        )
    )
    # Invocations and results are decoded per row, so one that this version
    # cannot read fails only its own execution.
    invocation: Mapped[dict[str, JsonValue]] = mapped_column(JSONB)
    protected_context: Mapped[bytes] = mapped_column(LargeBinary)
    deadline_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    terminal_report_deadline_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    work_kind: Mapped[WorkKind | None] = mapped_column(
        Enum(
            WorkKind,
            native_enum=False,
            create_constraint=True,
            length=None,
            values_callable=lambda enum: [kind.value for kind in enum],
        )
    )
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    processing_attempts: Mapped[int] = mapped_column(server_default=literal(0))
    processing_rejections: Mapped[int] = mapped_column(server_default=literal(0))
    finish_attempts: Mapped[int] = mapped_column(server_default=literal(0))
    finish_mutation_started: Mapped[bool] = mapped_column(server_default=false())
    lease_owner: Mapped[str | None] = mapped_column(Text)
    fencing_token: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    result: Mapped[dict[str, JsonValue] | None] = mapped_column(
        JSONB(none_as_null=True)
    )
    error_code: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    priority: Mapped[int] = mapped_column(Integer, server_default=literal(1))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.clock_timestamp()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.clock_timestamp()
    )
