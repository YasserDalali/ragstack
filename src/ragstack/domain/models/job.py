from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .access import AccessGrant

Lane = Literal["ingest", "graph"]


class Job(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    lane: Lane
    tenant_id: str
    document_id: str
    source_name: str = ""
    path: str = ""
    grants: list[AccessGrant] = Field(default_factory=list)
    attempts: int = 0
    worker_id: str | None = None  # with `attempts`, names the claim that may still write to this job
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
