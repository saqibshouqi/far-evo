"""Shared primitives: ids, clocks, JSON aliases, base model."""

from __future__ import annotations

import secrets
import time
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

# 2 = Phase 1 (additive over 1: documents written by Week-1 code still load; new fields have defaults)
SCHEMA_VERSION = 2

JsonDict = dict[str, Any]


def new_id() -> str:
    """Time-sortable 24-hex-char id (ms timestamp prefix + random suffix), usable as Mongo ``_id``."""
    return f"{int(time.time() * 1000):012x}{secrets.token_hex(6)}"


def utcnow() -> datetime:
    """Timezone-aware UTC now. Never use naive datetimes anywhere in this codebase."""
    return datetime.now(UTC)


class FarModel(BaseModel):
    """Base for all persisted/API models: strict about unknown fields, enums stay enums."""

    # serialization defaults required: responses always include defaulted fields, so the generated
    # OpenAPI/TypeScript types must not mark them optional.
    model_config = ConfigDict(
        extra="forbid", protected_namespaces=(), json_schema_serialization_defaults_required=True
    )
