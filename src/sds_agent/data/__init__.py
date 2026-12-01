"""Substance data layer: identity resolution and sourced hazard data."""

from sds_agent.data.http import CachedHttpClient, HttpError
from sds_agent.data.resolver import Identity, is_valid_cas, resolve_name
from sds_agent.data.service import get_substance
from sds_agent.data.snapshot import (
    SNAPSHOT_PATH,
    SnapshotError,
    get_snapshot_record,
    load_snapshot,
)

__all__ = [
    "SNAPSHOT_PATH",
    "CachedHttpClient",
    "HttpError",
    "Identity",
    "SnapshotError",
    "get_snapshot_record",
    "get_substance",
    "is_valid_cas",
    "load_snapshot",
    "resolve_name",
]
