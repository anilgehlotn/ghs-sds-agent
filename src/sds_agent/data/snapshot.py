"""Read the committed substance snapshot, so everything downstream runs offline.

The snapshot is written by ``scripts/build_substance_snapshot.py``. The evaluation, the tests
and the app all read it, which keeps every run reproducible and free of network access.
"""

import json
from functools import lru_cache
from pathlib import Path

from sds_agent.models import SubstanceRecord

SNAPSHOT_PATH = Path("data/snapshots/substances.json")


class SnapshotError(RuntimeError):
    """The snapshot is missing or does not parse."""


@lru_cache(maxsize=4)
def load_snapshot(path: Path | str = SNAPSHOT_PATH) -> dict[str, SubstanceRecord]:
    """Load the snapshot, keyed by the input name, case-insensitively."""
    file_path = Path(path)
    if not file_path.exists():
        raise SnapshotError(
            f"{file_path} not found. Build it with "
            "`uv run python scripts/build_substance_snapshot.py`."
        )
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SnapshotError(f"{file_path}: not valid JSON ({error})") from error

    records = payload.get("substances") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise SnapshotError(f"{file_path}: expected a list of substance records")

    loaded: dict[str, SubstanceRecord] = {}
    for raw in records:
        record = SubstanceRecord.model_validate(raw)
        loaded[record.input_name.strip().casefold()] = record
    return loaded


def get_snapshot_record(
    iupac_name: str, path: Path | str = SNAPSHOT_PATH
) -> SubstanceRecord | None:
    """One record from the snapshot, or None when the name is not in it."""
    return load_snapshot(path).get(iupac_name.strip().casefold())
