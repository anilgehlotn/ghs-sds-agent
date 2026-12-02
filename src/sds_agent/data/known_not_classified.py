"""The substances a source states do not meet GHS hazard criteria.

A resolved substance carrying no classification is ambiguous: it means either that the
substance has no hazards or that no reachable source has its data, and a ``SubstanceRecord``
cannot tell the two apart. The second case is a silent under-classification, so L5 treats an
empty classification list as a failure and reads this list to find the substances for which
the first case is actually documented.

Every entry needs a source whose text states the absence rather than merely failing to state a
hazard, and the loader enforces that: an entry with no quoted statement, or no source
reference, is rejected when the file is read. An entry here suppresses a compliance failure,
which makes it the one place in this project where an unsourced value would do the most damage.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from sds_agent.models import SourceRef, SubstanceRecord

KNOWN_NOT_CLASSIFIED_PATH = Path("data/curated/known_not_classified.yaml")


class KnownNotClassifiedError(RuntimeError):
    """The list is missing, malformed, or has an entry with nothing behind it."""


@dataclass(frozen=True)
class NotClassifiedEntry:
    """One substance a source states is not classified, and the source."""

    cas: str
    names: tuple[str, ...]
    statement: str
    """The source's own words, quoted. Never paraphrased."""

    source: SourceRef
    dissent: str = ""
    """Anything in the source that disagrees, where it is an aggregate of notifications."""

    cid: int | None = None

    def describe(self) -> str:
        """One line for a compliance report or an appendix."""
        return f"{self.statement.strip()} — {self.source.reference}"


@lru_cache(maxsize=4)
def load_known_not_classified(
    path: Path | str = KNOWN_NOT_CLASSIFIED_PATH,
) -> dict[str, NotClassifiedEntry]:
    """Load the list, keyed by CAS number.

    A missing file is not an error: the list is an exception table, and an empty one simply
    means every unclassified substance is reported. A malformed entry *is* an error, because
    the alternative is silently failing to suppress a check the reviewer expected suppressed.
    """
    file_path = Path(path)
    if not file_path.exists():
        return {}
    try:
        payload = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise KnownNotClassifiedError(f"{file_path}: not valid YAML ({error})") from error

    substances = payload.get("substances") or {}
    if not isinstance(substances, dict):
        raise KnownNotClassifiedError(
            f"{file_path}: 'substances' must be a mapping of CAS number to entry"
        )

    loaded: dict[str, NotClassifiedEntry] = {}
    for cas, raw in substances.items():
        loaded[str(cas).strip()] = _entry(file_path, str(cas).strip(), raw)
    return loaded


def _entry(file_path: Path, cas: str, raw: Any) -> NotClassifiedEntry:
    """One validated entry, or an error naming what it is missing."""
    if not isinstance(raw, dict):
        raise KnownNotClassifiedError(f"{file_path}: entry {cas} is not a mapping")

    statement = str(raw.get("statement") or "").strip()
    if not statement:
        raise KnownNotClassifiedError(
            f"{file_path}: entry {cas} has no 'statement'. Quote the text that states this "
            "substance does not meet GHS hazard criteria; an entry suppresses a compliance "
            "check and may not rest on nothing."
        )

    source_raw = raw.get("source")
    if not isinstance(source_raw, dict) or not str(source_raw.get("reference") or "").strip():
        raise KnownNotClassifiedError(
            f"{file_path}: entry {cas} has no 'source' with a 'reference'. Name where the "
            "statement was read, so a reviewer can check it."
        )
    try:
        source = SourceRef.model_validate(source_raw)
    except ValueError as error:
        raise KnownNotClassifiedError(
            f"{file_path}: entry {cas} has a bad source: {error}"
        ) from error

    names = raw.get("names") or []
    if isinstance(names, str):
        names = [names]
    return NotClassifiedEntry(
        cas=cas,
        names=tuple(str(name).strip().casefold() for name in names),
        statement=statement,
        source=source,
        dissent=str(raw.get("dissent") or "").strip(),
        cid=int(raw["cid"]) if raw.get("cid") is not None else None,
    )


def entry_for(
    record: SubstanceRecord, path: Path | str = KNOWN_NOT_CLASSIFIED_PATH
) -> NotClassifiedEntry | None:
    """The list entry covering one record, if it has one.

    Matched on CAS first, because that is what identifies a substance; the input name is a
    fallback for a record the resolver identified without finding a CAS.
    """
    known = load_known_not_classified(path)
    if record.cas and record.cas.strip() in known:
        return known[record.cas.strip()]
    name = record.input_name.strip().casefold()
    for entry in known.values():
        if name in entry.names:
            return entry
    return None
