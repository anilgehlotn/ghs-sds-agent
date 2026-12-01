#!/usr/bin/env python3
"""Resolve every evaluation substance and write ``data/snapshots/substances.json``.

This is the only script that reaches the network for substance data. The snapshot it writes is
committed, so the evaluation, the tests and the app all run offline and reproducibly.

Usage::

    uv run python scripts/build_substance_snapshot.py
    uv run python scripts/build_substance_snapshot.py --offline   # cache only, no requests
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sds_agent.data.curated import CURATED_PATH, load_curated  # noqa: E402
from sds_agent.data.http import CachedHttpClient, HttpError  # noqa: E402
from sds_agent.data.service import get_substance  # noqa: E402
from sds_agent.models import SubstanceRecord  # noqa: E402

MIXTURE_DIR = Path("eval/mixtures")
SNAPSHOT_PATH = Path("data/snapshots/substances.json")


def evaluation_names() -> list[str]:
    """Every distinct component name used by the evaluation mixtures."""
    names: dict[str, None] = {}
    for path in sorted(MIXTURE_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for component in data.get("components") or []:
            name = str(component.get("iupac_name", "")).strip()
            if name:
                names.setdefault(name, None)
    return list(names)


def summarise(record: SubstanceRecord, curated_cas: set[str]) -> str:
    """One line describing what was resolved for a substance."""
    source = "none"
    if record.cas in curated_cas:
        source = "curated Annex VI"
    elif record.classifications:
        source = record.classifications[0].source.source_type
    codes = ",".join(c.h_code for c in record.classifications) or "-"
    return (
        f"{record.input_name:24} {str(record.cid or '-'):>9} {str(record.cas or '-'):>12}  "
        f"{source:14} {len(record.classifications):2} cls  "
        f"{len(record.specific_concentration_limits):2} scl  "
        f"{len(record.m_factors):2} M  {len(record.acute_toxicity_estimates):2} ATE  "
        f"{len(record.data_gaps):2} gaps  {codes}"
    )


def main(argv: list[str] | None = None) -> int:
    """Resolve every evaluation substance and write the snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use the cache only")
    parser.add_argument("--output", type=Path, default=SNAPSHOT_PATH)
    parser.add_argument("--curated", type=Path, default=CURATED_PATH)
    args = parser.parse_args(argv)

    names = evaluation_names()
    if not names:
        print(f"ERROR: no components found in {MIXTURE_DIR}", file=sys.stderr)
        return 1

    curated = load_curated(args.curated)
    curated_cas = set(curated)
    print(f"curated Annex VI entries available: {len(curated_cas) or 'none'}")
    print(f"resolving {len(names)} substances\n")

    records: list[SubstanceRecord] = []
    failures: list[str] = []
    with CachedHttpClient(offline=args.offline) as client:
        for name in names:
            try:
                record = get_substance(name, client, curated_path=args.curated)
            except HttpError as error:
                failures.append(f"{name}: {error}")
                continue
            records.append(record)
            print(summarise(record, curated_cas))

    if failures:
        print("\nERROR: these substances could not be fetched:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print("Nothing was written.", file=sys.stderr)
        return 1

    unresolved = [r.input_name for r in records if not r.resolved]
    payload = {
        "metadata": {
            "built": dt.date.today().isoformat(),
            "generator": "scripts/build_substance_snapshot.py",
            "curated_annex_vi_entries": sorted(curated_cas),
            "unresolved": unresolved,
            "note": (
                "Classifications are sourced per value; see each SourceRef. Specific "
                "concentration limits, M-factors and ATEs come only from the curated EU CLP "
                "Annex VI file, so they are absent while that file is empty."
            ),
        },
        "substances": [json.loads(record.model_dump_json()) for record in records],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nunresolved: {', '.join(unresolved) or 'none'}")
    print(f"written: {args.output} ({len(records)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
