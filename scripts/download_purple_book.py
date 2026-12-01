#!/usr/bin/env python3
"""Download the UN GHS Purple Book (Rev. 11, English) and record what was downloaded.

UNECE serves its files behind a Cloudflare challenge that refuses automated clients, so this
download usually cannot be scripted. When it fails the script says so and exits non-zero rather
than carrying on with a partial or wrong file. Fetch it once in a browser from

    https://unece.org/sites/default/files/2025-09/GHS%20Rev11e.pdf

save it as ``data/cache/ghs_rev11_en.pdf``, and run this script with ``--verify`` to record the
file's SHA-256 and page count.

Usage::

    uv run python scripts/download_purple_book.py            # try to download
    uv run python scripts/download_purple_book.py --verify   # record a manually saved file
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

CACHE_DIR = Path("data/cache")
DEFAULT_PATH = CACHE_DIR / "ghs_rev11_en.pdf"
MANIFEST_PATH = CACHE_DIR / "purple_book_manifest.json"
SOURCE_URL = "https://unece.org/sites/default/files/2025-09/GHS%20Rev11e.pdf"
SOURCE_PAGE = "https://unece.org/transport/standards/transport/dangerous-goods/ghs-rev11-2025"
USER_AGENT = "ghs-sds-agent-build-script/0.1"
PDF_MAGIC = b"%PDF-"
MIN_PLAUSIBLE_BYTES = 1_000_000
"""The Purple Book is several megabytes; anything smaller is a challenge page, not the book."""


def sha256_of(path: Path) -> str:
    """The file's SHA-256, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def page_count(path: Path) -> int:
    """How many pages the PDF has."""
    import pymupdf

    with pymupdf.open(path) as document:
        return document.page_count


def check_is_pdf(path: Path) -> None:
    """Fail unless the file really is a PDF of plausible size."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        magic = handle.read(len(PDF_MAGIC))
    if magic != PDF_MAGIC:
        raise RuntimeError(
            f"{path} does not start with {PDF_MAGIC!r} — it is probably an HTML challenge page"
        )
    if size < MIN_PLAUSIBLE_BYTES:
        raise RuntimeError(f"{path} is only {size} bytes, too small to be the Purple Book")


def write_manifest(path: Path, *, url: str, downloaded: bool) -> dict[str, object]:
    """Record the file name, URL, SHA-256 and page count."""
    manifest = {
        "file_name": path.name,
        "local_path": str(path),
        "source_url": url,
        "source_page": SOURCE_PAGE,
        "revision": "Rev.11 (2025)",
        "sha256": sha256_of(path),
        "size_bytes": path.stat().st_size,
        "page_count": page_count(path),
        "retrieved_date": dt.date.today().isoformat(),
        "obtained": "scripted download" if downloaded else "saved manually from a browser",
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def report(manifest: dict[str, object]) -> None:
    """Print what was recorded."""
    print("Purple Book recorded:")
    for key in (
        "file_name",
        "source_url",
        "revision",
        "sha256",
        "size_bytes",
        "page_count",
        "obtained",
    ):
        print(f"  {key:14} {manifest[key]}")
    print(f"  manifest       {MANIFEST_PATH}")


def try_download(path: Path, url: str) -> bool:
    """Attempt the download. Returns False when the server refuses an automated client."""
    import httpx

    try:
        with httpx.Client(
            timeout=120.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        ) as client:
            response = client.get(url)
    except httpx.HTTPError as error:
        print(f"download failed: {type(error).__name__}: {error}", file=sys.stderr)
        return False

    if response.status_code != 200 or not response.content.startswith(PDF_MAGIC):
        detail = (
            "Cloudflare challenge"
            if response.headers.get("cf-mitigated") == "challenge"
            else f"HTTP {response.status_code}, {response.headers.get('content-type')}"
        )
        print(f"download refused by the server ({detail})", file=sys.stderr)
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return True


def main(argv: list[str] | None = None) -> int:
    """Download or verify the Purple Book."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--url", default=SOURCE_URL)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="skip the download and record a file saved manually",
    )
    args = parser.parse_args(argv)

    downloaded = False
    if not args.verify:
        if args.path.exists():
            print(f"{args.path} already present; verifying it instead of downloading")
        else:
            downloaded = try_download(args.path, args.url)
            if not downloaded:
                print(
                    "\nSTOPPED: the Purple Book could not be downloaded.\n\n"
                    f"UNECE serves {args.url}\nbehind a Cloudflare challenge that refuses "
                    "automated clients. Open that URL in a browser,\n"
                    f"save the PDF as {args.path}, then run:\n\n"
                    "    uv run python scripts/download_purple_book.py --verify\n\n"
                    "Nothing was written.",
                    file=sys.stderr,
                )
                return 2

    if not args.path.exists():
        print(
            f"ERROR: {args.path} not found. Save the PDF there first (see --help).",
            file=sys.stderr,
        )
        return 2

    try:
        check_is_pdf(args.path)
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    report(write_manifest(args.path, url=args.url, downloaded=downloaded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
