"""HTTP client for the data layer: cached, rate limited and retried.

Only the resolver and the build scripts use this. Nothing in the rule engine, the agents or the
tests touches the network: they read the committed snapshot instead.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_CACHE_DIR = Path("data/cache")
USER_AGENT = "ghs-sds-agent/0.1 (research prototype)"
MAX_REQUESTS_PER_SECOND = 4.0
"""PubChem asks for no more than five requests a second; stay under it."""

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_RETRIES = 3
BACKOFF_BASE_S = 1.0
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    """A request failed after every retry."""


def cache_key(url: str) -> str:
    """A stable filename for a URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]


class CachedHttpClient:
    """Fetch JSON and text with an on-disk cache, a rate limit and backoff retries."""

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        *,
        max_requests_per_second: float = MAX_REQUESTS_PER_SECOND,
        retries: int = DEFAULT_RETRIES,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        offline: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.min_interval_s = 1.0 / max_requests_per_second if max_requests_per_second else 0.0
        self.retries = retries
        self.timeout_s = timeout_s
        self.offline = offline
        self._last_request_at = 0.0
        self._client: httpx.Client | None = None

    def __enter__(self) -> "CachedHttpClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying connection pool."""
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def client(self) -> httpx.Client:
        """The lazily created httpx client."""
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.timeout_s,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
            )
        return self._client

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / f"{cache_key(url)}.json"

    def _read_cache(self, url: str) -> dict[str, Any] | None:
        path = self._cache_path(url)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_cache(self, url: str, entry: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path(url).write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last_request_at = time.monotonic()

    def get_text(self, url: str) -> tuple[str | None, int]:
        """Fetch a URL, returning its body and status. 404 gives ``(None, 404)``.

        Successful bodies and 404s are both cached, so a missing name is not re-requested.
        """
        cached = self._read_cache(url)
        if cached is not None:
            return cached.get("body"), int(cached.get("status", 0))
        if self.offline:
            raise HttpError(f"offline and not cached: {url}")

        last_error: str | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                response = self.client.get(url)
            except httpx.HTTPError as error:
                last_error = f"{type(error).__name__}: {error}"
            else:
                if response.status_code == 404:
                    self._write_cache(url, {"status": 404, "body": None})
                    return None, 404
                if response.status_code in RETRY_STATUS_CODES:
                    last_error = f"HTTP {response.status_code}"
                elif response.is_success:
                    self._write_cache(url, {"status": response.status_code, "body": response.text})
                    return response.text, response.status_code
                else:
                    raise HttpError(f"{url}: HTTP {response.status_code}")
            if attempt < self.retries:
                time.sleep(BACKOFF_BASE_S * (2**attempt))
        raise HttpError(f"{url}: giving up after {self.retries + 1} attempts ({last_error})")

    def get_json(self, url: str) -> dict[str, Any] | None:
        """Fetch a URL and parse it as JSON. A 404 gives None."""
        body, status = self.get_text(url)
        if body is None or status == 404:
            return None
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as error:
            raise HttpError(f"{url}: response was not JSON ({error})") from error
        if not isinstance(parsed, dict):
            raise HttpError(f"{url}: expected a JSON object")
        return parsed
