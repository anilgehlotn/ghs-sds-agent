"""An on-disk cache of LLM responses, keyed by everything that could change the answer.

The key covers the provider, the model, the prompt version, the messages and the name of the
schema the answer must satisfy. Change any of those and it is a different question, so a stale
answer can never be served for a new prompt.

Three modes, because a cache is three different tools here:

* ``live`` — always call the provider, and write what comes back.
* ``cached`` — serve a hit, call on a miss. The everyday mode.
* ``replay`` — serve a hit, and **fail** on a miss. This is what makes an evaluation run
  honest: it cannot quietly reach the network and bill a different answer than the one that
  was reviewed.

Two cache directories, for two purposes. ``data/llm_cache/`` is the working cache: local,
git-ignored, rebuilt by running. ``eval/llm_cache/`` is committed, and holds the responses the
reported evaluation was scored from, so a reviewer with no API key can replay that exact run
with ``LLM_MODE=replay LLM_CACHE_DIR=eval/llm_cache``. It holds the section agents' responses
only; the baseline's recorded answers are in ``eval/reports/baseline_raw.json`` instead, which
``sds-agent baseline --from-raw`` rescores.

Because the key covers the messages, and the messages carry the passages the retriever
returned, a replay needs the same retrieval index as the recorded run. Without it the prompts
differ and every lookup misses.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

CACHE_DIR = Path("data/llm_cache")
"""Where responses live. Git-ignored: rebuilt by running."""


class ReplayMiss(RuntimeError):
    """``replay`` mode was asked for something the cache does not hold."""


def cache_key(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    messages: list[dict[str, str]],
    schema_name: str,
) -> str:
    """A stable digest of one request.

    ``sort_keys`` keeps the digest independent of dictionary ordering, so the same request
    hashes the same way across runs and Python versions.
    """
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "messages": messages,
            "schema": schema_name,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Reads and writes cached responses under one directory."""

    def __init__(self, directory: Path | str = CACHE_DIR) -> None:
        self.directory = Path(directory)

    def path_for(self, key: str) -> Path:
        """Where one key's entry is stored."""
        return self.directory / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """The cached payload, or None when there is none.

        An unreadable entry counts as a miss rather than an error: a truncated file from an
        interrupted write should not stop a run.
        """
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        payload = entry.get("response") if isinstance(entry, dict) else None
        return payload if isinstance(payload, dict) else None

    def put(self, key: str, response: dict[str, Any], **metadata: Any) -> Path:
        """Store one response, with enough metadata to tell later what it answers."""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path_for(key)
        path.write_text(
            json.dumps(
                {"key": key, "metadata": metadata, "response": response},
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return path
