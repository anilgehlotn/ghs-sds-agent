"""What the server holds between requests: grounding, the run gate and stored runs.

Three pieces of state, each there because a server is not the CLI. The CLI runs once in a
fresh process; a server runs for days, serves one request while another arrives, and has to
say what it is doing.
"""

import asyncio
import json
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from sds_agent.agents.grounding import Grounding, default_grounding, reload_default_grounding
from sds_agent.config import Settings
from sds_agent.llm.providers import NO_KEY_PROVIDERS
from sds_agent.render import RenderedRun, dumps, sds_markdown

RUNS_DIR = Path("out/runs")
"""Where each run's document is kept. Git-ignored, like everything else under ``out/``."""

DOCUMENT_NAME = "document.json"
SHEET_NAME = "sheet.md"
"""Fixed names rather than the mixture's, so ``GET /runs/{id}`` needs no directory listing."""

FAILURE_NAME = "failure.json"
"""What a run that produced nothing leaves behind instead of a document.

A separate file, and deliberately not a document with ``status: failed`` in it. The rule is
that no half-finished sheet is ever written: a file named ``document.json`` is a safety data
sheet and may be read as one by anything that finds it, so a failed run must not write one
even with a flag set inside saying not to trust it.
"""

GROUNDING_RETRY_SECONDS = 30.0
"""How long to wait before trying the index again after finding it absent.

Not every request: a missing *index* fails in milliseconds, but a missing *embedding model*
costs fastembed's download retries — about 36 seconds against a dead network — and paying
that on every run would be worse than running ungrounded. Long enough not to hurt, short
enough that a server notices an index built while it was up.
"""


def app_version() -> str:
    """The installed package version, or the source version when running from a checkout."""
    try:
        return version("sds-agent")
    except PackageNotFoundError:  # pragma: no cover - only outside an installed environment
        return "0.0.0+unknown"


TEMPLATE_RERUN_NOTICE = "templated — the LLM was unavailable for this run"
"""What the sheet, the manifest and the UI say about prose from the automatic re-run.

One string, used in all three, because a reader comparing them must not find three
descriptions of one event. Rendered with its own label — ``Prose: templated — the LLM was
unavailable for this run`` — so it reads the same wherever it appears.

The wording claims only what is known. "The LLM was unavailable" is true of every reason the
re-run can be reached by, and the reason itself is deliberately not here: it is an exception
type, it goes to the server log, and a visitor cannot act on it.
"""


class RunFailed(RuntimeError):
    """A run produced nothing at all: the LLM path failed and so did the templated re-run.

    Carries a run id even though there is no document, because the id is what
    ``GET /runs/{id}`` needs in order to say "that run failed, and this is why" rather than
    404 at a client that watched the run happen.
    """

    def __init__(self, run_id: str, reason: str) -> None:
        super().__init__(reason)
        self.run_id = run_id
        self.reason = reason
        """Short, and safe to show: exception *types*, never their messages."""


def template_settings(settings: Settings) -> Settings:
    """The same settings with the LLM taken out of the picture entirely.

    Used for one run and nothing else — the automatic re-run after the LLM path has failed.
    All three of the chain settings are cleared, not just the provider: a chain naming
    ``gemini`` would still be walked, and ``LLM_FALLBACK_PROVIDER`` would still be reached,
    so clearing ``LLM_PROVIDER`` alone would send the re-run back to the thing that just
    failed. With all three cleared, every agent is built with no client, the auditor runs its
    deterministic review and L5 adds no model notes — the state a keyless clone runs in, which
    is the one state known to need nothing of anybody.
    """
    return settings.model_copy(
        update={
            "LLM_PROVIDER": "template",
            "LLM_PROVIDER_CHAIN": "",
            "LLM_FALLBACK_PROVIDER": None,
        }
    )


def failure_reason(first: BaseException, second: BaseException) -> str:
    """Why a run produced nothing, in words safe to put in an API response.

    Exception *class names* and nothing else. A message may carry a prompt, a request body, a
    URL with a key in the query string or a provider's own text, and this string is served to
    whoever called the API and shown on a public page; a class name identifies the fault for
    an operator reading it beside the log, and can hold none of those things.
    """
    return (
        f"the run failed ({type(first).__name__}) and the templated re-run failed too "
        f"({type(second).__name__})"
    )


def provider_mode(settings: Settings) -> str:
    """How prose is produced, worded as the manifest words it.

    ``template`` means no model and no key: the prose is the GHS statements the rule engine
    selected. Anything else names the provider and the model, because "an LLM wrote this" is
    not a provenance — which model did is.
    """
    if settings.LLM_PROVIDER in NO_KEY_PROVIDERS:
        return settings.LLM_PROVIDER
    return f"{settings.LLM_PROVIDER}/{settings.LLM_MODEL}"


def provider_status(settings: Settings) -> list[dict[str, object]]:
    """The provider chain as names and a yes/no, safe to serve to anyone.

    Every field here is derived from the *shape* of the configuration — which provider, which
    slot, the name of the variable — and never from its contents. ``configured`` is the only
    thing said about a key, and it is a boolean, so no amount of reading this endpoint can
    recover a character of one.
    """
    from sds_agent.llm.chain import KEY_SLOTS, key_var, requested_providers
    from sds_agent.llm.providers import NO_KEY_PROVIDERS

    rows: list[dict[str, object]] = []
    for provider, _model in requested_providers(settings):
        if provider in NO_KEY_PROVIDERS:
            rows.append({"provider": provider, "slot": 0, "key_var": "", "configured": True})
            continue
        for slot in range(1, KEY_SLOTS + 1):
            name = key_var(provider, slot)
            rows.append(
                {
                    "provider": provider,
                    "slot": slot,
                    "key_var": name,
                    "configured": bool((getattr(settings, name, None) or "").strip()),
                }
            )
    rows.append({"provider": "template", "slot": 0, "key_var": "", "configured": True})
    return rows


@dataclass
class GroundingProvider:
    """The server's Purple Book grounding, reloaded while it has none.

    ``default_grounding`` caches its answer for the life of the process, including the answer
    "none". That is correct for a one-shot CLI run and wrong here: an operator who builds the
    index while the server is up should not have to restart it, and every document produced in
    the meantime would otherwise carry ``grounding: none, index not built`` untruthfully.

    A successful load is kept and never reloaded — the index does not change under a running
    server, and reopening it would churn the vector store for nothing.
    """

    retry_seconds: float = GROUNDING_RETRY_SECONDS
    loader: Any = default_grounding
    reloader: Any = reload_default_grounding
    _last_attempt: float = field(default=0.0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def get(self) -> Grounding:
        """The current grounding, retried if the last answer was "none" and enough time passed.

        The retry runs on a worker thread: loading the chunk file and the embedding model is
        seconds of blocking work, and an event loop serving a stream must not stop for it.
        """
        current: Grounding = await asyncio.to_thread(self.loader)
        if current.available:
            return current
        async with self._lock:
            # Re-read inside the lock: a concurrent request may have just reloaded it.
            current = await asyncio.to_thread(self.loader)
            if current.available:
                return current
            now = time.monotonic()
            if self._last_attempt and now - self._last_attempt < self.retry_seconds:
                return current
            self._last_attempt = now
            return await asyncio.to_thread(self.reloader)


@dataclass
class RunGate:
    """One full run at a time, where "a run" means the work and not the request.

    ``LLM_MAX_CONCURRENCY`` is enforced per ``LLMClient``, and a run builds its own clients,
    so two runs at once would permit twice the calls in flight while a provider's rate limit
    is per key. Serialising whole runs is the honest fix available here, and it costs a local
    demo server nothing: a second request waits rather than being refused, so a caller sees a
    slow response instead of an error it has to understand.

    **Why the gate is held by a task and not by the request handler.** Graph nodes are
    synchronous: LangGraph runs them on worker threads, and an agent's provider call goes
    through ``run_async`` onto a thread of its own. Cancelling the request cancels the async
    side only — a running thread cannot be interrupted — so a gate released when the handler
    was cancelled was released while the old run's threads were still calling the provider.
    Measured, before this: an SSE client disconnecting freed the gate 58 ms later, the next
    run started 22 ms after that, and its calls overlapped the abandoned run's by 0.9 s with
    four calls in flight against a limit of two. The limit was not the limit.

    So the run is started as a task that owns the gate and releases it when the *work* ends.
    A client that goes away stops being sent events; it does not stop the run and does not
    free the gate. Nothing kills threads, because nothing can.

    The classify endpoint does not take this gate. It touches no model and no index, and #15's
    what-if slider calls it on every move; making it queue behind a full run would make the
    slider unusable.
    """

    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    @property
    def busy(self) -> bool:
        """Whether a full run's work is still in progress, client or no client."""
        return self._lock.locked()

    async def start(self, work: Callable[[], Coroutine[Any, Any, Any]]) -> "asyncio.Task[Any]":
        """Wait for the gate, then run ``work`` in a task that releases it when it ends.

        The caller gets the task and may await it, shield it or abandon it; the gate's fate is
        tied to the work, not to the awaiting. There is no suspension point between the
        acquire returning and the task being created, so a cancellation cannot land in
        between and leave the gate shut with nothing running.
        """
        await self._lock.acquire()
        return asyncio.create_task(self._release_after(work()))

    async def _release_after(self, work: Coroutine[Any, Any, Any]) -> Any:
        """Run the work, then release the gate however it ended."""
        try:
            return await work
        finally:
            self._lock.release()


@dataclass
class RunStore:
    """Each run's JSON and Markdown on disk, so a client can fetch them again.

    A streamed run cannot send a whole document as its last event and also be resumable after
    a dropped connection; writing the two files means the run id in ``run_finished`` is enough
    to recover everything.
    """

    root: Path = RUNS_DIR

    def save(self, run: RenderedRun) -> dict[str, Path]:
        """Write one run's document and sheet, returning both paths."""
        directory = self.root / run.run_id
        directory.mkdir(parents=True, exist_ok=True)
        paths = {"json": directory / DOCUMENT_NAME, "markdown": directory / SHEET_NAME}
        paths["json"].write_text(dumps(run), encoding="utf-8")
        paths["markdown"].write_text(sds_markdown(run), encoding="utf-8")
        return paths

    def save_failure(self, run_id: str, reason: str) -> Path:
        """Record that one run produced nothing, and why.

        So that a client which watched a run happen can still ask about it afterwards and be
        told what became of it. No document and no sheet are written — see
        :data:`FAILURE_NAME`.
        """
        directory = self.root / run_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / FAILURE_NAME
        path.write_text(
            json.dumps({"run_id": run_id, "status": "failed", "reason": reason}, indent=2),
            encoding="utf-8",
        )
        return path

    def load(self, run_id: str) -> tuple[str, str] | None:
        """One stored run as (document JSON text, Markdown), or None when it is unknown."""
        directory = self._directory(run_id)
        if directory is None:
            return None
        document, sheet = directory / DOCUMENT_NAME, directory / SHEET_NAME
        if not (document.is_file() and sheet.is_file()):
            return None
        return document.read_text(encoding="utf-8"), sheet.read_text(encoding="utf-8")

    def load_failure(self, run_id: str) -> dict[str, Any] | None:
        """The failure record for one run, or None when there is none."""
        directory = self._directory(run_id)
        if directory is None:
            return None
        failure = directory / FAILURE_NAME
        if not failure.is_file():
            return None
        found = json.loads(failure.read_text(encoding="utf-8"))
        return dict(found) if isinstance(found, dict) else None

    def _directory(self, run_id: str) -> Path | None:
        """Where one run's files are, or None when the id is not a plain name.

        The id is used as a path segment, so anything that is not a plain name is rejected
        rather than resolved: a request for ``../../etc/passwd`` must not read a file.
        """
        if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
            return None
        return self.root / run_id
