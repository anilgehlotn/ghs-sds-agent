"""The HTTP surface: health, the evaluation mixtures, classify, a full run, and the stream.

Local and unauthenticated, which is the deliverable: one process, one operator, a Streamlit UI
on the same machine. That decision is visible in two places — there is no auth, and whole runs
are serialised behind one gate — and neither would survive being put on a network.

The endpoints divide by cost, not by subject. ``/classify`` is the rule engine alone and
answers in milliseconds, so a slider can call it on every move. ``/sds`` and ``/sds/stream``
are the full graph: agents, verification, the auditor and L5, one at a time.
"""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from sds_agent.api.classify import classify_mixture
from sds_agent.api.models import (
    ClassifyResponse,
    HealthResponse,
    MixtureSummary,
    ProviderStatus,
    SdsResponse,
    StoredRun,
)
from sds_agent.api.service import (
    TEMPLATE_RERUN_NOTICE,
    GroundingProvider,
    RunFailed,
    RunGate,
    RunStore,
    app_version,
    failure_reason,
    provider_mode,
    provider_status,
    template_settings,
)
from sds_agent.api.sse import KEEPALIVE_LINE, event_line, with_keepalive
from sds_agent.config import Settings
from sds_agent.graph import RunCapture, StreamEvent, final_state, finish_data, stream_sds
from sds_agent.models import Component, MixtureInput
from sds_agent.render import RenderedRun, from_state, git_commit, git_dirty, sds_markdown
from sds_agent.render.json_output import sds_json

MIXTURE_DIR = Path("eval/mixtures")
"""Where the evaluation mixtures live. Read-only here; #14 owns no data."""

DEFAULT_RUN_NAME = "mixture"
"""What a run is called when the caller does not name it."""

LOGGER = logging.getLogger(__name__)

DOCUMENT_EVENT = "run_document"
"""The SSE event carrying the finished document, sent after ``run_finished``.

Not a ``StreamEvent`` type: the graph's event contract describes what happened during a run,
and this is the API handing over the result. Adding it to ``EventType`` would oblige every
future consumer of the graph stream to know about a document the graph never emits.
"""


def create_app(
    *,
    settings: Settings | None = None,
    runs_dir: Path | str | None = None,
    mixture_dir: Path | str | None = None,
    grounding: GroundingProvider | None = None,
) -> FastAPI:
    """Build the application.

    Every collaborator is injectable so the tests can drive the whole surface with a temporary
    run directory and a stand-in grounding provider, and with no network anywhere. The
    provider configuration is checked once, here, so a server with a bad key fails at start-up
    rather than on the first run.
    """
    from sds_agent.llm.providers import check_configuration

    active = settings or Settings()
    check_configuration(active)

    app = FastAPI(
        title="sds-agent",
        version=app_version(),
        summary="GHS-compliant safety data sheets for chemical mixtures.",
    )
    app.state.settings = active
    # How ``/health`` finds the settings to report: per request, not captured here. A run
    # builds its own ``Settings()`` when it starts, so a key added while the server is up
    # changes what the next run does — and a ``/health`` answering from a start-up snapshot
    # would say ``template`` beside a sheet whose manifest named a model. That happened. Hence
    # a callable: the default re-reads the environment, and a caller that injected settings
    # keeps the ones it injected, which is what lets the tests pin an app to template mode.
    app.state.current_settings = (lambda: active) if settings is not None else Settings
    app.state.gate = RunGate()
    app.state.grounding = grounding or GroundingProvider()
    app.state.store = RunStore(root=Path(runs_dir)) if runs_dir else RunStore()
    app.state.mixture_dir = Path(mixture_dir) if mixture_dir else MIXTURE_DIR

    _register(app)
    return app


def _register(app: FastAPI) -> None:
    """Attach the routes to one application instance."""

    @app.get("/health", response_model=HealthResponse, tags=["status"])
    async def health() -> HealthResponse:
        """What this server is and whether it is free.

        ``grounding`` is the same sentence the run manifest and the Markdown header carry, so
        an operator can tell from one request whether sheets produced now will say the Purple
        Book was open. Asking also retries a failed load, which is what lets a server notice
        an index built while it was up.

        ``mode`` is read from the settings **at this request**, for the same reason: a run
        re-reads them too, so a snapshot taken at start-up could report ``template`` for runs
        that are calling a provider.
        """
        current = await app.state.grounding.get()
        return HealthResponse(
            version=app_version(),
            git_commit=git_commit(),
            git_dirty=git_dirty(),
            mode=provider_mode(app.state.current_settings()),
            grounding=current.describe(),
            busy=app.state.gate.busy,
            providers=[
                ProviderStatus(**row) for row in provider_status(app.state.current_settings())
            ],
            public_demo=app.state.current_settings().SDS_PUBLIC_DEMO,
        )

    @app.get("/mixtures", response_model=list[MixtureSummary], tags=["status"])
    async def mixtures() -> list[MixtureSummary]:
        """The evaluation mixtures, so a UI can offer them without knowing the filenames."""
        return _load_mixtures(app.state.mixture_dir)

    @app.post("/classify", response_model=ClassifyResponse, tags=["classify"])
    async def classify(mixture: MixtureInput) -> ClassifyResponse:
        """Classify a mixture with the rule engine alone.

        Takes no run gate: it holds no model client and opens no index, so it cannot exceed a
        provider's rate limit, and a slider that queued behind a two-minute run would be
        unusable. Runs on a worker thread because the engine is synchronous — milliseconds,
        but an event loop serving a stream should not stop even for those.
        """
        return await asyncio.to_thread(classify_mixture, mixture)

    @app.post("/sds", response_model=SdsResponse, tags=["sds"])
    async def sds(
        mixture: MixtureInput,
        name: str = Query(DEFAULT_RUN_NAME, description="what to call the run's output"),
    ) -> SdsResponse:
        """Run the whole graph and return the finished document.

        200 whatever the verdict. ``needs_review`` is a result, not a failure: the document
        exists, it says why it needs a human, and a client that treated it as an error would
        throw away the one sheet that most needs reading.

        The run is shielded: a caller that hangs up does not stop the graph, because nothing
        can stop the worker threads it is running on, and pretending otherwise would free the
        gate while the old run was still calling the provider.
        """
        task = await app.state.gate.start(lambda: _run(app, mixture, name))
        try:
            return _response(await asyncio.shield(task))
        except RunFailed as failed:
            # 503, not 500: nothing here is wrong with the request, and a caller may
            # reasonably try the same one again. The run id is given because the failure is
            # recorded under it and ``GET /runs/{id}`` will say the same thing.
            raise HTTPException(
                status_code=503,
                detail={"run_id": failed.run_id, "status": "failed", "reason": failed.reason},
            ) from None

    @app.post("/sds/stream", tags=["sds"])
    async def sds_stream(
        mixture: MixtureInput,
        name: str = Query(DEFAULT_RUN_NAME, description="what to call the run's output"),
    ) -> StreamingResponse:
        """The same run as Server-Sent Events, then the document.

        One SSE message per progress event, named by its type, ending with ``run_finished``
        and then a ``run_document`` message carrying the JSON document, the Markdown and the
        run id. A client that only wants progress can stop at ``run_finished`` and fetch the
        document later from ``/runs/{run_id}``.
        """
        return StreamingResponse(
            _stream(app, mixture, name),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/runs/{run_id}", response_model=StoredRun, tags=["sds"])
    async def stored_run(run_id: str) -> StoredRun:
        """One finished run, read back from disk — or the record of one that failed.

        A run that produced nothing is still a run that happened, and a client that watched
        it happen must get an answer rather than a 404 that reads as "no such run".
        """
        found = app.state.store.load(run_id)
        if found is not None:
            document, markdown = found
            return StoredRun(run_id=run_id, document=json.loads(document), markdown=markdown)
        failure = app.state.store.load_failure(run_id)
        if failure is not None:
            return StoredRun(
                run_id=run_id,
                document={},
                markdown="",
                status="failed",
                reason=str(failure.get("reason", "")),
            )
        raise HTTPException(status_code=404, detail=f"no stored run with id {run_id!r}")


async def _run(app: FastAPI, mixture: MixtureInput, name: str) -> RenderedRun:
    """One full run, start to stored document. Holds no gate of its own; the task does.

    A failure in the LLM path is answered with one re-run of the same mixture in template
    mode, which needs no credential and makes no call. See :func:`_templated_rerun`.
    """
    current = await app.state.grounding.get()
    try:
        state = await asyncio.to_thread(final_state, mixture, grounding=current)
    except Exception as first:  # noqa: BLE001 - every failure gets the same second chance
        return await _templated_rerun(app, mixture, name, first)
    run = from_state(state, name)
    app.state.store.save(run)
    return run


async def _templated_rerun(
    app: FastAPI, mixture: MixtureInput, name: str, first: BaseException
) -> RenderedRun:
    """Run the same mixture again with no LLM, and label what comes back.

    **Why a whole second run rather than a repaired first one.** The failure can land
    anywhere in the LLM path — a section agent, the auditor, L5's optional notes — and the
    graph's state at that point is partial in a way that depends on where. Starting again
    from the mixture is the only version of this with one outcome: the classification is
    deterministic, so the hazards, the label and every number are identical, and what differs
    is only who wrote the prose. That is a difference the sheet can state, and it does.

    The original failure goes to the server log in full, with its traceback, and reaches the
    response only as an exception class name through :func:`failure_reason`. A visitor cannot
    act on a traceback and may not safely be shown one.
    """
    LOGGER.exception(
        "run %r: the LLM path failed; re-running the same mixture in template mode",
        name,
        exc_info=first,
    )
    current = await app.state.grounding.get()
    try:
        state = await asyncio.to_thread(
            final_state,
            mixture,
            grounding=current,
            settings=template_settings(app.state.current_settings()),
        )
    except Exception as second:  # noqa: BLE001 - reported as a clean failure, not a trace
        raise _failed(app, first, second) from second
    run = from_state(state, name, prose_fallback=TEMPLATE_RERUN_NOTICE)
    app.state.store.save(run)
    return run


def _failed(app: FastAPI, first: BaseException, second: BaseException) -> RunFailed:
    """Give up on one run, cleanly: record it, log both failures, name the reason.

    "Cleanly" is the whole of this function. The gate is released by the task that owns it
    whichever way this ends, nothing that looks like a finished sheet is written, the run
    keeps an id so it can still be asked about, and the caller is given a sentence built from
    exception class names — which cannot contain a key, a prompt or a provider's own text.
    """
    reason = failure_reason(first, second)
    run_id = str(uuid.uuid4())
    LOGGER.error("run %s produced nothing: %s", run_id, reason, exc_info=second)
    app.state.store.save_failure(run_id, reason)
    return RunFailed(run_id, reason)


async def _run_streamed(
    app: FastAPI, mixture: MixtureInput, name: str, queue: "asyncio.Queue[Any]"
) -> None:
    """One full run, putting each SSE message on a queue for whoever is still listening.

    Deliberately decoupled from the client. The run is on this side of the queue and the
    response is on the other, so a reader that goes away stops reading and nothing else
    changes: the run finishes, the document is stored, and ``/runs/{run_id}`` can still serve
    it. That is what keeps the run gate honest — it is released when this returns, by which
    time the graph's worker threads really have stopped.

    Every path out of here ends with a ``run_finished`` already on the queue — the graph's own
    when a run finished, or one carrying ``status: failed`` and a reason when nothing could
    be produced. A listener therefore never has to decide what silence meant, which is what
    left the UI showing "Run finished — unknown" over rows stuck on "running".
    """
    try:
        try:
            await _stream_attempt(app, mixture, name, queue)
            return
        except Exception as first:  # noqa: BLE001 - every failure gets the same second chance
            LOGGER.exception(
                "run %r: the LLM path failed; re-running the same mixture in template mode",
                name,
                exc_info=first,
            )
            try:
                await _stream_attempt(app, mixture, name, queue, templated=True)
                return
            except Exception as second:  # noqa: BLE001 - reported as a clean failure
                failed = _failed(app, first, second)
                await queue.put(
                    (
                        "run_finished",
                        StreamEvent(
                            type="run_finished",
                            message="run failed",
                            data={
                                **finish_data(None, reason=failed.reason),
                                "run_id": failed.run_id,
                            },
                        ).model_dump(mode="json"),
                    )
                )
    finally:
        await queue.put(None)


async def _stream_attempt(
    app: FastAPI,
    mixture: MixtureInput,
    name: str,
    queue: "asyncio.Queue[Any]",
    *,
    templated: bool = False,
) -> None:
    """One attempt at the run, forwarding its events, ending with the document.

    Raises if the attempt produced no finished state, so that "the stream stopped early" and
    "the graph raised" are the same thing to the caller: both mean there is no document, and
    both are answered the same way.
    """
    current = await app.state.grounding.get()
    capture = RunCapture()
    settings = template_settings(app.state.current_settings()) if templated else None
    async for event in stream_sds(mixture, grounding=current, capture=capture, settings=settings):
        await queue.put((event.type, event.model_dump(mode="json")))
    if capture.state is None:  # pragma: no cover - the stream ended without a state
        raise RuntimeError("the run stream ended without a finished state")
    run = from_state(
        capture.state, name, **({"prose_fallback": TEMPLATE_RERUN_NOTICE} if templated else {})
    )
    app.state.store.save(run)
    await queue.put(
        (
            DOCUMENT_EVENT,
            {
                "run_id": run.run_id,
                "name": run.name,
                "status": run.status,
                "document": sds_json(run),
                "markdown": sds_markdown(run),
            },
        )
    )


async def _drain(queue: "asyncio.Queue[Any]") -> AsyncIterator[Any]:
    """The queued messages, until the run says it has finished."""
    while True:
        item = await queue.get()
        if item is None:
            return
        yield item


async def _stream(app: FastAPI, mixture: MixtureInput, name: str) -> AsyncIterator[str]:
    """The SSE body of one streamed run.

    The run is a task that owns the gate; this generator only turns its messages into bytes.
    A client that disconnects closes this generator, which stops the sending and nothing
    else: the run carries on to the end, because its worker threads cannot be interrupted and
    freeing the gate while they were still calling the provider let the next run double the
    concurrency limit. ``/health`` stays ``busy`` until the work is really over.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()
    await app.state.gate.start(lambda: _run_streamed(app, mixture, name, queue))
    async for item in with_keepalive(_drain(queue)):
        if item is None:
            yield KEEPALIVE_LINE
            continue
        event_type, payload = item
        yield event_line(event_type, payload)


def _response(run: RenderedRun) -> SdsResponse:
    """One finished run as the ``/sds`` body.

    The L5 report and the manifest are taken out of the document rather than rebuilt, so the
    three cannot disagree about one run.
    """
    document = sds_json(run)
    return SdsResponse(
        run_id=run.run_id,
        name=run.name,
        status=run.status,
        document=document,
        markdown=sds_markdown(run),
        compliance=document["verification"],
        manifest=document["manifest"],
    )


def _load_mixtures(directory: Path) -> list[MixtureSummary]:
    """Every mixture file in one directory, in a stable order.

    A file that does not parse is skipped rather than failing the request: the endpoint exists
    so a UI can offer what is there, and one malformed file should not make the list
    unavailable. The rest of the system reads these files through
    ``sds_agent.evaluation.load_mixture``, which validates them properly.
    """
    summaries: list[MixtureSummary] = []
    for path in sorted(Path(directory).glob("*.yaml")):
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            components = [Component(**component) for component in payload.get("components") or []]
        except (OSError, yaml.YAMLError, ValidationError, TypeError):
            continue
        if not components:
            continue
        summaries.append(
            MixtureSummary(
                id=str(payload.get("id") or path.stem),
                name=str(payload.get("name") or path.stem),
                description=payload.get("description"),
                components=components,
            )
        )
    return summaries
