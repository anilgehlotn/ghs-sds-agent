"""Progress events a run emits, and the helper nodes use to emit them.

The event types are the public contract: #14 exposes them over SSE, so a name here is a name a
browser will see. Add types rather than renaming them.

Nodes emit ``node_started``, ``retry`` and ``validation_failed`` themselves through LangGraph's
custom-stream writer, because only the node knows it has begun. ``node_finished`` and
``section_ready`` are derived from the state updates LangGraph already streams, so a node does
not have to remember to announce what it wrote.
"""

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EventType = Literal[
    "run_started",
    "node_started",
    "node_finished",
    "validation_failed",
    "retry",
    "section_ready",
    "run_finished",
    "error",
]
"""The events a run can emit. Stable: these cross the SSE boundary in #14."""


class StreamEvent(BaseModel):
    """One thing that happened during a run."""

    model_config = ConfigDict(extra="forbid")

    type: EventType
    node: str | None = None
    section: int | None = None
    message: str = ""
    timestamp: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.UTC))
    data: dict[str, Any] = Field(default_factory=dict)


def emit(event: StreamEvent) -> None:
    """Send an event to the custom stream, if the run is being streamed.

    A run started with ``invoke`` has no stream attached, and a node must not care which it is
    in, so this is a no-op outside a streaming context rather than an error.
    """
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except (ImportError, RuntimeError):
        return
    if writer is None:
        return
    writer(event.model_dump(mode="json"))


def node_started(node: str, message: str = "", **data: Any) -> None:
    """Announce that a node has begun."""
    emit(StreamEvent(type="node_started", node=node, message=message or node, data=data))


def validation_failed(node: str, message: str, **data: Any) -> None:
    """Announce that the input did not pass validation."""
    emit(StreamEvent(type="validation_failed", node=node, message=message, data=data))


def retrying(node: str, attempt: int, message: str, **data: Any) -> None:
    """Announce that an agent is being sent back to try again."""
    emit(
        StreamEvent(
            type="retry",
            node=node,
            message=message,
            data={"attempt": attempt, **data},
        )
    )
