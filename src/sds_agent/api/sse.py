"""Server-Sent Events: how a progress event becomes bytes, and how the line stays open.

SSE and not WebSockets because the traffic is one-way and the client is a browser reading
progress: ``EventSource`` reconnects by itself, needs no handshake, and survives a proxy that
would refuse an upgrade.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

KEEPALIVE_SECONDS = 10.0
"""How long the stream may be silent before a comment is sent.

The brief asks for at most 15 s; 10 leaves room for a slow node without a timeout firing.
A full run is mostly silent while three agents write their sections, and an idle connection
is what a proxy or a load balancer closes. A comment line is the protocol's own no-op: the
browser discards it and the connection stays warm.
"""

KEEPALIVE_LINE = ": keep-alive\n\n"
"""An SSE comment. Any line beginning with a colon is ignored by the client."""


def event_line(event_type: str, payload: Any) -> str:
    """One SSE message: its name, its JSON body, and the blank line that ends it.

    The name goes in ``event:`` so a browser can subscribe per type —
    ``source.addEventListener("section_ready", ...)`` — rather than parsing every message to
    find out what it is. The body is JSON on a single line, because a newline inside ``data:``
    would split one message into two.
    """
    body = json.dumps(payload, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {body}\n\n"


async def with_keepalive(
    source: AsyncIterator[Any], *, interval: float = KEEPALIVE_SECONDS
) -> AsyncIterator[Any]:
    """Yield everything ``source`` yields, and ``None`` whenever it has been quiet too long.

    ``None`` means "nothing happened, send a comment". The source is drained by a task into a
    queue rather than awaited with a timeout directly: ``asyncio.wait_for`` around ``anext``
    would cancel the generator it is waiting on, and a stream quieter than its own keep-alive
    would kill the thing it was keeping alive.

    The task is cancelled in ``finally``, which ends the *sending* when a client goes away.
    It does not end the run: the run is a task of its own, holding the run gate, and this
    reads from a queue it fills — see ``api.app._stream``. Nothing here can stop a run,
    because a graph node is on a worker thread and a thread cannot be interrupted.
    """
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def pump() -> None:
        """Move the source's items onto the queue, then say how it ended."""
        try:
            async for item in source:
                await queue.put(("item", item))
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - re-raised on the consumer's side
            await queue.put(("error", error))
        else:
            await queue.put(("done", None))

    task = asyncio.create_task(pump())
    try:
        while True:
            try:
                kind, item = await asyncio.wait_for(queue.get(), timeout=interval)
            except TimeoutError:
                yield None
                continue
            if kind == "item":
                yield item
            elif kind == "error":
                raise item
            else:
                return
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        aclose = getattr(source, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()
