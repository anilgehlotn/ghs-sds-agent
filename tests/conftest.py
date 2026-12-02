"""Defaults every test runs under.

One thing is forced here: **no test uses the real Purple Book index.** A normal run now
grounds itself in the built index (#45), and the index is produced locally and git-ignored, so
a test that quietly picked it up would be testing something CI has never seen — passing here
and skipping, or failing, there. The default is replaced with grounding that has no retriever,
which is exactly the state CI runs in.

A test about grounding builds what it needs instead: a handful of fixture chunks, or a loader
that is monkeypatched to raise. The tests that genuinely want the real thing are marked
``requires_index`` and load it themselves, and they skip when it is absent.
"""

from collections.abc import Iterator
from typing import Any

import pytest

from sds_agent.agents import grounding as grounding_module

NO_GROUNDING_IN_TESTS = "the index is not used in tests"


@pytest.fixture(scope="session", autouse=True)
def no_default_grounding() -> Iterator[None]:
    """Make ``default_grounding`` return nothing, wherever it is looked up.

    Session-scoped on purpose. A module-scoped fixture that runs a mixture through the graph
    is built before any function-scoped fixture gets a chance to patch anything, so a
    function-scoped version of this would let exactly those tests pick up the real index.
    """
    patch = pytest.MonkeyPatch()
    empty = grounding_module.Grounding(retriever=None, unavailable_reason=NO_GROUNDING_IN_TESTS)

    def no_index(*_: Any, **__: Any) -> grounding_module.Grounding:
        """What a machine with no index gets."""
        return empty

    patch.setattr(grounding_module, "default_grounding", no_index)
    patch.setattr("sds_agent.graph.builder.default_grounding", no_index)
    yield
    patch.undo()
