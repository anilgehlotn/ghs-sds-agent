"""Fixtures for the render tests: real runs through the template-mode graph.

Nothing here builds a document by hand. A renderer that is only ever tested against a
hand-made sheet proves nothing about the output the system actually produces, and the one
thing these tests have to establish is that the files a reviewer opens say what the run found.
"""

from pathlib import Path

import pytest
import yaml

from sds_agent.graph import final_state
from sds_agent.models import Component, MixtureInput
from sds_agent.render import RenderedRun, from_state

MIXTURE_DIR = Path("eval/mixtures")


def mixture_files() -> list[Path]:
    """Every evaluation mixture, in a stable order."""
    return sorted(MIXTURE_DIR.glob("*.yaml"))


def load_mixture(name: str) -> MixtureInput:
    """One evaluation mixture by file stem."""
    payload = yaml.safe_load((MIXTURE_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return MixtureInput(components=[Component(**component) for component in payload["components"]])


def render_mixture(name: str) -> RenderedRun:
    """One mixture, run through the graph and packaged for the renderers."""
    return from_state(final_state(load_mixture(name)), name)


@pytest.fixture(scope="module")
def run() -> RenderedRun:
    """Sodium hypochlorite 5%: corrosive and aquatic, so Appendix A has real derivations."""
    return render_mixture("m4_sodium_hypochlorite_5")
