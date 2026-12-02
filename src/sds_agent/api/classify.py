"""The rule engine on its own: classification without agents, retrieval or a model.

This is the fast path. #15's concentration slider calls it on every move, so it must cost a
rule evaluation and nothing else — no index to open, no prompt to build, no provider to wait
for. It is also the honest path for a caller that wants the classification rather than a
safety data sheet: the hazards here are the same hazards the full run puts in Section 2,
because the same engine produced them.
"""

import time
from pathlib import Path
from typing import Any

from sds_agent.agents.base import IdentificationHazardsAgent
from sds_agent.api.models import ClassifyResponse
from sds_agent.data.snapshot import SNAPSHOT_PATH
from sds_agent.graph.nodes import resolver_gaps, snapshot_provider
from sds_agent.graph.state import SDSState
from sds_agent.models import MixtureClassification, MixtureInput, SubstanceRecord
from sds_agent.render import derivation_rows
from sds_agent.rule_engine import build_mixture_classification, classify_hazards
from sds_agent.verification import (
    components_without_concentration,
    components_without_hazard_data,
    unidentified_components,
)


def classify_mixture(
    mixture: MixtureInput, *, snapshot_path: Path | str = SNAPSHOT_PATH
) -> ClassifyResponse:
    """Classify one mixture and report everything the engine knows about the result."""
    started = time.perf_counter()
    substances = snapshot_provider(snapshot_path)(mixture)
    classification, _notes = build_mixture_classification(
        classify_hazards(mixture.components, substances)
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    sections = _sections_1_to_3(mixture, substances, classification)
    return ClassifyResponse(
        classification=classification,
        derivations=derivation_rows(classification),
        data_gaps=_data_gap_rows(classification, substances),
        unidentified_components=unidentified_components(sections, substances),
        components_without_concentration=components_without_concentration(sections),
        components_without_hazard_data=components_without_hazard_data(sections, substances),
        elapsed_ms=round(elapsed_ms, 3),
    )


def _sections_1_to_3(
    mixture: MixtureInput,
    substances: dict[str, SubstanceRecord],
    classification: MixtureClassification,
) -> dict[int, Any]:
    """Sections 1 to 3, built by the agent that owns them.

    The three component checks read Section 3 rather than the input, so that they also work on
    a finished document no run is attached to. Rather than reimplement them against the input
    here — and risk this endpoint disagreeing with the document about which components counted
    for nothing — the agent that writes Section 3 writes it. It is deterministic, needs no
    model and no grounding, and costs a dictionary walk.
    """
    state = SDSState(
        input=mixture, substances=substances, classification=classification, label_notes=[]
    )
    return dict(IdentificationHazardsAgent().run(state))


def _data_gap_rows(
    classification: MixtureClassification, substances: dict[str, SubstanceRecord]
) -> list[dict[str, Any]]:
    """Every data gap, the engine's and the resolver's, each naming which raised it.

    The same two sources and the same ``raised_by`` wording the JSON document uses, because a
    reader comparing a slider's answer with a sheet must not have to translate.
    """
    engine = {(gap.field, gap.component, gap.impact) for gap in classification.data_gaps}
    rows = []
    for gap in [*classification.data_gaps, *resolver_gaps(substances)]:
        key = (gap.field, gap.component, gap.impact)
        rows.append(
            {
                **gap.model_dump(mode="json"),
                "raised_by": "rule_engine" if key in engine else "resolver",
            }
        )
    return rows
