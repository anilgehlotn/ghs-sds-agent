"""The section agents. Deterministic stubs until #11 replaces them with LLM agents."""

from sds_agent.agents.base import (
    DEFAULT_AGENTS,
    FANOUT_AGENT_NAMES,
    SECTION_9_PROPERTIES,
    TRANSPORT_NOT_CLASSIFIED,
    EmergencyResponseAgent,
    HandlingExposureAgent,
    IdentificationHazardsAgent,
    SectionAgent,
    ToxEcoRegAgent,
)

__all__ = [
    "DEFAULT_AGENTS",
    "FANOUT_AGENT_NAMES",
    "SECTION_9_PROPERTIES",
    "TRANSPORT_NOT_CLASSIFIED",
    "EmergencyResponseAgent",
    "HandlingExposureAgent",
    "IdentificationHazardsAgent",
    "SectionAgent",
    "ToxEcoRegAgent",
]
