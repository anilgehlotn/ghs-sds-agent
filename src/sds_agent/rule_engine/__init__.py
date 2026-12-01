"""Deterministic GHS mixture classification. No LLM, no network."""

from sds_agent.rule_engine.engine import (
    ClassificationResult,
    classify_hazards,
    hazards_by_class,
)
from sds_agent.rule_engine.inputs import MixtureTestData
from sds_agent.rule_engine.rules import RULE_PACK, Rule

__all__ = [
    "RULE_PACK",
    "ClassificationResult",
    "MixtureTestData",
    "Rule",
    "classify_hazards",
    "hazards_by_class",
]
