"""The LLM-only baseline: the same model, the same inputs, no rule engine.

The question this answers is the one the whole project rests on. If a model given the
components, their harmonised substance data and the relevant Purple Book passages classifies a
mixture as well as the deterministic engine does, then the engine is ceremony. So the baseline
is made as strong as it can honestly be made:

* **the same model** the full system uses, from the same configuration;
* **the same substance records** — Annex VI classifications with categories and H-codes, the
  specific concentration limits, M-factors, acute toxicity estimates and the data gaps the
  resolver recorded;
* **the same Purple Book passages** the system retrieves, which means the passages are chosen
  by chapter from the *engine's own* classification. That is a real advantage handed to the
  baseline — it is told which chapters matter — and it is left in place deliberately. A
  baseline that is quietly handicapped proves nothing.

What it is not given: the rule engine's output, and the ground truth. It is scored by #16's
comparison code against the same frozen ground truth, so the two numbers sit beside each other
without being produced differently.
"""

import datetime as dt
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.evaluation.ground_truth import GroundTruth, load_ground_truth, load_mixture
from sds_agent.evaluation.runner import (
    GROUND_TRUTH_DIR,
    MIXTURE_DIR,
    CodeComparison,
    Totals,
    compare_h_codes,
    mixture_files,
    totals_of,
)
from sds_agent.models import MixtureInput, SubstanceRecord

RESULTS_JSON = "baseline.json"
RESULTS_MD = "baseline.md"
RAW_JSON = "baseline_raw.json"

PROMPT_VERSION = "baseline-v1"
"""Part of the cache key, so the baseline's answers never collide with an agent's."""

DEFAULT_RUNS = 3
"""How many times each mixture is classified, to see whether the answer holds still."""

SYSTEM_PROMPT = """You are a chemical safety specialist classifying a mixture under the UN \
Globally Harmonized System of Classification and Labelling of Chemicals, Revision 11 (2025).

You are given the mixture's components with their concentrations, the harmonised classification \
data for each component, and extracts from the GHS text. Using only that, give the \
classification of the mixture as a whole: every hazard class and category it meets, the hazard \
statement code for each, and the label's signal word and pictograms.

Classify the mixture, not the components: a component's own classification applies to the pure \
substance, and what the mixture is classified for depends on the concentrations and the GHS \
mixture rules. Report only what the data supports. If the data does not support a hazard, leave \
it out."""

USER_TEMPLATE = """## MIXTURE
{components}

## COMPONENT DATA (harmonised, from EU CLP Annex VI; the same data the system uses)
{substances}

## GHS TEXT
{passages}

## WHAT TO RETURN
Every hazard class the mixture meets, with its category and hazard statement code, one line of \
reasoning each; then the signal word and the pictograms for the label."""


class BaselineHazard(BaseModel):
    """One hazard the model says the mixture meets.

    Free text rather than this project's enums: constraining the answer to the engine's own
    vocabulary would hide a malformed or invented code, and those are among the things worth
    measuring.
    """

    model_config = ConfigDict(extra="forbid")

    hazard_class: str
    category: str
    h_code: str
    reasoning: str


class BaselineAnswer(BaseModel):
    """One classification from the model."""

    model_config = ConfigDict(extra="forbid")

    hazards: list[BaselineHazard] = Field(default_factory=list)
    signal_word: str | None = None
    pictograms: list[str] = Field(default_factory=list)

    @property
    def h_codes(self) -> list[str]:
        """The H-codes it gave, deduplicated and in a stable order.

        Upper-cased, which is how the comparison with ground truth has to see them; the
        malformed ones are kept visible in the per-mixture detail and in the raw answers.
        """
        return sorted({hazard.h_code.strip().upper() for hazard in self.hazards if hazard.h_code})


# ------------------------------------------------------------------------------------------
# The briefing
# ------------------------------------------------------------------------------------------


def render_components(mixture: MixtureInput) -> str:
    """The components and concentrations, as the system's own briefing renders them."""
    lines = []
    for component in mixture.components:
        concentration = (
            f"{component.concentration_pct:g} % w/w"
            if component.concentration_pct is not None
            else "concentration not given"
        )
        name = component.display_name or component.iupac_name
        lines.append(f"- {name} ({component.iupac_name}): {concentration}")
    return "\n".join(lines)


def render_substance(name: str, record: SubstanceRecord) -> str:
    """One component's record: everything the engine has about it.

    Deliberately everything — classifications, the SCL bands, M-factors, acute toxicity
    estimates and the gaps the resolver recorded. The engine reads no more than this.
    """
    lines = [f"### {name}" + (f" (CAS {record.cas})" if record.cas else "")]
    if not record.resolved:
        lines.append("- the resolver could not identify this component; no data")
        return "\n".join(lines)
    for item in record.classifications:
        lines.append(
            f"- classified: {item.hazard_class.value} Category {item.category}, {item.h_code}"
        )
    for limit in record.specific_concentration_limits:
        upper = f" to < {limit.upper_pct:g} %" if limit.upper_pct is not None else ""
        lines.append(
            f"- specific concentration limit: {limit.hazard_class.value} Category "
            f"{limit.category} applies from {limit.lower_pct:g} %{upper}"
        )
    for factor in record.m_factors:
        lines.append(f"- M-factor for {factor.hazard_class.value}: M = {factor.value:g}")
    for estimate in record.acute_toxicity_estimates:
        lines.append(
            f"- acute toxicity estimate, {estimate.route}: {estimate.value:g} {estimate.unit}"
        )
    for gap in record.data_gaps:
        lines.append(f"- data gap: {gap.field} — {gap.impact}")
    if len(lines) == 1:
        lines.append("- no classification from any source")
    return "\n".join(lines)


def render_passages(passages: Sequence[Any]) -> str:
    """The retrieved passages, in the same block form the agents are given them in."""
    if not passages:
        return "No passages were retrieved."
    return "\n\n".join(chunk.as_prompt_block() for chunk in passages)


def build_messages(
    mixture: MixtureInput,
    substances: dict[str, SubstanceRecord],
    passages: Sequence[Any],
) -> list[dict[str, str]]:
    """The whole prompt: the rules, the mixture, the component data, the GHS text."""
    records = []
    for component in mixture.components:
        key = component.iupac_name.strip().casefold()
        record = substances.get(key)
        name = component.display_name or component.iupac_name
        if record is None:
            records.append(f"### {name}\n- no substance record was resolved; no data")
            continue
        records.append(render_substance(name, record))
    user = USER_TEMPLATE.format(
        components=render_components(mixture),
        substances="\n".join(records),
        passages=render_passages(passages),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ------------------------------------------------------------------------------------------
# What a baseline run produces
# ------------------------------------------------------------------------------------------


class RunRecord(BaseModel):
    """One call: what the model said, and what it cost."""

    model_config = ConfigDict(extra="forbid")

    run: int
    h_codes: list[str] = Field(default_factory=list)
    signal_word: str | None = None
    pictograms: list[str] = Field(default_factory=list)
    hazards: list[BaselineHazard] = Field(default_factory=list)
    cache_hit: bool = False
    error: str = ""


class BaselineResult(BaseModel):
    """One mixture: the baseline's answers, and how they score."""

    model_config = ConfigDict(extra="forbid")

    id: str
    product_name: str = ""
    expected: list[str] = Field(default_factory=list)
    system: list[str] = Field(default_factory=list)
    """The full system's H-codes, for the comparison to sit beside."""

    runs: list[RunRecord] = Field(default_factory=list)
    comparison: CodeComparison
    """The first run against ground truth, scored by #16's own comparison."""

    consistent: bool = True
    """Whether every run gave the same H-code set."""

    distinct_answers: int = 1
    invented: list[str] = Field(default_factory=list)
    """Codes no component carries and the engine did not produce."""

    numeric_claims: list[dict[str, str]] = Field(default_factory=list)
    """Numbers the model stated, beside the engine's own computation for that class."""


class BaselineReport(BaseModel):
    """One whole baseline evaluation."""

    model_config = ConfigDict(extra="forbid")

    created_at: dt.datetime
    manifest: dict[str, Any]
    results: list[BaselineResult] = Field(default_factory=list)
    baseline_totals: Totals = Field(default_factory=Totals)
    system_totals: Totals = Field(default_factory=Totals)
    calls: int = 0
    cache_hits: int = 0
    elapsed_seconds: float = 0.0

    @property
    def consistency(self) -> tuple[int, int]:
        """How many mixtures gave one answer across every run, out of how many."""
        return sum(1 for result in self.results if result.consistent), len(self.results)

    @property
    def invented_total(self) -> int:
        """Codes with no basis in the data, across every mixture."""
        return sum(len(result.invented) for result in self.results)


# ------------------------------------------------------------------------------------------
# Running it
# ------------------------------------------------------------------------------------------

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
"""A percentage stated in the model's reasoning, which is a claim that can be checked."""


def component_h_codes(substances: dict[str, SubstanceRecord]) -> set[str]:
    """Every H-code any component carries. The data the baseline was given."""
    return {
        item.h_code
        for record in substances.values()
        for item in record.classifications
        if item.h_code
    }


def base_code(h_code: str) -> str:
    """One H-code reduced to what it identifies, for comparing like with like.

    Upper-cased because a model writes ``H361D`` where Annex VI writes ``H361d``: the suffix
    letters are part of the statement, and the case is not. Counting that as a code with no
    basis in the data would overstate the invented ones — the model had toluene's H361d in
    front of it, and mangled the case rather than making the hazard up.
    """
    return h_code.strip().upper()


def invented_codes(
    answer: BaselineAnswer, substances: dict[str, SubstanceRecord], system: Sequence[str]
) -> list[str]:
    """H-codes with no basis in what the baseline was shown.

    Neither carried by a component nor produced by the engine from those components. A code
    like that was not derived from the data; it came from the model's memory of what a sheet
    for this kind of product usually says.

    Compared on :func:`base_code`, so a case-mangled form of a real code is not counted as a
    fabrication. It is still wrong — ``H361D`` is not a GHS statement code — but it is a
    different kind of wrong, and the report should not conflate them.
    """
    grounded = {base_code(code) for code in component_h_codes(substances) | set(system)}
    return sorted(code for code in answer.h_codes if base_code(code) not in grounded)


def numeric_claims(answer: BaselineAnswer, derivations: dict[str, str]) -> list[dict[str, str]]:
    """Every percentage the model stated, beside the engine's computation for that hazard.

    Reported rather than judged: the engine's computation is printed next to the claim so a
    reader can see whether the number is the same one. A rule that tried to decide
    automatically would be guessing at what the sentence meant.
    """
    claims = []
    for hazard in answer.hazards:
        numbers = NUMBER_RE.findall(hazard.reasoning)
        if not numbers:
            continue
        claims.append(
            {
                "h_code": hazard.h_code,
                "claim": hazard.reasoning.strip(),
                "numbers": ", ".join(numbers),
                "engine_computation": derivations.get(hazard.h_code.strip().upper(), "—"),
            }
        )
    return claims


def classify_once(client: Any, messages: list[dict[str, str]]) -> tuple[BaselineAnswer, bool]:
    """One call to the model, and whether the cache answered it."""
    from sds_agent.agents.sections import run_async

    before = len(client.records)
    answer = run_async(client.structured(messages, BaselineAnswer, prompt_version=PROMPT_VERSION))
    record = client.records[-1] if len(client.records) > before else None
    return answer, bool(record and record.cache_hit)


def evaluate_baseline(
    *,
    mixture_dir: Path | str = MIXTURE_DIR,
    ground_truth_dir: Path | str = GROUND_TRUTH_DIR,
    runs: int = DEFAULT_RUNS,
    client: Any = None,
    grounding: Any = None,
    settings: Any = None,
) -> tuple[BaselineReport, list[dict[str, Any]]]:
    """Run the baseline over every mixture and score it against the ground truth.

    Returns the report and the raw model answers, which are written beside it so the numbers
    can be checked without a key — a reviewer can read what the model actually said.

    The full system's classification is produced too, from the rule engine, for the comparison
    to sit beside. It is **not** shown to the model; it is used after the fact, to score and to
    tell an invented code from a derived one.
    """
    import time

    from sds_agent.agents.grounding import default_grounding
    from sds_agent.config import Settings
    from sds_agent.data.snapshot import load_snapshot
    from sds_agent.graph.nodes import snapshot_provider
    from sds_agent.llm.client import LLMClient
    from sds_agent.rule_engine import build_mixture_classification, classify_hazards

    active_settings = settings or Settings()
    active_client = client or LLMClient(settings=active_settings)
    active_grounding = grounding if grounding is not None else default_grounding()
    load_snapshot()  # fail here rather than per mixture if the snapshot is missing
    started = time.monotonic()

    results: list[BaselineResult] = []
    raw: list[dict[str, Any]] = []
    system_results = []

    for path in mixture_files(mixture_dir):
        mixture = load_mixture(path)
        truth: GroundTruth = load_ground_truth(Path(ground_truth_dir) / path.name)
        substances = snapshot_provider()(mixture)
        classification, _notes = build_mixture_classification(
            classify_hazards(mixture.components, substances)
        )
        system_codes = sorted({hazard.h_code for hazard in classification.hazards})
        derivations = {
            hazard.h_code: hazard.derivation.computation for hazard in classification.hazards
        }
        passages = active_grounding.for_sections(classification, tuple(range(4, 17)))
        messages = build_messages(mixture, substances, passages)

        records: list[RunRecord] = []
        answers: list[BaselineAnswer] = []
        for index in range(1, runs + 1):
            try:
                answer, hit = classify_once(active_client, messages)
            except Exception as error:  # noqa: BLE001 - a failed call is a result, not a stop
                records.append(RunRecord(run=index, error=f"{type(error).__name__}: {error}"))
                continue
            answers.append(answer)
            records.append(
                RunRecord(
                    run=index,
                    h_codes=answer.h_codes,
                    signal_word=answer.signal_word,
                    pictograms=sorted(answer.pictograms),
                    hazards=list(answer.hazards),
                    cache_hit=hit,
                )
            )
            raw.append(
                {
                    "mixture": path.stem,
                    "run": index,
                    "cache_hit": hit,
                    "answer": answer.model_dump(mode="json"),
                }
            )

        first = answers[0] if answers else BaselineAnswer()
        sets = [tuple(record.h_codes) for record in records if not record.error]
        expected = [hazard.h_code for hazard in truth.expected.hazards]
        comparison = compare_h_codes(expected, first.h_codes)
        results.append(
            BaselineResult(
                id=path.stem,
                product_name=truth.product_name,
                expected=sorted(set(expected)),
                system=system_codes,
                runs=records,
                comparison=comparison,
                consistent=len(set(sets)) <= 1,
                distinct_answers=len(set(sets)) or 1,
                invented=invented_codes(first, substances, system_codes),
                numeric_claims=numeric_claims(first, derivations),
            )
        )
        system_results.append(compare_h_codes(expected, system_codes))

    report = BaselineReport(
        created_at=dt.datetime.now(dt.UTC),
        manifest=baseline_manifest(active_client, active_grounding, active_settings, runs),
        results=results,
        baseline_totals=_totals([result.comparison for result in results]),
        system_totals=_totals(system_results),
        calls=sum(1 for record in active_client.records if not record.cache_hit),
        cache_hits=sum(1 for record in active_client.records if record.cache_hit),
        elapsed_seconds=round(time.monotonic() - started, 2),
    )
    return report, raw


def rescore_from_raw(
    raw_path: Path | str,
    *,
    mixture_dir: Path | str = MIXTURE_DIR,
    ground_truth_dir: Path | str = GROUND_TRUTH_DIR,
) -> tuple[BaselineReport, list[dict[str, Any]]]:
    """Rebuild the report from ``baseline_raw.json``, making no calls at all.

    The scoring is a pure function of the model's answers and the frozen ground truth, so a
    reviewer with no key can reproduce every number in the report from the saved answers — and
    a correction to the analysis costs nothing to apply. The calls are **not** re-counted:
    the manifest's figures belong to the run that made them.
    """
    import json

    from sds_agent.data.snapshot import load_snapshot
    from sds_agent.graph.nodes import snapshot_provider
    from sds_agent.rule_engine import build_mixture_classification, classify_hazards

    payload = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    raw: list[dict[str, Any]] = list(payload.get("answers") or [])
    manifest = dict(payload.get("manifest") or {})
    load_snapshot()

    by_mixture: dict[str, list[dict[str, Any]]] = {}
    for entry in raw:
        by_mixture.setdefault(str(entry["mixture"]), []).append(entry)

    results: list[BaselineResult] = []
    system_results = []
    for path in mixture_files(mixture_dir):
        entries = by_mixture.get(path.stem)
        if not entries:
            continue
        mixture = load_mixture(path)
        truth = load_ground_truth(Path(ground_truth_dir) / path.name)
        substances = snapshot_provider()(mixture)
        classification, _notes = build_mixture_classification(
            classify_hazards(mixture.components, substances)
        )
        system_codes = sorted({hazard.h_code for hazard in classification.hazards})
        derivations = {
            hazard.h_code: hazard.derivation.computation for hazard in classification.hazards
        }

        answers = [BaselineAnswer.model_validate(entry["answer"]) for entry in entries]
        records = [
            RunRecord(
                run=int(entry["run"]),
                h_codes=answer.h_codes,
                signal_word=answer.signal_word,
                pictograms=sorted(answer.pictograms),
                hazards=list(answer.hazards),
                cache_hit=bool(entry.get("cache_hit")),
            )
            for entry, answer in zip(entries, answers, strict=True)
        ]
        first = answers[0]
        sets = [tuple(record.h_codes) for record in records]
        expected = [hazard.h_code for hazard in truth.expected.hazards]
        results.append(
            BaselineResult(
                id=path.stem,
                product_name=truth.product_name,
                expected=sorted(set(expected)),
                system=system_codes,
                runs=records,
                comparison=compare_h_codes(expected, first.h_codes),
                consistent=len(set(sets)) <= 1,
                distinct_answers=len(set(sets)) or 1,
                invented=invented_codes(first, substances, system_codes),
                numeric_claims=numeric_claims(first, derivations),
            )
        )
        system_results.append(compare_h_codes(expected, system_codes))

    report = BaselineReport(
        created_at=dt.datetime.now(dt.UTC),
        manifest={**manifest, "rescored_from": str(raw_path)},
        results=results,
        baseline_totals=_totals([result.comparison for result in results]),
        system_totals=_totals(system_results),
        calls=0,
        cache_hits=0,
    )
    return report, raw


def _totals(comparisons: Sequence[CodeComparison]) -> Totals:
    """Totals over a list of comparisons, using #16's own arithmetic."""
    from sds_agent.evaluation.runner import (
        LabelComparison,
        MixtureResult,
        StatementComparison,
        VerificationSummary,
    )

    stand_ins = [
        MixtureResult(
            id=str(index),
            classification=comparison,
            label=LabelComparison(),
            p_statements=StatementComparison(),
            verification=VerificationSummary(status="n/a", deterministic_passed=True),
        )
        for index, comparison in enumerate(comparisons)
    ]
    return totals_of(stand_ins)


def baseline_manifest(client: Any, grounding: Any, settings: Any, runs: int) -> dict[str, Any]:
    """What produced these numbers."""
    from sds_agent.render import git_commit, git_dirty

    return {
        "provider": settings.LLM_PROVIDER,
        "model": settings.LLM_MODEL,
        "llm_mode": settings.LLM_MODE,
        "prompt_version": PROMPT_VERSION,
        "runs_per_mixture": runs,
        "grounding": grounding.describe() if grounding is not None else "none",
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
    }


# ------------------------------------------------------------------------------------------
# The reports
# ------------------------------------------------------------------------------------------


def baseline_markdown(report: BaselineReport) -> str:
    """The baseline report a person reads."""
    manifest = report.manifest
    consistent, total = report.consistency
    baseline, system = report.baseline_totals, report.system_totals
    dirty = {True: "uncommitted changes", False: "clean", None: "no git checkout"}[
        manifest["git_dirty"]
    ]
    lines = [
        "# Baseline — the same model, the same inputs, no rule engine",
        "",
        f"Generated {report.created_at.isoformat()} in {report.elapsed_seconds:g} s. "
        f"{report.calls} provider call(s), {report.cache_hits} served from cache.",
        "",
        "**This run**",
        "",
        f"- **Model:** {manifest['provider']}/{manifest['model']}, cache mode "
        f"`{manifest['llm_mode']}`, prompt `{manifest['prompt_version']}`",
        f"- **Runs per mixture:** {manifest['runs_per_mixture']}",
        f"- **Grounding:** {manifest['grounding']}",
        f"- **Code:** {manifest['git_commit']} ({dirty})",
        "",
        "The baseline is given the components with concentrations, every component's harmonised "
        "record (Annex VI classifications with categories and H-codes, specific concentration "
        "limits, M-factors, acute toxicity estimates, data gaps) and the same Purple Book "
        "passages the system retrieves. It is given neither the rule engine's output nor the "
        "ground truth. The passages are chapter-scoped from the engine's own classification, "
        "which tells the baseline where to look — an advantage left in place on purpose, "
        "because a handicapped baseline proves nothing.",
        "",
        "## Classification, side by side",
        "",
        "| Mixture | Ground truth | Full system | Baseline (run 1) | Runs 2-3 same? | "
        "Baseline missing | Baseline extra |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        repeats = [record for record in result.runs[1:] if not record.error]
        same = (
            "—"
            if not repeats
            else ("yes" if result.consistent else f"no ({result.distinct_answers} answers)")
        )
        lines.append(
            f"| {result.id} | {' '.join(result.expected) or '—'} | "
            f"{' '.join(result.system) or '—'} | "
            f"{' '.join(result.comparison.ours) or 'none'} | {same} | "
            f"{' '.join(result.comparison.missing) or '—'} | "
            f"{' '.join(result.comparison.extra) or '—'} |"
        )

    def figure(totals: Totals) -> str:
        """Recall and precision, or n/a."""
        recall = f"{totals.recall:.0%}" if totals.recall is not None else "n/a"
        precision = f"{totals.precision:.0%}" if totals.precision is not None else "n/a"
        return (
            f"{totals.matched}/{totals.expected} matched, {totals.missing} missing, "
            f"{totals.extra} extra — recall {recall}, precision {precision}"
        )

    lines.extend(
        [
            "",
            "## Totals",
            "",
            "| | Result |",
            "| --- | --- |",
            f"| **Full system** (deterministic rule engine) | {figure(system)} |",
            f"| **Baseline** (same model, same inputs) | {figure(baseline)} |",
            "",
            f"**Consistency.** {consistent} of {total} mixtures gave the same H-code set on "
            f"every one of the {manifest['runs_per_mixture']} runs. The full system's "
            "classification is deterministic — the rule engine is a pure function of the "
            "component data, and the model never touches it — so its H-codes are identical on "
            "every run by construction, which `eval/reports/eval_results.md` and the "
            "integration test both hold.",
            "",
            f"**Invented codes.** {report.invented_total} H-code(s) the baseline gave that no "
            "component carries and that no mixture rule produced from those components. A code "
            "like that did not come from the data it was shown.",
            "",
        ]
    )

    lines.extend(_per_mixture_detail(report))
    lines.extend(
        [
            "",
            "## The prompt, in full",
            "",
            "Short, neutral, and not weakened to flatter the system. The system message:",
            "",
            "```",
            SYSTEM_PROMPT,
            "```",
            "",
            "The user message, filled in per mixture:",
            "",
            "```",
            USER_TEMPLATE,
            "```",
            "",
            f"The raw answers are in `{RAW_JSON}`, one entry per run, so the numbers above can "
            "be checked without a key.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _per_mixture_detail(report: BaselineReport) -> list[str]:
    """Per mixture: what changed between runs, what was invented, what it claimed."""
    lines = ["## Per mixture", ""]
    for result in report.results:
        lines.append(f"### {result.id}")
        lines.append("")
        for record in result.runs:
            if record.error:
                lines.append(f"- run {record.run}: **failed** — {record.error}")
                continue
            lines.append(
                f"- run {record.run}: {' '.join(record.h_codes) or 'none'} · signal word "
                f"{record.signal_word or '—'} · pictograms "
                f"{' '.join(record.pictograms) or '—'}"
                + (" · from cache" if record.cache_hit else "")
            )
        if result.invented:
            lines.append(
                f"- **invented:** {' '.join(result.invented)} — not carried by any component "
                "and not produced by any rule from these components"
            )
        if result.numeric_claims:
            lines.append("- numbers it stated, beside the engine's own computation:")
            for claim in result.numeric_claims:
                lines.append(f'  - {claim["h_code"]}: "{claim["claim"]}"')
                lines.append(f"    - engine: {claim['engine_computation']}")
        lines.append("")
    return lines


def baseline_json(report: BaselineReport) -> dict[str, Any]:
    """The machine-readable report, with the derived figures spelled out."""
    payload = report.model_dump(mode="json")
    payload["schema"] = "sds-agent/baseline/v1"
    for key, totals in (
        ("baseline_totals", report.baseline_totals),
        ("system_totals", report.system_totals),
    ):
        payload[key]["recall"] = totals.recall
        payload[key]["precision"] = totals.precision
    consistent, total = report.consistency
    payload["summary"] = {
        "consistent_mixtures": consistent,
        "mixtures": total,
        "invented_codes": report.invented_total,
        "calls": report.calls,
        "cache_hits": report.cache_hits,
    }
    return payload


def write_baseline(
    report: BaselineReport, raw: Sequence[dict[str, Any]], out_dir: Path | str
) -> dict[str, Path]:
    """Write the report, the JSON and the raw answers."""
    import json

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": directory / RESULTS_JSON,
        "markdown": directory / RESULTS_MD,
        "raw": directory / RAW_JSON,
    }
    paths["json"].write_text(
        json.dumps(baseline_json(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["markdown"].write_text(baseline_markdown(report), encoding="utf-8")
    paths["raw"].write_text(
        json.dumps(
            {"manifest": report.manifest, "answers": list(raw)}, indent=2, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
    return paths


def summarise_baseline(report: BaselineReport) -> str:
    """One line for the terminal."""
    baseline, system = report.baseline_totals, report.system_totals
    consistent, total = report.consistency
    return (
        f"baseline {baseline.matched}/{baseline.expected} matched "
        f"(recall {baseline.recall:.0%}) against the system's {system.matched}/"
        f"{system.expected} ({system.recall:.0%}); consistent on {consistent}/{total}; "
        f"{report.invented_total} invented code(s); {report.calls} call(s)"
    )
