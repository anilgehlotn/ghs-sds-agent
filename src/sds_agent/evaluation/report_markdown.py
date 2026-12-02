"""The evaluation report a person reads.

Ordered by what a reader has to know first. The per-category mismatch table comes before the
recall figure, because "22 of 32" is not a result on its own — it becomes one only once each
of the ten misses is attributed to the engine, to missing data, to a difference of method or
to a supplier classifying beyond the harmonised entry. The recall number is printed, once,
under that table.
"""

import json
from pathlib import Path
from typing import Any

from sds_agent.evaluation.runner import RESULTS_JSON, RESULTS_MD, EvalReport

CATEGORY_TITLES: dict[str, str] = {
    "engine_error": "Engine error",
    "data_gap": "Data gap",
    "method_difference": "Method difference",
    "supplier_self_classification": "Supplier self-classification",
    "jurisdiction_difference": "Jurisdiction difference",
    "uncategorised": "**Uncategorised**",
}
"""How each category reads in the report. ``uncategorised`` is bold because it is a to-do."""

CATEGORY_MEANINGS: dict[str, str] = {
    "engine_error": "our data and rules should have produced this; the engine is wrong",
    "data_gap": "the datum that would settle it is missing, often a test on the mixture",
    "method_difference": "both classify it, by different routes — measured against estimated",
    "supplier_self_classification": "no harmonised data supports it; the supplier's own call",
    "jurisdiction_difference": "EU CLP asks for it where UN GHS does not, or the reverse",
    "uncategorised": "nothing in the categories file explains this mismatch yet",
}


def sds_eval_markdown(report: EvalReport) -> str:
    """The whole report as Markdown."""
    blocks = [
        _header(report),
        _mismatch_section(report),
        _classification_section(report),
        _label_section(report),
        _statement_section(report),
        _verification_section(report),
        _completeness_section(report),
        _extra_cases_section(report),
    ]
    return "\n\n".join(block.rstrip() for block in blocks if block.strip()) + "\n"


def _header(report: EvalReport) -> str:
    """Title, and what produced the numbers."""
    manifest = report.manifest
    versions = manifest["data_versions"]
    dirty = {True: "uncommitted changes", False: "clean", None: "no git checkout"}[
        versions["git_dirty"]
    ]
    return "\n".join(
        [
            "# Evaluation — six mixtures against frozen ground truth",
            "",
            f"Generated {report.created_at.isoformat()} in {report.elapsed_seconds:g} s.",
            "",
            "**This run**",
            "",
            f"- **Mode:** {manifest['mode']}"
            + (
                f" ({', '.join(f'{k}: {v}' for k, v in sorted(manifest['models'].items()))})"
                if manifest["models"]
                else ""
            ),
            f"- **Grounding:** {manifest['grounding']}",
            f"- **LLM settings:** provider `{manifest['llm_provider']}`, "
            f"model `{manifest['llm_model'] or 'none'}`, cache mode `{manifest['llm_mode']}`",
            f"- **Rule pack:** {manifest['rule_pack']}",
            f"- **Data versions:** EU CLP Annex VI {versions['annex_vi']}; {versions['ghs']}; "
            f"substances {versions['substance_snapshot_id']}",
            f"- **Code:** {versions['git_commit']} ({dirty})",
            f"- **Mismatch categories:** `{report.categories_path}`",
            "",
            "Ground truth comes from real supplier safety data sheets, frozen before the rule "
            "engine was built; `eval/ground_truth/` holds one record per mixture with its "
            "source. Nothing in this report is tuned: the engine, the curated data and the "
            "ground truth are all unchanged by it.",
        ]
    )


def _mismatch_section(report: EvalReport) -> str:
    """The headline: what each mismatch is, by category."""
    mismatches = report.mismatches
    lines = [
        "## Why the misses happen",
        "",
        "Every missing and extra H-code, categorised from "
        f"`{report.categories_path}`. The runner never guesses: a mismatch with no entry is "
        "reported as uncategorised, and an entry matching no current mismatch is reported as "
        "stale.",
        "",
        "| Category | Count | What it means |",
        "| --- | --- | --- |",
    ]
    counts = mismatches.by_category
    for category, count in counts.items():
        lines.append(
            f"| {CATEGORY_TITLES.get(category, category)} | {count} | "
            f"{CATEGORY_MEANINGS.get(category, '')} |"
        )
    total = sum(counts.values())
    lines.extend(["| **Total** | " + f"**{total}** | |", ""])

    reviewers = sorted(
        {
            f"{item.reviewed_by}, {item.reviewed_on}"
            for item in mismatches.mismatches
            if item.reviewed and item.reviewed_by
        }
    )
    if reviewers and not mismatches.unreviewed and total:
        lines.append(
            f"All {total} categorisations have been reviewed ({'; '.join(reviewers)}). The "
            "evidence for each is below, so a reader can check the call rather than take it."
        )
        lines.append("")

    unreviewed = mismatches.unreviewed
    if unreviewed:
        lines.append(
            f"**{len(unreviewed)} of {total} categorisations are drafts** "
            "(`reviewed: false`): they state a reason and its evidence, but no human has "
            "checked them. Treat the table above as provisional until they are reviewed."
        )
        lines.append("")
    if mismatches.uncategorised:
        lines.append(
            f"**{len(mismatches.uncategorised)} mismatch(es) are uncategorised.** "
            "Each needs an entry with a reason and evidence before this table is complete."
        )
        lines.append("")
    if mismatches.stale_entries:
        lines.append("**Stale entries** — they explain a mismatch that no longer occurs:")
        lines.append("")
        for entry in mismatches.stale_entries:
            lines.append(
                f"- `{entry['mixture']}` {entry['h_code']} ({entry['direction']}, "
                f"{entry['category']})"
            )
        lines.append("")

    lines.extend(
        [
            "### Every mismatch",
            "",
            "| Mixture | H-code | Direction | Category | Reason | Reviewed |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in mismatches.mismatches:
        lines.append(
            f"| {item.mixture} | {item.h_code} | {item.direction} | "
            f"{CATEGORY_TITLES.get(item.category, item.category)} | "
            f"{item.reason or '—'} | {'yes' if item.reviewed else 'no'} |"
        )
    evidence = [item for item in mismatches.mismatches if item.evidence]
    if evidence:
        lines.extend(["", "### Evidence", ""])
        for item in evidence:
            lines.append(f"**{item.mixture} {item.h_code} ({item.direction})**")
            lines.extend(f"- {line}" for line in item.evidence)
            lines.append("")
    return "\n".join(lines)


def _classification_section(report: EvalReport) -> str:
    """The classification comparison, which is the result."""
    totals = report.totals
    lines = [
        "## Classification",
        "",
        "The mixture's **classification** H-codes against the ground truth's, not the label's: "
        "the label legitimately drops statements the classification holds — H318 beside H314, "
        "under the redundancy rule — so comparing labels would score a correct result as a "
        "miss.",
        "",
        "| Mixture | Expected | Ours | Matched | Missing | Extra |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        comparison = result.classification
        lines.append(
            f"| {result.id} | {' '.join(comparison.expected) or '—'} | "
            f"{' '.join(comparison.ours) or '—'} | "
            f"{' '.join(comparison.matched) or '—'} | "
            f"{' '.join(comparison.missing) or '—'} | "
            f"{' '.join(comparison.extra) or '—'} |"
        )
    recall = f"{totals.recall:.0%}" if totals.recall is not None else "n/a"
    precision = f"{totals.precision:.0%}" if totals.precision is not None else "n/a"
    lines.extend(
        [
            "",
            f"**{totals.expected} expected H-codes across {totals.mixtures} mixtures: "
            f"{totals.matched} matched, {totals.missing} missing, {totals.extra} extra — "
            f"recall {recall}, precision {precision}.**",
            "",
            "Read that with the category table above, not instead of it.",
        ]
    )
    return "\n".join(lines)


def _label_section(report: EvalReport) -> str:
    """Signal word and pictograms, with what a difference here actually means."""
    lines = [
        "## Signal word and pictograms",
        "",
        "A pictogram is a consequence, not an independent result: it is looked up from the "
        "classification, so a difference here is a classification difference seen again. The "
        "column is reported because it is what a reader of the label would notice first.",
        "",
        "| Mixture | Signal word | Match | Pictograms | Match |",
        "| --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        label = result.label
        lines.append(
            f"| {result.id} | {label.our_signal_word or '—'} "
            f"(expected {label.expected_signal_word or '—'}) | "
            f"{'yes' if label.signal_word_matches else 'no'} | "
            f"{' '.join(label.our_pictograms) or '—'} "
            f"(expected {' '.join(label.expected_pictograms) or '—'}) | "
            f"{'yes' if label.pictograms_match else 'no'} |"
        )
    differing = [result for result in report.results if not result.label.pictograms_match]
    if differing:
        lines.extend(
            [
                "",
                "Pictogram differences and the codes behind them: "
                + "; ".join(
                    f"{result.id} "
                    + ", ".join(
                        f"-{code}"
                        for code in sorted(
                            set(result.label.expected_pictograms) - set(result.label.our_pictograms)
                        )
                    )
                    + ", ".join(
                        f"+{code}"
                        for code in sorted(
                            set(result.label.our_pictograms) - set(result.label.expected_pictograms)
                        )
                    )
                    + " (from "
                    + " ".join(result.classification.missing + result.classification.extra)
                    + ")"
                    for result in differing
                )
                + ".",
            ]
        )
    return "\n".join(lines)


def _statement_section(report: EvalReport) -> str:
    """P-statements, reported and not scored."""
    lines = [
        "## Precautionary statements (reported, not scored)",
        "",
        "Several of the source sheets use older editions of Annex 3 than the Rev. 11 dataset "
        "this system selects from, so most disagreement here is edition drift rather than a "
        "selection error. Folding it into the classification score would make the score mean "
        "less, so it is kept out.",
        "",
        '**"Only ours" is large and is not an error count.** This system lists every '
        "precautionary statement the classification implies; a supplier prints a selection, "
        "chosen for the product, the pack and the audience. A sheet with four P-codes where we "
        "list thirty-seven is a supplier editing, not a disagreement about the hazard.",
        "",
        "| Mixture | Expected | Ours | Matched | Only expected | Only ours |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        statements = result.p_statements
        lines.append(
            f"| {result.id} | {len(statements.expected)} | {len(statements.ours)} | "
            f"{len(statements.matched)} | {' '.join(statements.only_expected) or '—'} | "
            f"{len(statements.only_ours)} |"
        )
    return "\n".join(lines)


def _verification_section(report: EvalReport) -> str:
    """What the verification layers found."""
    lines = [
        "## Verification",
        "",
        "| Mixture | L5 status | Failed checks | L0 | L1 | L2 | L3 | Blocking L4 | Advisory L4 "
        "| Data gaps |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        found = result.verification
        layers = found.issues_by_layer
        lines.append(
            f"| {result.id} | {found.status} | "
            f"{' '.join(found.failed_checks) or 'none'} | "
            f"{layers.get('L0', 0)} | {layers.get('L1', 0)} | {layers.get('L2', 0)} | "
            f"{layers.get('L3', 0)} | {found.blocking_audit_findings} | "
            f"{found.advisory_audit_findings} | {found.data_gaps} |"
        )
    return "\n".join(lines)


def _completeness_section(report: EvalReport) -> str:
    """How much of each sheet carries a value, kept apart from accuracy."""
    lines = [
        "## Section completeness (reported separately)",
        "",
        "Fields carrying a value against fields stating an absence, per section, counting each "
        "list entry — Section 9's seventeen properties are seventeen answers. A sheet can pass "
        "every check and still be mostly stated absences, which is why this is not folded into "
        "the classification result.",
        "",
        "| Mixture | Filled | Fields | "
        + " | ".join(f"§{number}" for number in range(1, 17))
        + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in range(1, 17)) + " |",
    ]
    for result in report.results:
        per_section = {section.section: section for section in result.completeness}
        cells = []
        for number in range(1, 17):
            section = per_section.get(number)
            cells.append(f"{section.filled}/{section.fields}" if section else "—")
        lines.append(
            f"| {result.id} | {result.fields_filled} | {result.fields_total} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def _extra_cases_section(report: EvalReport) -> str:
    """The unrecognised-component case."""
    lines = [
        "## Extra case — a component the resolver does not know",
        "",
        "Not an evaluation mixture and not in `eval/mixtures/`: it is m3 with its component "
        "under the name the supplier's sheet uses. What it measures is whether the system says "
        "it did not recognise the name, instead of producing a document with no hazards and "
        "approving it (#44).",
        "",
    ]
    for case in report.extra_cases:
        lines.extend(
            [
                f"### {case.id} — {'PASS' if case.passed else 'FAIL'}",
                "",
                f"- **Case:** {case.description}",
                f"- **Expected:** {case.expectation}",
                f"- **Status:** {case.status}",
                f"- **Unidentified components:** "
                f"{', '.join(case.unidentified_components) or 'none'}",
                f"- **H-codes produced:** {' '.join(case.h_codes) or 'none'}",
                "- **Reasons given to the reader:**",
                *(f"  - {reason}" for reason in case.reasons),
                "",
            ]
        )
    return "\n".join(lines)


def results_json(report: EvalReport) -> dict[str, Any]:
    """The machine-readable report, with the derived figures spelled out.

    The properties a reader of the Markdown sees — recall, precision, the category counts —
    are written into the JSON rather than left to be recomputed, so the two files cannot
    disagree about one run.
    """
    payload = report.model_dump(mode="json")
    payload["schema"] = "sds-agent/eval-results/v1"
    payload["totals"]["recall"] = report.totals.recall
    payload["totals"]["precision"] = report.totals.precision
    for result, serialised in zip(report.results, payload["results"], strict=True):
        serialised["classification"]["recall"] = result.classification.recall
        serialised["classification"]["precision"] = result.classification.precision
        serialised["fields_filled"] = result.fields_filled
        serialised["fields_total"] = result.fields_total
    payload["mismatches"]["by_category"] = report.mismatches.by_category
    payload["mismatches"]["uncategorised_count"] = len(report.mismatches.uncategorised)
    payload["mismatches"]["unreviewed_count"] = len(report.mismatches.unreviewed)
    return payload


def write_report(report: EvalReport, out_dir: Path | str) -> dict[str, Path]:
    """Write both report files, returning their paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"json": directory / RESULTS_JSON, "markdown": directory / RESULTS_MD}
    paths["json"].write_text(
        json.dumps(results_json(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["markdown"].write_text(sds_eval_markdown(report), encoding="utf-8")
    return paths


def summarise(report: EvalReport) -> str:
    """One line for the terminal."""
    totals = report.totals
    recall = f"{totals.recall:.0%}" if totals.recall is not None else "n/a"
    categories = ", ".join(
        f"{category}: {count}" for category, count in report.mismatches.by_category.items()
    )
    failures = [case.id for case in report.extra_cases if not case.passed]
    line = (
        f"{totals.mixtures} mixtures: {totals.matched}/{totals.expected} H-codes matched "
        f"(recall {recall}), {totals.missing} missing, {totals.extra} extra"
    )
    if categories:
        line += f" — {categories}"
    if failures:
        line += f"; extra case(s) FAILED: {', '.join(failures)}"
    return line
