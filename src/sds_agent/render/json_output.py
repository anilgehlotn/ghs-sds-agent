"""The JSON output: the whole document, the manifest, the verification report and the working.

Key order is fixed rather than sorted, because the order is part of what makes the file
readable: the manifest says what produced the document, then the document, then everything
that was checked about it, then what is missing, then how each hazard was derived. Two runs on
the same input differ only in the run id and the timestamps — a test holds that, because a
diffable output is the whole reason to pin the order.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from sds_agent.models import SafetyDataSheet, VerificationIssue
from sds_agent.render.document import RenderedRun
from sds_agent.verification.compliance import FinalComplianceReport
from sds_agent.verification.verifier import LAYER_ORDER


def sds_json(run: RenderedRun) -> dict[str, Any]:
    """The complete JSON document for one run."""
    return {
        "schema": "sds-agent/sds-document/v1",
        "name": run.name,
        "product_name": run.product_name,
        "status": run.status,
        "unidentified_components": list(run.compliance.unidentified_components),
        "components_without_concentration": list(run.compliance.components_without_concentration),
        "components_without_hazard_data": list(run.compliance.components_without_hazard_data),
        "manifest": run.manifest(),
        "document": _document(run.sds),
        "verification": verification_report(
            run.compliance, run.issues, not_determined=run.not_determined
        ),
        "data_gaps": run.data_gaps(),
        "derivations": run.derivations(),
    }


def dumps(run: RenderedRun) -> str:
    """The JSON document as text, with a trailing newline."""
    return json.dumps(sds_json(run), indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def _document(sds: SafetyDataSheet) -> dict[str, Any]:
    """The sixteen sections and their statuses, in Annex 4 order.

    The sheet's own compliance and manifest fields are left out: both are reported above, in
    the shapes this file uses, and carrying them twice would let the two disagree.
    """
    document: dict[str, Any] = {
        f"section_{number}": sds.section(number).model_dump(mode="json") for number in range(1, 17)
    }
    document["section_status"] = {
        str(number): status for number, status in sorted(sds.section_status.items())
    }
    return document


def verification_report(
    compliance: FinalComplianceReport,
    issues: list[VerificationIssue],
    *,
    not_determined: Mapping[int, Sequence[str]],
) -> dict[str, Any]:
    """The L0 to L5 report: what was checked, what failed and what still needs a human.

    ``not_determined`` is the document's stated absences, by section, as
    ``RenderedRun.not_determined`` counts them — the same count the Markdown banner prints, so
    a consumer reading the JSON and a reader holding the sheet cannot disagree about how much
    of it is filled in. Required rather than defaulted: a zero here would read as a complete
    sheet, and no caller should be able to produce that by forgetting an argument.
    """
    by_layer: dict[str, list[dict[str, Any]]] = {layer: [] for layer in LAYER_ORDER}
    for one in issues:
        by_layer.setdefault(one.layer, []).append(one.model_dump(mode="json"))
    return {
        "status": compliance.status,
        "reasons": list(compliance.reasons),
        "checks": [check.model_dump(mode="json") for check in compliance.checks],
        "failed_checks": compliance.failed_check_ids,
        "needs_review_sections": {
            str(number): reasons
            for number, reasons in sorted(compliance.needs_review_sections.items())
        },
        "issues_by_layer": {layer: by_layer.get(layer, []) for layer in LAYER_ORDER},
        "issue_counts": {
            "total": len(issues),
            "errors": sum(1 for one in issues if one.severity == "error"),
            "warnings": sum(1 for one in issues if one.severity == "warning"),
        },
        # What is missing from the sheet, which is a different question from what is wrong
        # with it: a document can pass every check above and still be mostly these.
        "not_determined_count": sum(len(names) for names in not_determined.values()),
        "not_determined_by_section": {
            str(number): list(names) for number, names in sorted(not_determined.items())
        },
        "audit_findings": [
            finding.model_dump(mode="json") for finding in compliance.audit_findings
        ],
        "llm_review": compliance.llm_review,
        "llm_notes": list(compliance.llm_notes),
    }
