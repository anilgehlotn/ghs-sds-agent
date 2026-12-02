"""L4, the auditor: what it sees, what it reports, and what it cannot do.

The last of those matters most. An auditor that could send agents back would be able to steer
the document towards whatever it prefers with no deterministic check behind it.
"""

import pytest

from sds_agent.agents.auditor import (
    AUDITOR_PROMPT_VERSION,
    AuditFinding,
    Auditor,
    AuditReport,
    as_issue,
    classification_summary,
    document_for_audit,
)
from sds_agent.config import Settings
from sds_agent.graph import final_state
from sds_agent.llm.client import LLMClient
from sds_agent.llm.fake import FakeChatModel
from tests.unit.verification.conftest import Case


def fake_auditor(tmp_path, *answers: object) -> tuple[Auditor, FakeChatModel]:
    """An auditor wired to a fake chat model."""
    chat = FakeChatModel(answers=list(answers))
    client = LLMClient(
        settings=Settings(LLM_PROVIDER="fake", LLM_MODEL="fake-model-1", LLM_MODE="live"),
        cache_dir=tmp_path / "cache",
        chat_model=chat,
    )
    return Auditor(client=client), chat


# ==========================================================================================
# What the auditor is shown
# ==========================================================================================


def test_the_auditor_sees_the_document_and_the_classification(irritant: Case) -> None:
    """Enough to review the result."""
    view = document_for_audit(irritant.sds)
    summary = classification_summary(irritant.classification)

    assert "## SECTION 4" in view
    assert "## SECTION 16" in view
    assert "Rinse cautiously with water" in view
    assert "NOT DETERMINED" in view, "a stated absence must be visible to the reviewer"
    assert irritant.classification.hazards[0].h_code in summary
    assert "Signal word:" in summary


def test_the_auditor_is_not_shown_how_the_draft_was_written(irritant: Case) -> None:
    """Isolation is the point: an auditor shown the working checks the working."""
    view = document_for_audit(irritant.sds) + classification_summary(irritant.classification)
    assert "Never invent a number" not in view, "the writers' system prompt must not leak"
    assert "CITABLE CONTEXT PASSAGES" not in view
    assert "FIX THESE ISSUES" not in view
    # The derivations are how the engine reasoned; the auditor gets the conclusions.
    assert "computation" not in view


def test_the_audit_prompt_forbids_rewriting() -> None:
    """The prompt has to say it, because the model would otherwise try."""
    from sds_agent.agents.sections import load_prompt

    prompt = load_prompt("auditor", AUDITOR_PROMPT_VERSION)
    assert "report" in prompt.casefold()
    assert "never edit" in prompt.casefold()
    assert "do not propose a classification" in prompt.casefold()


# ==========================================================================================
# LLM mode
# ==========================================================================================


def test_llm_findings_are_recorded_as_l4(tmp_path, irritant: Case) -> None:
    """Whatever the model reports comes back as L4 issues."""
    report = AuditReport(
        findings=[
            AuditFinding(
                section=7,
                field="storage_conditions",
                issue="Storage advice contradicts Section 10.",
                severity="error",
                suggestion="Reconcile the two.",
            ),
            AuditFinding(section=12, field=None, issue="Ecology is thin.", severity="warning"),
        ],
        summary="One contradiction, one gap.",
    )
    auditor, chat = fake_auditor(tmp_path, report)

    issues = auditor.review(irritant.sds, irritant.classification)

    assert chat.call_count == 1
    assert [issue.layer for issue in issues] == ["L4", "L4"]
    assert issues[0].section == 7
    assert issues[0].field == "storage_conditions"
    assert issues[0].severity == "error"
    assert "Reconcile the two." in issues[0].message
    assert issues[1].severity == "warning"
    assert auditor.last_report is not None
    assert auditor.last_report.summary == "One contradiction, one gap."


def test_an_info_finding_becomes_a_warning(tmp_path, irritant: Case) -> None:
    """The issue model carries two severities, and an audit note never blocks."""
    report = AuditReport(
        findings=[
            AuditFinding(section=16, issue="Consider adding a revision note.", severity="info")
        ]
    )
    auditor, _ = fake_auditor(tmp_path, report)
    assert auditor.review(irritant.sds, irritant.classification)[0].severity == "warning"


def test_a_clean_audit_reports_nothing(tmp_path, irritant: Case) -> None:
    """An audit that always finds something is an audit nobody reads."""
    auditor, _ = fake_auditor(tmp_path, AuditReport(findings=[], summary="Sound."))
    assert auditor.review(irritant.sds, irritant.classification) == []


def test_the_manifest_records_the_auditor_model(tmp_path, irritant: Case) -> None:
    """Who reviewed the draft is part of what produced it."""
    auditor, _ = fake_auditor(tmp_path, AuditReport(findings=[]))
    auditor.review(irritant.sds, irritant.classification)
    assert auditor.model_name == "fake/fake-model-1"


# ==========================================================================================
# Template mode
# ==========================================================================================


def test_the_template_auditor_reports_undetermined_counts(irritant: Case) -> None:
    """Without a model, completeness is what can be said without judgement."""
    auditor = Auditor(client=None)
    issues = auditor.review(irritant.sds, irritant.classification)

    assert issues, "a sheet with many blank fields should draw comment"
    assert all(issue.layer == "L4" for issue in issues)
    assert all(issue.severity in ("warning", "error") for issue in issues)

    sections = {issue.section for issue in issues}
    assert 12 in sections, "Section 12 is almost entirely undetermined here"
    message = next(issue.message for issue in issues if issue.section == 12)
    assert "not determined" in message
    assert "ecotoxicity" in message or "persistence_degradability" in message


def test_the_template_auditor_records_template_in_the_manifest() -> None:
    """No model reviewed the draft, and the manifest must not imply one did."""
    assert Auditor(client=None).model_name == "template"


def test_the_template_auditor_summarises_the_draft(irritant: Case) -> None:
    """The summary says plainly that nothing read it."""
    auditor = Auditor(client=None)
    auditor.review(irritant.sds, irritant.classification)
    assert auditor.last_report is not None
    assert "No model reviewed this draft." in auditor.last_report.summary


def test_the_template_auditor_reports_duplicated_prose(irritant: Case) -> None:
    """The same sentence answering two different questions is worth saying."""
    sds = irritant.with_text(
        13,
        "disposal_methods",
        irritant.sds.section_4.eye_contact.text,
        "UN GHS Rev.11 Annex 3, P305+P351+P338",
    )
    issues = Auditor(client=None).review(sds, irritant.classification)
    assert any("the same text appears in" in issue.message for issue in issues)


def test_a_section_with_few_blanks_is_not_reported(irritant: Case) -> None:
    """Saying it once per field would be noise a reviewer learns to skip."""
    issues = Auditor(client=None).review(irritant.sds, irritant.classification)
    # Section 4 leaves one field undetermined here, under the threshold.
    assert 4 not in {issue.section for issue in issues if "not determined" in issue.message}


# ==========================================================================================
# The auditor cannot trigger a retry
# ==========================================================================================


def test_audit_findings_never_retry_an_agent(tmp_path, irritant: Case) -> None:
    """An error from the auditor is recorded and acted on by nobody else."""
    report = AuditReport(
        findings=[
            AuditFinding(
                section=4,
                field="inhalation",
                issue="I would have written this differently.",
                severity="error",
            )
        ]
    )
    auditor, _ = fake_auditor(tmp_path, report)
    state = final_state(irritant.mixture, reviewer=auditor)

    assert state.retry_counts == {}, "an audit finding must not send an agent back"
    assert [finding.layer for finding in state.audit_findings] == ["L4"]
    assert state.audit_findings[0].severity == "error"
    assert state.pending_retries == []


def test_audit_findings_reach_the_compliance_report(tmp_path, irritant: Case) -> None:
    """Reported, so a reviewer sees them, even though they do not block."""
    report = AuditReport(
        findings=[AuditFinding(section=12, issue="Ecology is thin.", severity="warning")]
    )
    auditor, _ = fake_auditor(tmp_path, report)
    state = final_state(irritant.mixture, reviewer=auditor)

    assert state.compliance is not None
    assert any(issue.layer == "L4" for issue in state.compliance.issues)
    assert "auditor raised 1 finding(s)" in state.compliance.summary


def test_an_audit_error_does_not_fail_compliance(tmp_path, irritant: Case) -> None:
    """The verdict rests on the deterministic layers; #13's supervisor weighs the audit."""
    report = AuditReport(
        findings=[AuditFinding(section=4, issue="Not to my taste.", severity="error")]
    )
    auditor, _ = fake_auditor(tmp_path, report)
    state = final_state(irritant.mixture, reviewer=auditor)

    assert state.compliance is not None
    assert state.compliance.passed is True
    assert "1 at error severity" in state.compliance.summary


def test_the_graph_uses_the_template_auditor_by_default(irritant: Case) -> None:
    """No key configured means a deterministic audit, not no audit."""
    state = final_state(irritant.mixture)
    assert state.audit_findings
    assert all(finding.layer == "L4" for finding in state.audit_findings)


def test_a_finding_keeps_a_stable_rule_id() -> None:
    """Findings are counted by kind, so the id must not be random."""
    finding = AuditFinding(section=7, issue="Storage advice contradicts Section 10.")
    assert as_issue(finding).rule_id == as_issue(finding).rule_id
    assert as_issue(finding).rule_id.startswith("L4.auditor.")


@pytest.mark.parametrize("severity", ["error", "warning", "info"])
def test_every_severity_maps_to_a_valid_issue(severity: str) -> None:
    """The finding model allows three severities; the issue model allows two."""
    issue = as_issue(AuditFinding(issue="Something.", severity=severity))  # type: ignore[arg-type]
    assert issue.severity in ("error", "warning")
    assert issue.layer == "L4"
