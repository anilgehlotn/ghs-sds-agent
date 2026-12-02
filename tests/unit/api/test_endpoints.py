"""The HTTP surface: health, the mixtures, classify, a full run and the stored runs.

Everything here runs in template mode against the committed snapshot, with no index, no
network and no model — which is the state CI runs in and the state the demo runs in.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sds_agent.api import app_version
from sds_agent.cli import generate
from sds_agent.config import Settings
from tests.unit.api.conftest import M4, mixture_payload, no_grounding


def test_health_says_what_this_server_is(client: TestClient) -> None:
    """One request has to answer: which model, was the book open, can it take a run."""
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["version"] == app_version()
    assert body["mode"] == "template", "no key is configured, so no model wrote anything"
    assert body["grounding"].startswith("none, "), "the index is not built in tests"
    assert body["busy"] is False
    assert body["git_commit"]
    assert body["git_dirty"] in (True, False, None)


def test_health_reads_the_settings_on_every_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run re-reads the settings when it starts, so ``/health`` must too.

    A key configured while the server is up changes what the next run does. ``/health`` used
    to answer from a snapshot taken at ``create_app``, which meant it could report ``template``
    beside a sheet whose manifest named a model — seen for real while #15 was being built.
    """
    from sds_agent.api import create_app

    monkeypatch.setenv("LLM_PROVIDER", "template")
    app = create_app(runs_dir=tmp_path / "runs", grounding=no_grounding())
    with TestClient(app) as fresh:
        assert fresh.get("/health").json()["mode"] == "template"

        monkeypatch.setenv("LLM_PROVIDER", "fake")
        monkeypatch.setenv("LLM_MODEL", "fake-model-1")
        assert fresh.get("/health").json()["mode"] == "fake", "the same server, read again"

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
        assert fresh.get("/health").json()["mode"] == "gemini/gemini-3.5-flash-lite"


def test_injected_settings_are_not_overridden_by_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that passed settings in keeps them; only the default path re-reads.

    Which is what lets the rest of this suite pin an app to template mode and have it stay
    there.
    """
    from sds_agent.api import create_app

    app = create_app(
        settings=Settings(LLM_PROVIDER="template"),
        runs_dir=tmp_path / "runs",
        grounding=no_grounding(),
    )
    with TestClient(app) as fresh:
        monkeypatch.setenv("LLM_PROVIDER", "fake")
        assert fresh.get("/health").json()["mode"] == "template"


def test_the_json_reports_how_much_of_the_sheet_is_not_determined(
    client: TestClient, tmp_path: Path
) -> None:
    """The same number the Markdown banner prints, from the same source.

    The UI shows it beside the verdict, so the two must agree: a consumer reading the JSON and
    a reader holding the sheet should not come to different conclusions about how much of it
    is filled in.
    """
    body = client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).json()
    verification = body["document"]["verification"]
    count = verification["not_determined_count"]

    assert count > 0, "a template-mode sheet is mostly stated absences"
    assert f"{count} field(s) not determined" in body["markdown"], (
        "the banner's number and the API's number are the same number"
    )
    assert sum(len(names) for names in verification["not_determined_by_section"].values()) == count
    assert verification["not_determined_by_section"]["9"], "Section 9's properties are absences"


def test_the_mixtures_are_offered_with_their_components(client: TestClient) -> None:
    """A UI loads the evaluation set from here rather than knowing the filenames."""
    body = client.get("/mixtures").json()

    assert len(body) == 6, "the six evaluation mixtures"
    found = {entry["id"]: entry for entry in body}
    assert M4 in found
    m4 = found[M4]
    assert m4["name"] == "Sodium hypochlorite solution"
    assert [component["iupac_name"] for component in m4["components"]] == [
        "sodium hypochlorite",
        "sodium hydroxide",
        "oxidane",
    ]
    assert m4["components"][0]["concentration_pct"] == 10


def test_classify_agrees_with_the_cli_on_m4(client: TestClient, tmp_path: Path) -> None:
    """The fast path and the full document must not disagree about the classification.

    Same engine, so the H-codes are the same; this is the test that would catch the endpoint
    quietly resolving substances from somewhere else.
    """
    response = client.post("/classify", json=mixture_payload(M4))
    assert response.status_code == 200
    body = response.json()

    from_api = sorted({hazard["h_code"] for hazard in body["classification"]["hazards"]})
    generate([Path("eval/mixtures") / f"{M4}.yaml"], tmp_path, quiet=True)
    document = json.loads((tmp_path / f"{M4}.json").read_text(encoding="utf-8"))
    from_cli = sorted(
        {h["h_code"] for h in document["document"]["section_2"]["classification"]["hazards"]}
    )

    assert from_api == from_cli == ["H314", "H318", "H400", "H411"]


def test_classify_carries_the_margin_and_its_unit(client: TestClient) -> None:
    """#15's slider reads the margin, and a margin without its unit cannot be read (#41)."""
    body = client.post("/classify", json=mixture_payload(M4)).json()

    rows = {row["h_code"]: row for row in body["derivations"]}
    assert rows["H314"]["margin_pct"] == pytest.approx(130.0)
    assert rows["H314"]["margin_unit"] == "percent_of_threshold"
    assert rows["H318"]["margin_unit"] == "not_applicable"
    assert body["elapsed_ms"] > 0


def test_classify_reports_the_label_and_the_component_lists(client: TestClient) -> None:
    """The whole answer in one response, so a slider never needs a second request."""
    body = client.post("/classify", json=mixture_payload(M4)).json()

    label = body["classification"]["label"]
    assert label["signal_word"] == "Danger"
    assert sorted(label["pictograms"]) == ["GHS05", "GHS09"]
    assert body["unidentified_components"] == []
    assert body["components_without_concentration"] == []
    assert body["components_without_hazard_data"] == []


def test_classify_names_a_component_that_counted_for_nothing(client: TestClient) -> None:
    """ "hydrogen chloride" is the supplier's name; the resolver knows "chlorane"."""
    body = client.post(
        "/classify",
        json={
            "components": [
                {"iupac_name": "hydrogen chloride", "concentration_pct": 11.5},
                {"iupac_name": "oxidane", "concentration_pct": 88.5},
            ]
        },
    ).json()

    assert body["unidentified_components"] == ["hydrogen chloride"]
    assert body["classification"]["hazards"] == [], "nothing was classified, hence the warning"


def test_a_full_run_returns_the_document_the_sheet_and_the_verdict(client: TestClient) -> None:
    """``/sds`` is the CLI's output over HTTP, and the shapes have to match."""
    response = client.post("/sds", params={"name": M4}, json=mixture_payload(M4))
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "approved"
    assert body["name"] == M4
    assert body["run_id"]
    assert body["document"]["schema"] == "sds-agent/sds-document/v1"
    codes = sorted(
        {
            h["h_code"]
            for h in body["document"]["document"]["section_2"]["classification"]["hazards"]
        }
    )
    assert codes == ["H314", "H318", "H400", "H411"]

    for number in range(1, 17):
        assert f"## Section {number} — " in body["markdown"]
    assert body["markdown"].startswith("# Safety Data Sheet — ")

    assert body["compliance"]["status"] == "approved"
    assert body["compliance"]["checks"], "the L5 checks are part of the answer"
    assert body["manifest"]["mode"] == "template"
    assert body["manifest"]["grounding"] == client.get("/health").json()["grounding"]


def test_a_run_that_needs_review_is_still_http_200(client: TestClient) -> None:
    """A sheet that needs a human is a result, not an error; discarding it would be worse."""
    response = client.post(
        "/sds",
        json={
            "components": [
                {"iupac_name": "hydrogen chloride", "concentration_pct": 11.5},
                {"iupac_name": "oxidane", "concentration_pct": 88.5},
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_review"
    assert body["document"]["unidentified_components"] == ["hydrogen chloride"]
    assert "hydrogen chloride" in body["markdown"]


@pytest.mark.parametrize(
    ("payload", "because"),
    [
        ({"components": []}, "a mixture with no components cannot be classified"),
        ({"components": [{"concentration_pct": 10}]}, "a component needs a name"),
        (
            {
                "components": [
                    {"iupac_name": "ethanol", "concentration_pct": 70},
                    {"iupac_name": "ethanol", "concentration_pct": 30},
                ]
            },
            "the same component twice is a mistake, not a mixture",
        ),
        (
            {
                "components": [
                    {"iupac_name": "ethanol", "concentration_pct": 70},
                    {"iupac_name": "oxidane", "concentration_pct": 70},
                ]
            },
            "concentrations over 100 %",
        ),
        (
            {"components": [{"iupac_name": "ethanol", "concentration_pct": -5}]},
            "a negative concentration",
        ),
    ],
)
def test_bad_input_is_a_422_with_a_reason(
    client: TestClient, payload: dict[str, Any], because: str
) -> None:
    """The model's own validators are the API's validation, so the message names the field."""
    for path in ("/classify", "/sds"):
        response = client.post(path, json=payload)
        assert response.status_code == 422, f"{path}: {because}"
        detail = response.json()["detail"]
        assert detail and detail[0]["msg"], because


def test_a_stored_run_can_be_fetched_again(client: TestClient, app: Any) -> None:
    """``run_finished`` carries a run id, and the id is enough to recover the document."""
    body = client.post("/sds", params={"name": M4}, json=mixture_payload(M4)).json()
    run_id = body["run_id"]

    stored = client.get(f"/runs/{run_id}")
    assert stored.status_code == 200
    assert stored.json()["document"] == body["document"]
    assert stored.json()["markdown"] == body["markdown"]

    directory = Path(app.state.store.root) / run_id
    assert (directory / "document.json").is_file()
    assert (directory / "sheet.md").is_file()


def test_an_unknown_run_is_a_404(client: TestClient) -> None:
    """And a path that is not a run id is not resolved as one."""
    assert client.get("/runs/nope").status_code == 404
    assert client.get("/runs/..%2F..%2Fetc").status_code in (404, 400)
