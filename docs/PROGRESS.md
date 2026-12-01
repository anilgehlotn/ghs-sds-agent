# Progress

**Last updated:** 2026-12-01

## Issues

| Milestone | Issue | Title | Status |
| --- | --- | --- | --- |
| M0 | #1 | Project skeleton | done |
| M0 | #2 | CI | done |
| M0 | #3 | Planning docs | in progress |
| M0 | #4 | Shared Pydantic models | done |
| M0 | #5 | Ground truth for 6 mixtures | todo |
| M1 | #6 | Rule engine + derivation | todo |
| M1 | #7 | Label builder + H/P dataset | todo |
| M1 | #8 | Substance data resolver + curated data | todo |
| M1 | #9 | Purple Book RAG | todo |
| M2 | #10 | SDS section models + graph skeleton | todo |
| M2 | #11 | Four section agents | todo |
| M2 | #12 | Verification + retry loop + auditor | todo |
| M2 | #13 | Supervisor final check + assembly | todo |
| M3 | #14 | FastAPI + SSE streaming | todo |
| M3 | #15 | Streamlit UI | todo |
| M4 | #16 | Eval runner | todo |
| M4 | #17 | Baseline comparison | todo |
| M4 | #18 | Verifier fault injection | todo |
| M5 | #19 | Final README | todo |
| M5 | #20 | Architecture note | todo |
| M5 | #21 | Demo video | todo |
| M5 | #22 | Final check + submission | todo |

## Current focus

#3 planning docs — problem statement, handoff, progress and the architecture draft.

## Next up

#5 ground truth for the 6 evaluation mixtures, taken from real supplier SDSs and frozen before
the rule engine is written. Then M1: #6 and #7 (rule engine, label builder) in parallel with
#8 and #9 (substance data, Purple Book RAG).

## Open questions

- LLM provider and model choice. The baseline in #17 must use the same model as the full system,
  so this is settled before #11.
- Concentration basis is assumed to be % w/w. Confirm, and state the assumption in the output.

## Known issues

- If `import sds_agent` fails after a dependency change, the editable install is stale:
  `uv sync --reinstall-package sds-agent`.

## Schedule

| When | Plan |
| --- | --- |
| Tue night | M0 |
| Wed | M1 — rule engine ‖ data + RAG |
| Wed evening – Thu noon | M2 |
| Thu afternoon | M3 ‖ M4 |
| Fri until 3:00 PM | M5 |
