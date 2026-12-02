[![CI](https://github.com/anilgehlotn/ghs-sds-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/anilgehlotn/ghs-sds-agent/actions/workflows/ci.yml)

# ghs-sds-agent

Generates a GHS-compliant Safety Data Sheet — all 16 sections, as JSON and Markdown — for a
chemical mixture given full IUPAC names and optional concentrations. A deterministic rule engine
classifies the mixture; LangGraph agents gather the data, write the prose and verify the result.

**Thesis:** agents use deterministic tools for anything legally precise; the LLM handles reasoning
and language. Every claim is cited and verified.

## Documentation

- [Problem statement](docs/00-problem-statement.md) — the assignment, as given.
- [Handoff](docs/HANDOFF.md) — how to work on this repo: rules, branches, commits, commands.
- [Progress](docs/PROGRESS.md) — milestones, issue status, schedule, open questions.
- [Architecture](docs/ARCHITECTURE.md) — flow, components, agents, verification, decisions.
- [Evaluation results](eval/reports/eval_results.md) — the six mixtures against real supplier
  SDSs, with every missing and extra H-code categorised and evidenced.
- [Fault injection](eval/reports/fault_injection.md) — 26 faults injected into finished
  documents, what the verification layers caught, and every miss with the reason.

## Running it

```bash
# one sheet, or six, written as JSON and Markdown
uv run sds-agent generate eval/mixtures/m4_sodium_hypochlorite_5.yaml --out out
uv run sds-agent generate eval/mixtures/*.yaml --out examples

# the evaluation: six mixtures against the frozen ground truth
uv run sds-agent eval          # writes eval/reports/eval_results.{json,md}

# fault injection: 26 faults into finished documents, and what the layers catch
uv run sds-agent faults        # writes eval/reports/fault_injection.{json,md}

# the HTTP API, with Server-Sent Events for progress (local, no auth)
uv run sds-agent serve --port 8000
# equivalently, under a process manager:
uv run uvicorn sds_agent.api:create_app --factory --port 8000

# the UI — needs the API running, in another terminal
uv run sds-agent ui                         # http://127.0.0.1:8501
uv run sds-agent ui --api http://127.0.0.1:8000 --port 8501
```

Two terminals, because they are two processes: the UI holds no state the server does not, so
it can be reloaded or closed without touching a run.

```bash
# terminal 1
uv run sds-agent serve
# terminal 2
uv run sds-agent ui
```

The UI runs headless and prints its URL; open that. It **displays only** — every figure on
every screen comes from `/health`, `/mixtures`, `/classify`, `/sds/stream` or `/runs/{id}`,
and it classifies nothing, computes no margin and decides no status.

With the server up, `http://127.0.0.1:8000/docs` is the full schema. The endpoints:

| Endpoint | What it does |
| --- | --- |
| `GET /health` | mode, grounding state, version, commit, and whether a run is in progress |
| `GET /mixtures` | the evaluation mixtures, for a UI to offer |
| `POST /classify` | the rule engine alone — milliseconds, so a slider can call it per move |
| `POST /sds` | the full run: document, Markdown, L5 report, manifest |
| `POST /sds/stream` | the same run as SSE, one message per progress event |
| `GET /runs/{run_id}` | a finished run, read back from `out/runs/` |

Whole runs are served one at a time, because `LLM_MAX_CONCURRENCY` is enforced per client
while a provider's rate limit is per key; a second request waits. `/classify` never waits.

## Development

```bash
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
```
