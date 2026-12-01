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

## Development

```bash
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
```
