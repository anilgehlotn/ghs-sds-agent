# Handoff

## What this project is

A multi-agent system that turns a list of IUPAC names plus optional concentrations into a
GHS-compliant Safety Data Sheet with all 16 sections, as JSON and as Markdown.
A deterministic rule engine performs the classification; LangGraph agents gather data,
write the prose and verify the result.

**Thesis:** agents use deterministic tools for anything legally precise; the LLM handles
reasoning and language. Every claim is cited and verified.

## Read order

1. `docs/HANDOFF.md` (this file) — how to work here.
2. `docs/PROGRESS.md` — what is done, what is next.
3. `docs/ARCHITECTURE.md` — the design and the decisions behind it.
4. The GitHub issue you are working on — the scope you may touch.

## Non-negotiable rules

- The LLM never assigns a hazard class, H-code, pictogram or signal word. The rule engine does.
- Every value carries a source (`SourceRef`).
- Unknown data is reported as a `DataGap`, never guessed or filled from the model's memory.
- Pydantic models at every boundary — agent input, agent output, tool result, API response.
- Do not modify `src/sds_agent/models/` outside an issue dedicated to it; shared models change
  only on `main`.
- Every module ships with tests.
- No AI-tool-specific files (no `CLAUDE.md`, `AGENTS.md`, `.cursorrules` or similar).
- Never commit secrets. Keys live in `.env`, which is git-ignored; `.env.example` lists the
  variable names with empty values.

## Session routine

**Start**

1. Read `PROGRESS.md` and `ARCHITECTURE.md`, then the issue.
2. Create the branch for that issue.
3. Work only on that issue. Note anything else you spot in the issue tracker instead of fixing it.

**End**

1. `uv run ruff check .` and `uv run ruff format .` clean.
2. `uv run pytest` passing.
3. List the files you changed in the PR description.
4. Do **not** update `PROGRESS.md` on a feature branch — it is updated on `main` after each merge,
   so edits here cause conflicts between parallel branches.

## Branch naming

```
<type>/<issue>-<short-name>
```

`type` is one of `setup`, `feat`, `fix`, `docs`, `eval`. For example:
`feat/6-rule-engine`, `eval/16-eval-runner`.

## Commit format

Conventional commits, a short body of bullets, and the issue reference:

```
feat(rule-engine): add additivity rules for skin corrosion

- sum Cat 1 contributions with specific concentration limits
- record derivation with threshold margin
- cover Purple Book 3.2.3.3 worked examples in tests

Closes #6
```

## Parallel work

- Two coding tools may run at once, each in its own git worktree, on issues that do not touch the
  same files.
- Keep to the folders your issue owns — the issue says which. Typical split: rule engine
  (`rule_engine/`, `render/`) against data and retrieval (`data/`, `rag/`).
- Shared models (`src/sds_agent/models/`) change only on `main`, in their own issue.
- Merge one PR at a time. Pull `main` and re-run the checks before marking a branch finished.

## Commands

```bash
uv sync                   # install dependencies
uv run pytest             # tests
uv run ruff check .       # lint
uv run ruff format .      # format
```
