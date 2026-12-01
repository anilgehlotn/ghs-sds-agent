[![CI](https://github.com/anilgehlotn/ghs-sds-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/anilgehlotn/ghs-sds-agent/actions/workflows/ci.yml)

# ghs-sds-agent
Multi-agent system that generates GHS-compliant Safey Data Sheets for chemical mixtures from IUPAC names LangGraph + RAG + FastAPI.

## Development

```bash
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
```
