# The Hugging Face Space image: one container, the API behind it, Streamlit in front.
#
# The source is cloned at build time rather than copied, so the Space repository holds only
# this file and its README and the GitHub repository stays the single place the code lives.
# Rebuilding the Space is then the whole of "deploy the latest main", with no files to keep
# in step and no second copy of the project to drift.
#
# NO KEY APPEARS ANYWHERE IN THIS FILE, and none may ever be added to it: an image layer is
# readable by anyone who can pull the image, and `docker history` prints build arguments.
# Keys reach the running container from HF Space Secrets, which are environment variables at
# runtime only.
FROM python:3.11-slim

ARG GIT_REF=main
ARG GIT_REPO=https://github.com/anilgehlotn/ghs-sds-agent

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/usr/local

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv

# HF runs the container as uid 1000; everything the process writes must belong to it.
RUN useradd -m -u 1000 user

WORKDIR /app
RUN git clone --depth 1 --branch "${GIT_REF}" "${GIT_REPO}" /app

# Runtime dependencies only: --no-dev leaves out pytest, ruff and mypy, which a server has no
# use for and which are the largest part of the dependency tree.
RUN uv sync --frozen --no-dev

# out/ holds finished runs; the two cache directories are written on every run. The Purple
# Book index is deliberately absent — it is built from a PDF this image does not fetch, so the
# demo runs ungrounded and says so on its own front page.
RUN mkdir -p /app/out /app/data/cache /app/data/llm_cache \
 && chown -R user:user /app

# The chain. Groq is NOT in it: the only models this project's Groq account can reach are
# small, and the one that could be tried truncated its tool call mid-JSON on the section
# schemas, which is a generation failure rather than a quota one and so is not something a
# fallback should paper over. Add `,groq` with LLM_MODEL_GROQ set once a model that can hold
# the schema is available.
ENV LLM_PROVIDER_CHAIN=gemini,template \
    LLM_PROVIDER=gemini \
    LLM_MODEL=gemini-3.5-flash-lite \
    LLM_MODE=cached \
    LLM_MAX_CONCURRENCY=2 \
    SDS_PUBLIC_DEMO=1 \
    LLM_CACHE_DIR=/app/data/llm_cache \
    SDS_API_HOST=127.0.0.1 \
    SDS_API_PORT=8000 \
    PORT=7860

USER user

# 7860 is the only port HF routes; the API stays on loopback, unreachable from outside.
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7860/_stcore/health || exit 1

ENTRYPOINT ["bash", "/app/deploy/start.sh"]
