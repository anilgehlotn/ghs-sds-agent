#!/usr/bin/env bash
# Start the API, wait for it to answer, then hand the container over to Streamlit.
#
# Two processes, one container, because that is what a Hugging Face Space is: one public port
# and whatever you like behind it. The API binds to loopback so nothing but this container can
# reach it, and Streamlit binds to 0.0.0.0:7860, which is the only port HF routes.
#
# The order matters. Streamlit starts in milliseconds and the API spends seconds importing
# LangGraph and the provider SDKs, so a UI started first greets every visitor with "cannot
# reach the API" until the server catches up. Waiting on /health rather than on a fixed sleep
# means the wait is as short as it can be and the failure, when there is one, says what failed.
#
# `exec` at the end is deliberate: Streamlit becomes PID 1, so a stop signal reaches it rather
# than this shell, and when it exits the container exits. The API is watched for the same
# reason in reverse — if it dies, nothing is left serving a UI that cannot work, so we stop.
set -euo pipefail

API_HOST="${SDS_API_HOST:-127.0.0.1}"
API_PORT="${SDS_API_PORT:-8000}"
UI_PORT="${PORT:-7860}"
API_URL="http://${API_HOST}:${API_PORT}"
WAIT_SECONDS="${SDS_API_WAIT_SECONDS:-180}"

log() { printf '[start.sh] %s\n' "$*"; }

log "starting the API on ${API_URL}"
python -m uvicorn sds_agent.api:create_app --factory \
  --host "${API_HOST}" --port "${API_PORT}" --log-level info &
API_PID=$!

# If the API dies at any point, take the container down with it rather than serve a UI that
# can only show connection errors. Polled rather than `wait`ed on, because the watcher runs
# in a subshell and `wait` only knows that shell's own children: in a subshell it returns
# immediately with "not a child of this shell", which made the watcher announce the API's
# death the instant it started.
watch_api() {
  while kill -0 "${API_PID}" 2>/dev/null; do sleep 2; done
  log "the API exited; stopping the container"
  kill -TERM 1 2>/dev/null || true
}
watch_api &

log "waiting up to ${WAIT_SECONDS}s for ${API_URL}/health"
for ((waited = 0; waited < WAIT_SECONDS; waited++)); do
  if ! kill -0 "${API_PID}" 2>/dev/null; then
    log "ERROR: the API process exited before it answered. Its log is above."
    exit 1
  fi
  if python -c "
import sys, urllib.request
try:
    with urllib.request.urlopen('${API_URL}/health', timeout=2) as answer:
        sys.exit(0 if answer.status == 200 else 1)
except Exception:
    sys.exit(1)
" 2>/dev/null; then
    log "the API is up after ${waited}s"
    break
  fi
  sleep 1
  if ((waited == WAIT_SECONDS - 1)); then
    log "ERROR: ${API_URL}/health did not answer within ${WAIT_SECONDS}s."
    log "The container is stopping rather than serving a UI that cannot reach its API."
    kill "${API_PID}" 2>/dev/null || true
    exit 1
  fi
done

# SDS_AGENT_API is the variable sds_agent.ui.client reads; see client.API_ENV_VAR.
export SDS_AGENT_API="${API_URL}"

log "starting Streamlit on 0.0.0.0:${UI_PORT}"
exec python -m streamlit run /app/src/sds_agent/ui/app.py \
  --server.address 0.0.0.0 \
  --server.port "${UI_PORT}" \
  --server.headless true \
  --browser.gatherUsageStats false
