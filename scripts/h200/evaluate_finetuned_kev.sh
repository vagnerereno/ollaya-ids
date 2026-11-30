#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_DIR}/ereno-kev-4b}"
test -s "${CHECKPOINT_DIR}/head.pt"
MAX_TEST_SAMPLES="${MAX_TEST_SAMPLES:-2000}"
SERVER_LOG="${LOG_DIR}/kev-server.log"

"${KEV_PYTHON}" -m kev.serve \
    --run "${CHECKPOINT_DIR}" \
    --host 127.0.0.1 \
    --port 8009 >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

wait_for_http http://127.0.0.1:8009/v1/models

ollaya-ids --config "${CONFIG_FILE}" evaluate-api \
    --base-url http://127.0.0.1:8009 \
    --endpoint /v1/systemone \
    --model kev-latest \
    --max-samples "${MAX_TEST_SAMPLES}" \
    --run-name kev-ereno-finetuned
