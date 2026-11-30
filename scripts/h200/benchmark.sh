#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

if [[ $# -lt 2 || ! "$1" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "Uso: $0 SERIE {tabular|ollaya|kev|laya|train-kev|train-laya|compare} [modelo ou checkpoint]" >&2
    exit 2
fi

SERIES="$RESULTS_ROOT/benchmarks/$1"
STEP="$2"
ARG="${3:-}"
EVAL_SPLIT="${EVAL_SPLIT:-validation}"
MAX_SAMPLES="${MAX_SAMPLES:-2000}"
WARMUP="${WARMUP:-12}"
TRAIN_FRACTION="${TRAIN_FRACTION:-1}"
THREADS="${THREADS:-8}"
GPU_UUID="${GPU_UUID:-auto}"
DEVICE="${DEVICE:-cuda}"
INSTRUCTION="${INSTRUCTION:-original}"
DESCRIPTIONS="${DESCRIPTIONS:-full}"
LAYA_PYTHON="${LAYA_PYTHON:-/opt/laya-venv/bin/python}"
LAYA_CLI="$(dirname "$LAYA_PYTHON")"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
export OLLAYA_IDS_OUTPUT_DIR="$SERIES/$EVAL_SPLIT"

[[ "$EVAL_SPLIT" == validation || "$EVAL_SPLIT" == test ]]
[[ "$DEVICE" == cpu || "$DEVICE" == cuda ]]

mkdir -p "$SERIES/logs" "$SERIES/checkpoints"
exec 9>"$SERIES/.lock"
flock -n 9 || { echo "A série já está em execução." >&2; exit 1; }
cd "$PROJECT_DIR"

ids() {
    ollaya-ids --config "$CONFIG_FILE" "$@"
}

if [[ ! -f "$SERIES/revision.txt" ]]; then
    git rev-parse HEAD > "$SERIES/revision.txt"
fi

EXTRA_GPU=()
if [[ "$DEVICE" == cuda ]]; then EXTRA_GPU=(--gpu-uuid "$GPU_UUID"); fi
EVAL_ARGS=(--eval-split "$EVAL_SPLIT" --max-samples "$MAX_SAMPLES"
           --warmup "$WARMUP" --profile --sample-interval "${SAMPLE_INTERVAL:-1}")

stop_server() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}

start_server() {
    local ready_url="$1" server_log="$2"
    shift 2
    if curl --silent --fail --max-time 2 "$ready_url" >/dev/null; then
        echo "Já existe um serviço em $ready_url." >&2
        return 1
    fi
    local started="$SECONDS"
    "$@" > "$server_log" 2>&1 &
    SERVER_PID=$!
    trap stop_server EXIT
    local i
    for ((i=0; i<${SERVER_WAIT_ATTEMPTS:-450}; i++)); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            tail -n 30 "$server_log" >&2
            return 1
        fi
        if curl --silent --fail --max-time 2 "$ready_url" > "$server_log.json"; then
            SERVER_STARTUP_SECONDS="$((SECONDS - started))"
            return 0
        fi
        sleep 2
    done
    echo "O serviço não respondeu. Veja $server_log." >&2
    return 1
}

run_name() {
    local name="$1"
    name="${name//:/-}"
    name="${name//@/-}"
    name="${name,,}-$DEVICE-$INSTRUCTION-$DESCRIPTIONS"
    if [[ ! "$name" =~ ^[a-z0-9][a-z0-9.-]*$ ]]; then
        echo "Nome inválido para os resultados: $name" >&2
        return 1
    fi
    printf '%s\n' "$name"
}

evaluate() {
    local name="$1" url="$2" model="$3" checkpoint="$4"
    local train_summary="${5:-}" log="$SERIES/logs/$1.log"
    ids evaluate-api "${EVAL_ARGS[@]}" "${EXTRA_GPU[@]}" \
        --server-pid "$SERVER_PID" --server-startup-seconds "$SERVER_STARTUP_SECONDS" \
        --inference-device "$DEVICE" \
        --base-url "$url" --model "$model" --run-name "$name" \
        --checkpoint "$checkpoint" --instruction "$INSTRUCTION" \
        --descriptions "$DESCRIPTIONS"
    cp "$log.json" "$OLLAYA_IDS_OUTPUT_DIR/results/$name/server.json"
    if [[ -f "$train_summary" ]]; then
        mkdir -p "$OLLAYA_IDS_OUTPUT_DIR/results/$name/train"
        cp "$train_summary" "$OLLAYA_IDS_OUTPUT_DIR/results/$name/train/resources.json"
    fi
}

laya_base() {
    local reference="$SERIES/laya-base.txt" path
    if [[ ! -f "$reference" ]]; then
        path="$("$LAYA_PYTHON" -c '
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

root = snapshot_download(
    "convaiinnovations/laya", revision=sys.argv[1], allow_patterns=["typed-decisions/**"],
)
print(Path(root) / "typed-decisions")
' "${LAYA_REVISION:-main}")"
        test -s "$path/rl_agent_config.json"
        printf '%s\n' "$path" > "$reference"
    fi
    cat "$reference"
}

measure_training() {
    local name="$1"
    shift
    python -m ollaya_ids.telemetry --gpu "$GPU_UUID" --interval "${SAMPLE_INTERVAL:-1}" \
        --output "$SERIES/training/$name/telemetry" -- "$@" \
        2>&1 | tee "$SERIES/logs/$name-train.log"
}

tabular_model() {
    local model="$1" device="$2" name="$1-$2"
    local saved="$SERIES/validation/results/$name/model.joblib"
    local options=()
    if [[ "$EVAL_SPLIT" == test && -f "$saved" ]]; then options=(--load-model "$saved"); fi
    if [[ "$device" == cuda ]]; then options+=(--gpu-uuid "$GPU_UUID"); fi
    ids baseline "${EVAL_ARGS[@]}" --rowwise --model "$model" --device "$device" \
        --jobs "$THREADS" --train-fraction "$TRAIN_FRACTION" --run-name "$name" "${options[@]}"
}

case "$STEP" in
    tabular)
        for model in random-forest mlp xgboost; do
            tabular_model "$model" cpu
        done
        tabular_model xgboost cuda
        ;;
    ollaya)
        MODEL="${ARG:-kev:4b}"
        NAME="$(run_name "ollaya-$MODEL")"
        URL=http://127.0.0.1:11435
        start_server "$URL/api/tags" "$SERIES/logs/$NAME.log" \
            env OLLAYA_DEVICE="$DEVICE" OLLAYA_HOST=127.0.0.1:11435 ollaya serve
        ollaya pull "$MODEL"
        ollaya show "$MODEL" > "$SERIES/logs/$NAME-model.txt"
        curl --fail --silent "$URL/api/tags" > "$SERIES/logs/$NAME.log.json"
        evaluate "$NAME" "$URL" "$MODEL" "$MODEL"
        ollaya ps > "$OLLAYA_IDS_OUTPUT_DIR/results/$NAME/loaded-models.txt"
        ;;
    kev)
        CHECKPOINT="${ARG:-jaredpalmer/kev-4b@v1.0}"
        if [[ "$CHECKPOINT" == /* ]]; then test -s "$CHECKPOINT/head.pt"; fi
        NAME="$(run_name "kev-native-${CHECKPOINT##*/}")"
        URL=http://127.0.0.1:18009
        if [[ "$DEVICE" == cpu ]]; then export CUDA_VISIBLE_DEVICES=""; fi
        start_server "$URL/v1/models" "$SERIES/logs/$NAME.log" \
            env KEV_DTYPE="${KEV_DTYPE:-bf16}" KEV_PREFIX_CACHE=0 \
            "$KEV_PYTHON" -m kev.serve --run "$CHECKPOINT" --host 127.0.0.1 --port 18009
        MODEL_CARD="$SERIES/logs/$NAME.log.json"
        if ! jq -e --arg run "$CHECKPOINT" --arg device "$DEVICE" \
            'any((.models // [])[]; .name == "kev-latest" and .run == $run and
                (.device == $device or ((.device // "") | startswith($device + ":"))))' \
            "$MODEL_CARD" >/dev/null; then
            echo "O Kev não confirmou o checkpoint ou dispositivo esperado. Veja $MODEL_CARD." >&2
            exit 1
        fi
        evaluate "$NAME" "$URL" kev-latest "$CHECKPOINT" \
            "$SERIES/training/${CHECKPOINT##*/}/telemetry/resources.json"
        ;;
    train-kev)
        case "${ARG:-4b}" in
            4b) BASE_MODEL=Qwen/Qwen3.5-4B-Base; INIT_FROM=jaredpalmer/kev-4b@v1.0 ;;
            0.8b) BASE_MODEL=Qwen/Qwen3.5-0.8B-Base; INIT_FROM=jaredpalmer/kev-0.8b@v1.0 ;;
            *) echo "Use 4b ou 0.8b para treino do Kev." >&2; exit 2 ;;
        esac
        NAME="kev-${ARG:-4b}-ajustado"
        CHECKPOINT="$SERIES/checkpoints/$NAME"
        test ! -e "$CHECKPOINT"
        test ! -e "$SERIES/training/$NAME/telemetry"
        DATA="$SERIES/training/$NAME/data"
        OLLAYA_IDS_OUTPUT_DIR="$DATA" ids export-kev --train-fraction "$TRAIN_FRACTION"
        measure_training "$NAME" "$KEV_PYTHON" -m kev.train \
            --data "$DATA/kev/train.jsonl" --base "$BASE_MODEL" --init_from "$INIT_FROM" \
            --epochs "${KEV_EPOCHS:-2}" --lr 2e-5 --batch 4 --accum 2 \
            --dtype bf16 --weights_dtype bf16 --checkpointing 1 --device cuda \
            --seed "${TRAIN_SEED:-42}" --out "$CHECKPOINT"
        test -s "$CHECKPOINT/head.pt"
        ;;
    laya)
        if [[ -n "$ARG" ]]; then
            CHECKPOINT="$ARG"
            NAME="$(run_name "${CHECKPOINT##*/}")"
        else
            CHECKPOINT="$(laya_base)"
            NAME="$(run_name laya-original)"
        fi
        test -s "$CHECKPOINT/rl_agent_config.json"
        URL=http://127.0.0.1:18010
        EXTRA_MODELS="$(jq -cn --arg path "$CHECKPOINT" '{"ereno-laya": $path}')"
        start_server "$URL/health" "$SERIES/logs/$NAME.log" \
            env LAYA_HOST=127.0.0.1 LAYA_PORT=18010 LAYA_DEVICE="$DEVICE" \
            LAYA_THREADS="$THREADS" LAYA_PRELOAD=1 LAYA_MODELS=ereno-laya \
            LAYA_DEFAULT_MODEL=ereno-laya LAYA_EXTRA_MODELS="$EXTRA_MODELS" \
            LAYA_JEV_STRICT=0 "$LAYA_CLI/laya-serve"
        jq -e --arg device "$DEVICE" \
            '(.loaded | index("ereno-laya") != null)
             and .device_is_preference == false and (.device | startswith($device))' \
            "$SERIES/logs/$NAME.log.json" >/dev/null
        evaluate "$NAME" "$URL" ereno-laya "$CHECKPOINT" \
            "$SERIES/training/${CHECKPOINT##*/}/telemetry/resources.json"
        ;;
    train-laya)
        NAME=laya-ajustado
        CHECKPOINT="$SERIES/checkpoints/$NAME"
        test ! -e "$CHECKPOINT"
        test ! -e "$SERIES/training/$NAME/telemetry"
        BASE="$(laya_base)"
        DATA="$SERIES/training/$NAME/data"
        OLLAYA_IDS_OUTPUT_DIR="$DATA" ids export-laya --train-fraction "$TRAIN_FRACTION"
        LAYA_ARGS=(--data "$DATA/laya/train.jsonl" --base "$BASE" --loss soft-ce
                   --epochs "${LAYA_EPOCHS:-2}" --micro-batch 8 --grad-accum 8
                   --seed "${TRAIN_SEED:-42}")
        "$LAYA_CLI/laya-train" "${LAYA_ARGS[@]}" --dry-run \
            > "$SERIES/logs/$NAME-dry-run.log" 2>&1
        measure_training "$NAME" "$LAYA_CLI/laya-train" "${LAYA_ARGS[@]}" \
            --out "$CHECKPOINT" --device cuda
        test -s "$CHECKPOINT/model.safetensors"
        ;;
    compare)
        if [[ -n "${TARGET_FPR:-}" ]]; then
            ids compare --matched --target-fpr "$TARGET_FPR" \
                --validation-results "$SERIES/validation/results"
        else
            ids compare --matched
        fi
        ;;
    *) echo "Etapa desconhecida: $STEP" >&2; exit 2 ;;
esac
