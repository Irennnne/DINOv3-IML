#!/usr/bin/env bash
# DINOv3-IML training launcher
#
# Usage:
#   bash scripts/train.sh configs/lora_vitl_r32.yaml
#
# Requirements:
#   pip install imdlbenco peft torch
#
# Before running:
#   1. Edit the config YAML to set data_path, test_data_path,
#      dinov3_repo_path, and dinov3_weights_path for your system.
#   2. Ensure the DINOv3 backbone weights are downloaded.
#
set -euo pipefail

CONFIG="${1:-configs/lora_vitl_r32.yaml}"
CONFIG_TOOL="scripts/resolve_config.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

if [ ! -f "$CONFIG" ]; then
    echo "Error: config file not found: $CONFIG"
    exit 1
fi

if [ ! -f "$CONFIG_TOOL" ]; then
    echo "Error: config resolver not found: $CONFIG_TOOL"
    exit 1
fi

MODEL=$("$PYTHON_BIN" "$CONFIG_TOOL" "$CONFIG" --field model)
OUTPUT_DIR="${OUTPUT_DIR:-output/$(basename "${CONFIG%.yaml}")}"
MASTER_PORT="${MASTER_PORT:-29500}"
NPROC="${NPROC:-1}"
RESUME="${RESUME:-}"

CONFIG_ARGS=()
while IFS= read -r arg; do
    CONFIG_ARGS+=("$arg")
done < <("$PYTHON_BIN" "$CONFIG_TOOL" "$CONFIG" --cli-lines)

echo "========================================"
echo "Config:     $CONFIG"
echo "Model:      $MODEL"
echo "Output:     $OUTPUT_DIR"
echo "GPUs:       $NPROC"
echo "Resume:     ${RESUME:-none}"
echo "========================================"

mkdir -p "$OUTPUT_DIR"

RESOLVED_CONFIG="$OUTPUT_DIR/resolved_config.json"
RESOLVED_CONFIG_CANDIDATE=$(mktemp "$OUTPUT_DIR/.resolved_config.candidate.XXXXXX")
trap 'rm -f "$RESOLVED_CONFIG_CANDIDATE"' EXIT
"$PYTHON_BIN" "$CONFIG_TOOL" "$CONFIG" > "$RESOLVED_CONFIG_CANDIDATE"
if [ -f "$RESOLVED_CONFIG" ] && \
   ! cmp -s "$RESOLVED_CONFIG_CANDIDATE" "$RESOLVED_CONFIG"; then
    echo "Error: refusing to change resolved config for existing output: $OUTPUT_DIR"
    exit 1
fi
if [ -z "$RESUME" ] && \
   { [ -e "$OUTPUT_DIR/checkpoint-latest.pth" ] || \
     [ -e "$OUTPUT_DIR/checkpoint-best.pth" ]; }; then
    echo "Error: existing compact checkpoint requires explicit RESUME: $OUTPUT_DIR"
    exit 1
fi
if [ -n "$RESUME" ]; then
    if [ ! -f "$RESUME" ]; then
        echo "Error: resume checkpoint not found: $RESUME"
        exit 1
    fi
    OUTPUT_REALPATH=$(cd "$OUTPUT_DIR" && pwd -P)
    RESUME_REALPATH=$("$PYTHON_BIN" -c \
        'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$RESUME")
    if [ "$(dirname "$RESUME_REALPATH")" != "$OUTPUT_REALPATH" ]; then
        echo "Error: resume checkpoint must belong to OUTPUT_DIR"
        exit 1
    fi
    SELECTION=$("$PYTHON_BIN" scripts/select_resume_checkpoint.py \
        --resolved-config "$RESOLVED_CONFIG_CANDIDATE" "$RESUME")
    IFS=$'\t' read -r VERIFIED_RESUME VERIFIED_EPOCH <<< "$SELECTION"
    if [ "$VERIFIED_RESUME" != "$RESUME_REALPATH" ]; then
        echo "Error: resume checkpoint selection changed the requested path"
        exit 1
    fi
    echo "Verified resume checkpoint at epoch $VERIFIED_EPOCH"
fi
mv "$RESOLVED_CONFIG_CANDIDATE" "$RESOLVED_CONFIG"
export DINOIML_RESOLVED_CONFIG_PATH="$RESOLVED_CONFIG"

# Keep the command array non-empty so optional resume arguments are portable
# to Bash 3.2 as well as the Bash 5 runtime used on Vast.
TRAIN_ARGS=(
    "${CONFIG_ARGS[@]}"
    --output_dir "$OUTPUT_DIR"
    --log_dir "$OUTPUT_DIR"
)
if [ -n "$RESUME" ]; then
    TRAIN_ARGS+=(--resume "$VERIFIED_RESUME")
fi
TRAIN_ARGS+=(--find_unused_parameters)

# Local training entry point registers this repo's custom models first.
"$TORCHRUN_BIN" \
    --nproc_per_node="$NPROC" \
    --master_port="$MASTER_PORT" \
    train.py \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee -a "$OUTPUT_DIR/train.log"

echo "Training complete. Results in: $OUTPUT_DIR"
