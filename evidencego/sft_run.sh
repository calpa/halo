#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=/tmp/evidencego-sft
TRAIN_JSONL="$DATA_DIR/train.jsonl"
SFT_JSONL="$DATA_DIR/sft.jsonl"
STATS_JSON="$DATA_DIR/sft-stats.json"
ARTIFACT_DIR=${EVIDENCEGO_SFT_ARTIFACT_DIR:-}

usage() {
    cat <<'EOF'
Usage:
  bash evidencego/sft_run.sh data
  bash evidencego/sft_run.sh train [--key=value ...]

`data` generates evidencego_data's deterministic 3000-row train split and its SFT conversion under /tmp/evidencego-sft.
`train` does the same, then runs Halo SFT with evidencego/configs/sft-lora.yaml. Set EVIDENCEGO_SFT_ARTIFACT_DIR to copy
train.jsonl, sft.jsonl, sft-stats.json and sha256sums.txt there.
EOF
}

prepare_data() {
    mkdir -p "$DATA_DIR"
    python -m evidencego.generate --families all --n 3000 --seed 20261207 --out "$TRAIN_JSONL" --no-manifest
    python -m evidencego.expert_to_sft "$TRAIN_JSONL" --out "$SFT_JSONL" --seed 20261207 --max-length 4096 | tee "$STATS_JSON"
    (cd "$DATA_DIR" && sha256sum train.jsonl sft.jsonl > sha256sums.txt)
    if [[ -n "$ARTIFACT_DIR" ]]; then
        mkdir -p "$ARTIFACT_DIR"
        cp "$TRAIN_JSONL" "$SFT_JSONL" "$STATS_JSON" "$DATA_DIR/sha256sums.txt" "$ARTIFACT_DIR/"
    fi
}

mode=${1:-}
case "$mode" in
    data)
        prepare_data
        ;;
    train)
        shift
        prepare_data
        halo launch sft evidencego/configs/sft-lora.yaml -- "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
