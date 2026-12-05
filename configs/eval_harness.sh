#!/usr/bin/env bash
set -euo pipefail

# Evaluate an Unrealistic-Alpha HuggingFace model branch across core Open-Science benchmarks.
# Usage: ./configs/eval_harness.sh YOUR_HF_USER/unrealistic-alpha-450m base

MODEL_REPO="${1:?Usage: $0 <hf_model_repo> [revision]}"
REVISION="${2:-main}"
OUT_DIR="artifacts/eval/${REVISION}"

mkdir -p "${OUT_DIR}"

lm_eval --model hf \
  --model_args "pretrained=${MODEL_REPO},revision=${REVISION},dtype=bfloat16" \
  --tasks arc_easy,arc_challenge,mmlu,humaneval,mbpp \
  --batch_size auto \
  --confirm_run_unsafe_code \
  --output_path "${OUT_DIR}"
