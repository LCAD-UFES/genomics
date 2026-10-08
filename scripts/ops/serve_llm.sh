#!/usr/bin/env bash
# serve_llm.sh - serve the discovery agent's LLM with vLLM (OpenAI-compatible API with tool calling).
#
#   scripts/ops/serve_llm.sh                         # Qwen/Qwen3.8-27B-FP8 on 127.0.0.1:8000, MTP speculative decoding
#   scripts/ops/serve_llm.sh --no-mtp                # without it (models without MTP heads)
#   MODEL=... PORT=8001 GPU_MEMORY_UTILIZATION=0.5 MAX_MODEL_LEN=65536 scripts/ops/serve_llm.sh
#   scripts/ops/serve_llm.sh -- --enforce-eager      # anything after -- goes to `vllm serve`
#
# Then: genomics discovery agent   (the default config points at http://localhost:8000/v1)
# Flags follow the vLLM recipe for Qwen3.8-27B (https://recipes.vllm.ai/Qwen/Qwen3.8-27B), adapted to a DGX Spark
# (GB10, 128 GB unified memory shared with the CPU): text only, FP8 KV cache, and a memory cap that leaves room for
# the visualizer, the AlphaGenome server and the discovery tools running next to it. MTP (3 draft tokens) measured on
# one Spark: 7.9 -> 13.8 tokens/s per request, 50 tokens/s with 4 concurrent requests.
set -euo pipefail

ENV_NAME="${VLLM_ENV:-vllm}"
MODEL="${MODEL:-Qwen/Qwen3.8-27B-FP8}"
SERVED_NAME="${SERVED_NAME:-${MODEL}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
EXTRA=()

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

MTP=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mtp) MTP=1; shift ;;
    --no-mtp) MTP=0; shift ;;
    -h|--help) usage 0 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage 1 ;;
  esac
done

CONDA_BASE="$(conda info --base 2>/dev/null || echo "${HOME}/miniforge3")"
VLLM="${CONDA_BASE}/envs/${ENV_NAME}/bin/vllm"
if [[ ! -x "${VLLM}" ]]; then
  echo "vLLM not found in env ${ENV_NAME}: run scripts/env/install_vllm.sh" >&2
  exit 1
fi
# vLLM / FlashInfer JIT-compile kernels for GPUs without prebuilt ones (GB10 is sm_121): they need the env's
# ninja and the CUDA toolkit's nvcc on PATH.
export PATH="${CONDA_BASE}/envs/${ENV_NAME}/bin:${PATH}"
if [[ -z "${CUDA_HOME:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
  export CUDA_HOME=/usr/local/cuda
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi

ARGS=(
  serve "${MODEL}"
  --served-model-name "${SERVED_NAME}"
  --host "${HOST}" --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --kv-cache-dtype fp8
  --language-model-only
  --reasoning-parser qwen3
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
)
if [[ "${MTP}" -eq 1 ]]; then
  ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
fi

echo "${VLLM} ${ARGS[*]} ${EXTRA[*]:-}"
exec "${VLLM}" "${ARGS[@]}" "${EXTRA[@]}"
