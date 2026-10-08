#!/usr/bin/env bash
# install_vllm.sh - a separate conda env with vLLM, to serve the LLM policy of `genomics discovery agent`.
# Safe to re-run. Kept apart from the "genomics" env: vLLM pins its own torch/transformers.
#
#   scripts/env/install_vllm.sh                      # env "vllm", Python 3.12, vLLM 0.31.0
#   scripts/env/install_vllm.sh --download           # + the default model's weights (~31 GB, HF cache)
#   VLLM_VERSION=0.31.0 MODEL=Qwen/Qwen3.8-27B-FP8 scripts/env/install_vllm.sh --env vllm --download
#
# Tested on a DGX Spark (GB10, aarch64, driver 580, CUDA 13.0). Then: scripts/ops/serve_llm.sh
set -euo pipefail

ENV_NAME="vllm"
PYTHON_VERSION="3.12"
VLLM_VERSION="${VLLM_VERSION:-0.31.0}"
MODEL="${MODEL:-Qwen/Qwen3.8-27B-FP8}"
DOWNLOAD=0

usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_NAME="$2"; shift 2 ;;
    --python) PYTHON_VERSION="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 1 ;;
  esac
done

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found: run scripts/env/install.sh first (it installs Miniforge)" >&2
  exit 1
fi
CONDA_BASE="$(conda info --base)"
ENV_PREFIX="${CONDA_BASE}/envs/${ENV_NAME}"

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  echo "Creating conda env ${ENV_NAME} (Python ${PYTHON_VERSION})"
  conda create -y -q -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi

if ! command -v uv >/dev/null 2>&1; then
  "${ENV_PREFIX}/bin/python" -m pip install -q uv
  UV="${ENV_PREFIX}/bin/uv"
else
  UV="$(command -v uv)"
fi

echo "Installing vLLM ${VLLM_VERSION} (torch build chosen for this machine's CUDA driver)"
VIRTUAL_ENV="${ENV_PREFIX}" "${UV}" pip install --python "${ENV_PREFIX}/bin/python" "vllm==${VLLM_VERSION}" --torch-backend=auto

"${ENV_PREFIX}/bin/python" - <<'EOF'
import torch, vllm
print(f"vllm {vllm.__version__}, torch {torch.__version__}, CUDA {torch.version.cuda}, GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))
EOF

if [[ "${DOWNLOAD}" -eq 1 ]]; then
  echo "Downloading ${MODEL}"
  "${ENV_PREFIX}/bin/hf" download "${MODEL}"
fi

echo "Done. Serve with: scripts/ops/serve_llm.sh   (env: ${ENV_NAME})"
