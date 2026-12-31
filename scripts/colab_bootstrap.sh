#!/usr/bin/env bash
# One-command cloud bootstrap for Google Colab (A100 80GB/40GB) and Linux CUDA hosts (RunPod / Vast.ai).
# Installs headless ComfyUI >= 0.30.0 on fast local disk (/content/ComfyUI) — NEVER inside Google Drive workspace.
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-/content/ComfyUI}"
RUNNER_DIR="${RUNNER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
COMFY_REF="${COMFY_REF:-master}"
INSTALL_SAGE_ATTENTION="${INSTALL_SAGE_ATTENTION:-1}"

echo "============================================================"
echo "[bootstrap] colab-h3-runner cloud setup"
echo "  COMFY_DIR  = ${COMFY_DIR}"
echo "  RUNNER_DIR = ${RUNNER_DIR}"
echo "  COMFY_REF  = ${COMFY_REF}"
echo "============================================================"

# 1. Verify system tools (ffmpeg, git, nvidia-smi)
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[bootstrap] installing ffmpeg..."
  apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null
fi
ffmpeg -version | head -n 1

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
else
  echo "[bootstrap] WARNING: nvidia-smi not found (CPU/dry-run host?)"
fi

# 2. Clone or update ComfyUI (>= 0.30.0) on fast local SSD
if [[ ! -d "${COMFY_DIR}/.git" ]]; then
  echo "[bootstrap] cloning Comfy-Org/ComfyUI -> ${COMFY_DIR}"
  git clone --depth 1 --branch "${COMFY_REF}" https://github.com/Comfy-Org/ComfyUI.git "${COMFY_DIR}"
else
  echo "[bootstrap] updating existing ComfyUI at ${COMFY_DIR}"
  git -C "${COMFY_DIR}" fetch --depth 1 origin "${COMFY_REF}"
  git -C "${COMFY_DIR}" checkout -f FETCH_HEAD
fi

# Verify ComfyUI contains native MiniMax H3 nodes (>= 0.30.0)
if [[ ! -f "${COMFY_DIR}/comfy_extras/nodes_minimax_h3.py" ]]; then
  echo "[bootstrap] ERROR: ${COMFY_DIR}/comfy_extras/nodes_minimax_h3.py not found! ComfyUI >= 0.30.0 is required." >&2
  exit 2
fi

# 3. Install ComfyUI dependencies + runner dependencies (keeping Colab preinstalled PyTorch/CUDA intact)
echo "[bootstrap] installing ComfyUI & runner Python dependencies..."
python3 -m pip install -q --upgrade pip
python3 -m pip install -q -r "${COMFY_DIR}/requirements.txt"
python3 -m pip install -q -e "${RUNNER_DIR}"
python3 -m pip install -q "huggingface_hub>=0.25.0" "hf_transfer>=0.1.8" "av>=12.0.0"

# 4. Optional SageAttention (best-effort prebuilt wheel; never blocks startup if unavailable)
if [[ "${INSTALL_SAGE_ATTENTION}" == "1" ]]; then
  if python3 -c "import sageattention" >/dev/null 2>&1; then
    echo "[bootstrap] sageattention already available"
  else
    echo "[bootstrap] attempting prebuilt sageattention install (non-fatal)..."
    if ! python3 -m pip install -q --only-binary=:all: sageattention 2>/dev/null; then
      echo "[bootstrap] prebuilt sageattention wheel unavailable; falling back to PyTorch native SDPA/FlashAttention"
    fi
  fi
fi

# 5. Pre-create local ComfyUI model directories
mkdir -p \
  "${COMFY_DIR}/models/diffusion_models" \
  "${COMFY_DIR}/models/text_encoders" \
  "${COMFY_DIR}/models/vae" \
  "${COMFY_DIR}/models/latent_upscale_models" \
  "${COMFY_DIR}/input" \
  "${COMFY_DIR}/output"

echo "[bootstrap] ready! HF_HUB_ENABLE_HF_TRANSFER=1 will be used automatically."
