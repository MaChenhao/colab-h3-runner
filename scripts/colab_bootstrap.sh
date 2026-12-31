#!/usr/bin/env bash
# One-command cloud bootstrap for Google Colab (A100-SXM4-40GB/80GB, Python 3.13 + PyTorch cu130)
# and Linux CUDA hosts (RunPod / Vast.ai).
# - Keeps ComfyUI >= 0.30.0 on fast local SSD (/content/ComfyUI) — NEVER inside the workspace.
# - Preserves preinstalled Colab PyTorch/CUDA (e.g. PyTorch 2.14.1+cu130) without reinstalling torch.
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

# 1. Verify system tools (ffmpeg, git, nvidia-smi) and preinstalled Python/PyTorch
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

HAS_PREINSTALLED_CUDA_TORCH=0
if python3 -c "import sys, torch; assert torch.cuda.is_available(); print(f'[bootstrap] reusing preinstalled Python {sys.version.split()[0]} + PyTorch {torch.__version__} (CUDA {torch.version.cuda})')" 2>/dev/null; then
  HAS_PREINSTALLED_CUDA_TORCH=1
else
  echo "[bootstrap] preinstalled CUDA PyTorch not detected; will install from ComfyUI requirements"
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

# 3. Install ComfyUI dependencies + runner dependencies WITHOUT touching preinstalled CUDA PyTorch
echo "[bootstrap] installing ComfyUI & runner Python dependencies..."
if [[ "${HAS_PREINSTALLED_CUDA_TORCH}" == "1" ]]; then
  FILTERED_REQS="$(mktemp /tmp/comfy_reqs_no_torch.XXXXXX.txt)"
  trap 'rm -f "${FILTERED_REQS}"' EXIT
  # Strip torch/torchvision/torchaudio/torchsde? (keep torchsde, strip only torch/torchvision/torchaudio)
  grep -Ev '^[[:space:]]*(torch|torchvision|torchaudio)([[:space:]=<>!~;\[]|$)' "${COMFY_DIR}/requirements.txt" > "${FILTERED_REQS}"
  python3 -m pip install -q -r "${FILTERED_REQS}"
else
  python3 -m pip install -q -r "${COMFY_DIR}/requirements.txt"
fi

python3 -m pip install -q --no-deps -e "${RUNNER_DIR}"
python3 -m pip install -q "Pillow>=10.0.0" "requests>=2.31.0" "websocket-client>=1.7.0" "huggingface_hub>=0.25.0" "hf_transfer>=0.1.8" "av>=12.0.0"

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

# 5. Pre-create local ComfyUI model & input/output directories
mkdir -p \
  "${COMFY_DIR}/models/diffusion_models" \
  "${COMFY_DIR}/models/text_encoders" \
  "${COMFY_DIR}/models/vae" \
  "${COMFY_DIR}/models/latent_upscale_models" \
  "${COMFY_DIR}/input" \
  "${COMFY_DIR}/output"

echo "[bootstrap] ready! HF_HUB_ENABLE_HF_TRANSFER=1 will be used automatically."
