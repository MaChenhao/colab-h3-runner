#!/usr/bin/env bash
# One-command cloud bootstrap for Google Colab (A100-SXM4-40GB/80GB, L4, Python 3.13 + PyTorch cu130)
# and Linux CUDA hosts (RunPod / Vast.ai).
# - Keeps ComfyUI >= 0.30.0 on fast local SSD (/content/ComfyUI) — NEVER inside the workspace.
# - Preserves preinstalled Colab PyTorch/CUDA (e.g. PyTorch 2.14.1+cu130) without reinstalling torch.
# - Strips WebUI-only packages (comfyui-frontend-package, comfyui-workflow-templates*,
#   comfyui-embedded-docs; ~729 MB wheels) by default for headless inference; set
#   INSTALL_COMFY_UI_PACKAGES=1 to restore them.
# - Prefers `uv pip install --system --no-cache` when uv is available (falling back to
#   `python3 -m pip install --no-cache-dir`) to avoid double-writing overlayfs caches.
set -euo pipefail

filter_comfy_requirements() {
  local src="$1"
  local dst="$2"
  local strip_torch="${3:-1}"
  local strip_ui="${4:-1}"

  local patterns=()
  if [[ "${strip_torch}" == "1" ]]; then
    # Keep torchsde and unrelated packages; strip only torch/torchvision/torchaudio.
    patterns+=('^[[:space:]]*(torch|torchvision|torchaudio)([[:space:]=<>!~;\[]|$)')
  fi
  if [[ "${strip_ui}" == "1" ]]; then
    # Strip WebUI-only packages (~729 MB compressed wheels: workflow-templates + 8 media packs,
    # embedded-docs, frontend-package). Headless ComfyUI passes an empty --front-end-root instead.
    patterns+=('^[[:space:]]*comfyui[-_](frontend[-_]package|workflow[-_]templates([_-][A-Za-z0-9._-]+)?|embedded[-_]docs)([[:space:]=<>!~;\[]|$)')
  fi

  if [[ "${#patterns[@]}" -eq 0 ]]; then
    cp "${src}" "${dst}"
    return 0
  fi

  local combined
  combined="$(IFS='|'; printf '%s' "${patterns[*]}")"
  grep -Eiv "${combined}" "${src}" > "${dst}" || [[ $? -eq 1 ]]
}

detect_py_installer() {
  if command -v uv >/dev/null 2>&1; then
    echo "uv"
  else
    echo "pip"
  fi
}

py_install() {
  if [[ "$(detect_py_installer)" == "uv" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
      uv pip install -q --no-cache "$@"
    else
      uv pip install -q --system --no-cache "$@"
    fi
  else
    python3 -m pip install -q --no-cache-dir "$@"
  fi
}

FILTERED_REQS=""

main() {
  local COMFY_DIR="${COMFY_DIR:-/content/ComfyUI}"
  local RUNNER_DIR="${RUNNER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
  local COMFY_REF="${COMFY_REF:-master}"
  local INSTALL_SAGE_ATTENTION="${INSTALL_SAGE_ATTENTION:-1}"
  local INSTALL_COMFY_UI_PACKAGES="${INSTALL_COMFY_UI_PACKAGES:-0}"
  local INSTALLER
  INSTALLER="$(detect_py_installer)"

  echo "============================================================"
  echo "[bootstrap] colab-h3-runner cloud setup"
  echo "  COMFY_DIR                 = ${COMFY_DIR}"
  echo "  RUNNER_DIR                = ${RUNNER_DIR}"
  echo "  COMFY_REF                 = ${COMFY_REF}"
  echo "  INSTALL_COMFY_UI_PACKAGES = ${INSTALL_COMFY_UI_PACKAGES}"
  echo "  INSTALL_SAGE_ATTENTION    = ${INSTALL_SAGE_ATTENTION}"
  echo "  PY_INSTALLER              = ${INSTALLER} (no-cache)"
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

  local HAS_PREINSTALLED_CUDA_TORCH=0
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

  # 3. Install ComfyUI dependencies + runner dependencies (no cache, headless by default)
  local STRIP_UI_PACKAGES=1
  if [[ "${INSTALL_COMFY_UI_PACKAGES}" == "1" ]]; then
    STRIP_UI_PACKAGES=0
  fi

  echo "[bootstrap] installing ComfyUI & runner Python dependencies via ${INSTALLER}..."
  FILTERED_REQS="$(mktemp /tmp/comfy_reqs_filtered.XXXXXX.txt)"
  trap 'if [[ -n "${FILTERED_REQS:-}" ]]; then rm -f "${FILTERED_REQS}"; fi' EXIT
  filter_comfy_requirements "${COMFY_DIR}/requirements.txt" "${FILTERED_REQS}" "${HAS_PREINSTALLED_CUDA_TORCH}" "${STRIP_UI_PACKAGES}"

  local ORIG_COUNT FILTERED_COUNT SKIPPED_COUNT
  ORIG_COUNT="$(grep -c . "${COMFY_DIR}/requirements.txt" || true)"
  FILTERED_COUNT="$(grep -c . "${FILTERED_REQS}" || true)"
  SKIPPED_COUNT=$(( ORIG_COUNT - FILTERED_COUNT ))
  echo "[bootstrap] filtered ${SKIPPED_COUNT} requirement line(s) (strip_torch=${HAS_PREINSTALLED_CUDA_TORCH}, strip_ui=${STRIP_UI_PACKAGES})"

  py_install -r "${FILTERED_REQS}"
  rm -f "${FILTERED_REQS}"
  FILTERED_REQS=""
  py_install --no-deps -e "${RUNNER_DIR}"
  py_install "Pillow>=10.0.0" "requests>=2.31.0" "websocket-client>=1.7.0" "huggingface_hub>=0.25.0" "hf_transfer>=0.1.8" "av>=12.0.0"

  # 4. Optional SageAttention (best-effort prebuilt wheel; never blocks startup if unavailable)
  if [[ "${INSTALL_SAGE_ATTENTION}" == "1" ]]; then
    if python3 -c "import sageattention" >/dev/null 2>&1; then
      echo "[bootstrap] sageattention already available"
    else
      echo "[bootstrap] attempting prebuilt sageattention install (non-fatal)..."
      if ! py_install --only-binary=:all: sageattention 2>/dev/null; then
        echo "[bootstrap] prebuilt sageattention wheel unavailable; falling back to PyTorch native SDPA/FlashAttention"
      fi
    fi
  fi

  # 5. Pre-create local ComfyUI model, headless web root & input/output directories
  mkdir -p \
    "${COMFY_DIR}/models/diffusion_models" \
    "${COMFY_DIR}/models/loras" \
    "${COMFY_DIR}/models/text_encoders" \
    "${COMFY_DIR}/models/vae" \
    "${COMFY_DIR}/models/latent_upscale_models" \
    "${COMFY_DIR}/web_headless" \
    "${COMFY_DIR}/input" \
    "${COMFY_DIR}/output"

  echo "[bootstrap] ready! HF_HUB_ENABLE_HF_TRANSFER=1 will be used automatically."
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  main "$@"
fi
