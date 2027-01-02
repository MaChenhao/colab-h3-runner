# colab-h3-runner

Headless **ComfyUI (`>= 0.30.0`) + MiniMax H3** batch video runner built for **Google Colab (A100 80GB / 40GB)** and Linux CUDA hosts (**RunPod / Vast.ai**).

`colab-h3-runner` only handles cloud bootstrapping, on-demand weight staging, strict JSON manifest validation, and batch video execution. `--workspace` works identically with either:
- an **ephemeral local workspace** (e.g. `/content/job_workspace`) populated via `colab upload` and pulled back via `colab download` — **100% unattended with zero browser Drive-auth clicks**, or
- a **Google Drive mount** (e.g. `/content/drive/MyDrive/heroine_studio`).

ComfyUI, Python environments, and model weights always stay on fast local SSD (`/content/ComfyUI`), **never** inside `--workspace`.

---

## Supported Generation Modes

| Mode | Official ComfyUI Node (`>= 0.30.0`) | Behavior |
| --- | --- | --- |
| `t2v` | `MiniMaxH3ImageToVideo` (`fl2va`) | Pure text-to-audio+video |
| `i2v` | `MiniMaxH3ImageToVideo` (`fl2va`) | `start_frame` only |
| `fl2v` | `MiniMaxH3ImageToVideo` (`fl2va`) | `start_frame` + `end_frame`, **or `end_frame` only (`start_frame: null`)** |
| `mid_peak` | 2× `MiniMaxH3ImageToVideo` + `ffmpeg` | Anchors `peak_frame` in the middle: Part 1 (`start -> peak`) + Part 2 (`peak -> end`), drops Part 2 frame 0 to avoid stutter, applies 40ms `acrossfade` |
| `r2v` | `MiniMaxH3ReferenceToVideo` (`ref2va`) | 1–9 `ref_images`, 0–3 `ref_videos`, 0–3 `ref_audios` via `<Picture N>` / `<Video K>` / `<Audio J>` |

**Optional per-job enhancements:**
- `continue_from_prev: true`: Extracts the trailing 22 frames + stereo soundtrack from the previous completed job and anchors them at `frame_idx=0` using native **`MiniMaxH3AddGuide`**.
- `refine_upscale: true`: Pass-1 sampling at base resolution (`width / 1.5`, aligned to 32) followed by **`MiniMaxH3LatentUpscaleWithModel`** + **`SplitSigmas`** Pass-2 refinement to exact `width × height` (audio passes through untouched).

---

## Colab A100 (40GB / 80GB) Weight & Quantization Strategy

Verified live Colab A100 environment: **A100-SXM4-40GB + 83.5 GB RAM + 235 GB `/content` SSD + Python 3.13.18 + PyTorch 2.14.1+cu130**. `scripts/colab_bootstrap.sh` detects and **reuses Colab's preinstalled CUDA PyTorch directly** (filtering `torch`/`torchvision`/`torchaudio` out of `ComfyUI/requirements.txt`), skips WebUI-only packages (`comfyui-frontend-package`, `comfyui-workflow-templates*`, `comfyui-embedded-docs`; ~729 MB compressed wheels) by default via an empty `--front-end-root` (override with `INSTALL_COMFY_UI_PACKAGES=1`), and installs with `uv pip install --system --no-cache` when available (or `python3 -m pip install --no-cache-dir` fallback) to avoid double-writing `overlayfs` caches.

All weights are pulled on demand from [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) with `HF_HUB_ENABLE_HF_TRANSFER=1` **only for jobs remaining after `--indices` and `--skip-existing`**.

With `--quant auto` and `--video-vae-quant auto` (defaults), `gpu_profile.py` probes `nvidia-smi` + `torch.version.cuda` and picks the optimal stack:

| Hardware & Runtime | Auto Quant + Video VAE | ComfyUI Flags | Single-Chain Download |
| --- | --- | --- | --- |
| **Colab A100 40GB + PyTorch `cu130+`** | `pruned_int8_convrot` (19.53 GB) + `video_vae_int8_convrot` (2.62 GB) + `nvfp4_awq` (14.61 GB) | `--reserve-vram 2.0` (offloads smoothly to 83.5 GB RAM) | **~37.3 GB** (`fl2va` only) |
| **40GB / 48GB (CUDA < 13.0)** | `pruned_fp8_scaled` (19.52 GB) + `video_vae_fp16` (4.85 GB) | `--reserve-vram 2.0` | ~39.5 GB (`fl2va` only) |
| **A100 80GB / H100 (≥ 70 GB)** | `pruned_bf16` (37.46 GB) + `video_vae_fp16` (4.85 GB) | Full speed (no `--lowvram`) | ~57.5 GB (`fl2va` only) |
| **24 GB (L4 / 3090 / 4090)** | `pruned_int8_convrot` (`cu130+`) / `pruned_fp8_scaled` (`<13.0`) | `--lowvram` (context windows OFF by default for native `<= 362` frames / 15s) | ~37.3–39.5 GB (`fl2va` only) |
| **< 20 GB (e.g. T4 15 GB)** | `pruned_int8_convrot` (`cu130+`) / `pruned_fp8_scaled` (`<13.0`) | `--lowvram` + `MiniMaxH3ContextWindows` (sequential warm-up + `carry_frames=22`) | ~37.3–39.5 GB (`fl2va` only) |

> SageAttention (`--use-sage-attention`) is auto-enabled on Ampere+ (`sm_80+`) when `sageattention` is importable, and gracefully falls back to PyTorch native SDPA otherwise. You can always override manually via `--quant` / `--video-vae-quant` / `--text-encoder-quant` / `--context-windows`.
>
> `--context-windows {auto,on,off}` defaults to `auto` (disabled on `>= 20 GB` GPUs so native 15s / `<= 362`-frame `i2v`/`fl2v` clips sample in a single coherent pass without cross-window looping or ghosting). Pass `--context-windows on` only for very low VRAM (`< 20 GB`) or experimental long videos exceeding MiniMax H3's native 15s (`362` frames); when enabled, the runner configures `MiniMaxH3ContextWindows` with `sequential_steps = max(1, (steps * 2) // 3)`, `freenoise = False`, and `carry_frames = 22` to preserve temporal continuity across windows. (Note: `MiniMaxH3ImageToVideo` still embeds `first_frame` vision tokens into the shared `c_crossattn` conditioning, so single-pass sampling remains strongly preferred for `<= 362`-frame `i2v`/`fl2v` clips.)

### Exact `Comfy-Org/MiniMax-H3` Model Paths

| Role | Repo Path (`ComfyUI/models/<path>`) | Size | Trigger Condition |
| --- | --- | --- | --- |
| `fl2va_unet` | `diffusion_models/minimax_h3_fl2va_{quant}.safetensors` | 14.89–61.73 GB | Any pending `t2v` / `i2v` / `fl2v` / `mid_peak` |
| `ref2va_unet` | `diffusion_models/minimax_h3_ref2va_{quant}.safetensors` | 14.89–61.73 GB | **Only** if pending jobs include `r2v` |
| `text_encoder` | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 14.61 GB | Always (shared; override via `--text-encoder-quant`) |
| `video_vae` | `vae/minimax_h3_video_vae_fp16.safetensors` | 4.85 GB | Always (shared; override via `--video-vae-quant`) |
| `audio_vae` | `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.56 GB | Any pending `audio_mode="generate"` or `r2v` audio/video |
| `latent_upscaler` | `latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors` | 0.64 GB | **Only** if any pending job has `refine_upscale: true` |
| `lora:<name>` | `loras/<filename>` (from preset's Hugging Face repo) | 0.73–1.97 GB | **Only** if at least one pending job uses `--turbo` / manifest `turbo` |

### Turbo LoRA Acceleration (Optional, 4–8 Steps vs 25 Steps)

Turbo defaults to `off` (100% unchanged 25-step `res_multistep` behavior for existing `heroine_studio_h3_video_v1` manifests). Enable it via CLI (`--turbo <preset>`, optional `--steps <N>` to A/B test on an existing 25-step manifest without editing JSON), manifest `defaults`/per-job `turbo` (plus optional `sampler` / `lora_strength`), or Colab notebook params (`TURBO`, `STEPS` where `0` = manifest/preset default):

| Preset | `fl2va` (`t2v`/`i2v`/`fl2v`/`mid_peak`) | `ref2va` (`r2v`) | Steps / Sampler / Shift (`video`/`audio`) | Pruned-Safe? |
| --- | --- | --- | --- | --- |
| `lightx2v_4step` | `lightx2v/Minimax-h3-Turbo` `minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` (1.82 GiB) | `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` (1.82 GiB) | 4 / `euler` / `simple` · FL2V `6/3`, R2V `12/3` | Yes (0 `adaln` keys) |
| `lightx2v_8step` | `lightx2v/Minimax-h3-Turbo` `minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` (1.82 GiB) | `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` (1.82 GiB) | 8 / `euler` / `simple` · FL2V `6/3`, R2V `12/3` | Yes (0 `adaln` keys) |
| `lightx2v_8step_v10` | `Comfy-Org/MiniMax-H3` `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` (1.82 GiB) | `lightx2v/Minimax-h3-Turbo` `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` (1.82 GiB) | 8 / `euler` / `simple` · `12/3` | Yes (0 `adaln` keys) |
| `lightx2v_fusion_4step` | — | `lightx2v/Minimax-H3-Turbo-Fusion` `pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors` (0.76 GiB) | 4 / `euler` / `simple` · `12/3` | Yes (`diff_b` converted) |
| `lightx2v_fusion_8step` | — | `lightx2v/Minimax-H3-Turbo-Fusion` `pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors` (0.76 GiB) | 8 / `euler` / `simple` · `12/3` | Yes (`diff_b` converted) |
| `lightx2v_8step_v12_full` | `lightx2v/Minimax-h3-Turbo` `minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors` (1.97 GiB) | same file | 8 / `euler` / `simple` · `12/3` | **No** (153 unpruned `adaln` keys) |
| `larry_v4` | `larryvrh/MiniMax-H3-Turbo-Lora` `minimax_h3_turbo_v4_step600_ema.safetensors` (0.73 GiB) | — | 6 (4–8) / `euler` / `simple` · `12/3` | **No** (102 unpruned `adaln` keys) |

> **Quantization caveats with `LoraLoaderModelOnly`:** Comfy-Org's official MiniMax H3 workflow templates run stock `LoraLoaderModelOnly` directly on `pruned_int8_convrot` and `pruned_fp8_scaled`. Because stock weight patching merges LoRA deltas transiently into quantized weights (rather than runtime bypass), outputs can be slightly softer on `int8`/`fp8` than `bf16`—pass `--quant pruned_fp8_scaled` or `pruned_bf16` (80 GB) if you want to compare. Note also upstream ComfyUI Issue `#16731` (open, reported on AMD ROCm `qwen_image_2.1_int8_convrot` with `--cache-none`) regarding warm-server LoRA corruption. For `lightx2v_8step_v12_full` and `larry_v4`, unpruned `adaln_proj.linear` keys require `--quant int8_convrot` or `bf16` (the runner warns automatically on `pruned_*`).

---

## Quick Start

### 1. Local Preflight (`--dry-run`, no GPU required)

```bash
pip install -e ".[dev]"
python run_h3_jobs.py \
  --workspace "/path/to/heroine_studio" \
  --manifest "heroines/ballet/stages/stage21_night_spring_shrine/_flow_queues/stage21_videos.json" \
  --indices "1-5" \
  --skip-existing \
  --dry-run
```

### 2A. Google Colab · 100% Unattended Zero-Click Workflow (Recommended — No Drive Mount Popup)

Upload only the small JSON manifest + keyframes to `/content/job_workspace` via `colab upload`, run on A100 without touching Google Drive OAuth, pull back finished `.mp4` files via `colab download`, and then unassign the runtime:

```bash
# On Colab VM (e.g. via google-colab-cli):
git clone https://github.com/MaChenhao/colab-h3-runner.git /content/colab-h3-runner
bash /content/colab-h3-runner/scripts/colab_bootstrap.sh

python /content/colab-h3-runner/run_h3_jobs.py \
  --workspace "/content/job_workspace" \
  --manifest "heroines/ballet/stages/stage21_night_spring_shrine/_flow_queues/stage21_videos.json" \
  --indices "1-5" \
  --skip-existing \
  --summary-json "/content/job_workspace/_h3_summary.json"
# After `colab download` finishes pulling /content/job_workspace/.../videos/*.mp4, unassign the VM.
```

### 2B. Google Colab · Web Notebook (Google Drive Default + Live Progress + Auto-Unassign)

Open [notebooks/run_manifest.ipynb](notebooks/run_manifest.ipynb) in Google Colab (select **A100**):
- **Web defaults**: `WORKSPACE = "/content/drive/MyDrive/heroine_studio"`, `MOUNT_DRIVE = "auto"`, `TURBO = "off"`, `STEPS = 0`, `SUMMARY_JSON = ""`, and `AUTO_UNASSIGN = True`. Cell 3 omits `--turbo` when `TURBO == "off"` and omits `--steps` when `STEPS == 0` (preserving manifest settings), and does **not** pass `--auto-unassign` to the `run_h3_jobs.py` subprocess (which has no IPython kernel); instead, Cell 3's outer `try ... finally` executes `os.sync()`, sleeps 5s, and retries `google.colab.runtime.unassign()` up to 3 times when `AUTO_UNASSIGN=True` and `DRY_RUN=False`, even if the subprocess fails before starting.
- **CLI overrides preserved**: setting `H3_WORKSPACE=/content/job_workspace`, `H3_MOUNT_DRIVE=auto` (or `never`), and `H3_AUTO_UNASSIGN=false` switches the exact same notebook into zero-click local workspace mode for `google-colab-cli`.
- **Live cell streaming**: Cells 2 & 3 run subprocesses with `PYTHONUNBUFFERED=1` and line-by-line `subprocess.Popen` forwarding, so `git`, `colab_bootstrap.sh`, weight downloads, per-step sampling progress bars (`[█████░░░░░] 48% (12/25) | elapsed 1m12s | ETA 1m18s`), and stage timings (Video VAE, Audio VAE, ffmpeg stitch, atomic Drive write) stream directly into the Colab cell without needing a terminal.

Or run directly from a Colab shell with a mounted Drive workspace:

```bash
git clone https://github.com/MaChenhao/colab-h3-runner.git /content/colab-h3-runner
bash /content/colab-h3-runner/scripts/colab_bootstrap.sh

python /content/colab-h3-runner/run_h3_jobs.py \
  --workspace "/content/drive/MyDrive/heroine_studio" \
  --manifest "heroines/ballet/stages/stage21_night_spring_shrine/_flow_queues/stage21_videos.json" \
  --indices "1-5" \
  --skip-existing \
  --summary-json "/content/drive/MyDrive/heroine_studio/_h3_summary.json" \
  --model-cache-dir "/content/drive/MyDrive/_colab_cache/minimax_h3" \
  --auto-unassign
```

### 3. RunPod / Vast.ai (Linux CUDA Host)

```bash
git clone https://github.com/MaChenhao/colab-h3-runner.git /workspace/colab-h3-runner
COMFY_DIR=/workspace/ComfyUI bash /workspace/colab-h3-runner/scripts/colab_bootstrap.sh

python /workspace/colab-h3-runner/run_h3_jobs.py \
  --workspace "/workspace/heroine_studio" \
  --manifest "stages/stage21/_flow_queues/stage21_videos.json" \
  --comfy-dir "/workspace/ComfyUI" \
  --skip-existing
```

---

## Manifest Contract (`heroine_studio_h3_video_v1`)

All paths are POSIX relative paths under `--workspace`:

```json
{
  "schema": "heroine_studio_h3_video_v1",
  "stage": "ballet/stage21_night_spring_shrine",
  "defaults": {
    "mode": "fl2v",
    "width": 1280,
    "height": 704,
    "fps": 24,
    "frames": 124,
    "steps": 25,
    "cfg": 1.0,
    "audio_mode": "generate",
    "frame_fit": "strict_16_9",
    "refine_upscale": false,
    "out_dir": "heroines/ballet/stages/stage21_night_spring_shrine/videos"
  },
  "jobs": [
    {
      "tag": "v01_example",
      "mode": "mid_peak",
      "start_frame": null,
      "peak_frame": "heroines/ballet/stages/stage21_night_spring_shrine/video_keyframes/v01_peak_16x9.png",
      "end_frame": null,
      "pre_prompt": "Slow wind sweeps across shrine lanterns as the dancer leaps upward.",
      "post_prompt": "Ribbons drift gracefully as she lands on wet stone steps.",
      "pre_frames": 73,
      "post_frames": 73,
      "seed": 1001
    }
  ]
}
```

### Validation & Runtime Guarantees
- `tag`: unique across manifest, `[A-Za-z0-9_-]+`.
- Prompts: positive-only (`negative_prompt` is rejected; internal newlines are rejected).
- Geometry: `width` & `height` multiples of 32 (e.g. `864x480`, `1024x576`, `1280x704`, `1344x768` — note `720` is rejected because `720 % 32 == 16`, which crashes H3's 16× VAE + 2×2 DiT patchify on keyframes), each `<= 1344`, `width * height <= 1,032,192`.
- Temporal: `fps == 24`, frame counts (`frames`, `pre_frames`, `post_frames`) on `17k + 5` grid (`56, 73, 90, 107, 124, 141, 158...`; pass `--snap-frames` to auto-snap upward).
- `frame_fit`: `"strict_16_9"` (default, rejects aspect ratio outside `1.70–1.85` to prevent silent head/feet cropping), `"contain_blur"` (full image preserved with blurred margins), `"crop_center"` (explicit cover crop).
- Live observability: default logger flushes immediately (`flush=True`), prints a per-step progress bar with elapsed/ETA (including `Part 1`/`Part 2` for `mid_peak` and `Pass 1`/`Pass 2` for `refine_upscale`), and logs stage timings for prompt encoding, Video VAE decode, Audio VAE decode, MP4 save, ffmpeg stitch, and atomic destination write.
- Atomic writes: outputs render to `/tmp`, then atomically rename into `<workspace>/<out_dir>/<tag>.mp4`.
- Failures: single-job errors append JSON lines to `<manifest_dir>/_h3_video_failures.jsonl` without aborting remaining jobs.
- Exit codes: `0` (all succeeded/skipped), `1` (partial job failures), `2` (CLI / preflight / fatal environment error).
- `--auto-unassign`: for direct CLI runs on Colab, outermost `finally` executes `os.sync()`, waits 5s for Drive flush, and calls `google.colab.runtime.unassign()` (ignored on non-Colab hosts). In `notebooks/run_manifest.ipynb`, Cell 3 intentionally omits `--auto-unassign` from the subprocess command and performs `os.sync()` + up to 3 retries of `runtime.unassign()` directly in the notebook kernel's outer `try ... finally`.

---

## Offline Tests

```bash
pip install -e ".[dev]"
pytest -v
```
