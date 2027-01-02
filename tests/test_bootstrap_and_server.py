"""Tests for scripts/colab_bootstrap.sh filtering/installer logic and headless ComfyUIServer."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from colab_h3_runner.comfy_server import ComfyUIServer
from colab_h3_runner.gpu_profile import build_gpu_profile

REPO_ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAP_SCRIPT = REPO_ROOT / "scripts" / "colab_bootstrap.sh"

# Realistic snapshot of Comfy-Org/ComfyUI master requirements.txt plus edge cases.
SAMPLE_COMFY_REQUIREMENTS = """\
comfyui-frontend-package==1.62.4
comfyui-workflow-templates==0.11.145
comfyui-workflow-templates-core==0.3.433
comfyui-workflow-templates-media-video==0.3.101
comfyui_embedded_docs==0.5.21
ComfyUI-Workflow-Templates[all]==0.11.145
torch
torchsde
torchvision>=0.20.0
torchaudio
numpy>=1.25.0
einops
transformers>=4.50.3
tokenizers>=0.22.2
sentencepiece
safetensors>=0.4.2
aiohttp>=3.11.8
yarl>=1.18.0
pyyaml
Pillow>=10.1.0
scipy
tqdm
psutil
alembic
SQLAlchemy>=2.0.0
filelock
av>=17.1.0
comfy-aimdo==0.6.2
comfy-kitchen==0.2.45
requests
simpleeval>=1.0.0
blake3

#non essential dependencies:
kornia>=0.7.1
spandrel
pydantic~=2.0
pydantic-settings~=2.0
PyOpenGL>=3.1.8
comfy-angle
"""

CORE_DEPS_THAT_MUST_REMAIN = [
    "comfy-aimdo==0.6.2",
    "comfy-kitchen==0.2.45",
    "comfy-angle",
    "torchsde",
    "av>=17.1.0",
    "kornia>=0.7.1",
    "spandrel",
    "aiohttp>=3.11.8",
    "alembic",
    "pydantic-settings~=2.0",
    "simpleeval>=1.0.0",
    "blake3",
    "numpy>=1.25.0",
    "einops",
    "transformers>=4.50.3",
    "tokenizers>=0.22.2",
    "sentencepiece",
    "safetensors>=0.4.2",
    "yarl>=1.18.0",
    "pyyaml",
    "Pillow>=10.1.0",
    "scipy",
    "tqdm",
    "psutil",
    "SQLAlchemy>=2.0.0",
    "filelock",
    "requests",
    "pydantic~=2.0",
    "PyOpenGL>=3.1.8",
]

UI_PACKAGES_TO_STRIP = [
    "comfyui-frontend-package==1.62.4",
    "comfyui-workflow-templates==0.11.145",
    "comfyui-workflow-templates-core==0.3.433",
    "comfyui-workflow-templates-media-video==0.3.101",
    "comfyui_embedded_docs==0.5.21",
    "ComfyUI-Workflow-Templates[all]==0.11.145",
]

TORCH_PACKAGES_TO_STRIP = [
    "torch",
    "torchvision>=0.20.0",
    "torchaudio",
]


def _find_bash() -> str:
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(candidate).is_file():
                return candidate
    bash = shutil.which("bash")
    if bash and "WindowsApps" not in bash:
        return bash
    pytest.skip("bash executable (Git Bash on Windows) not available")


def _to_bash_path(path: Path) -> str:
    p = str(path.resolve())
    if os.name == "nt" and len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return f"/{drive}{rest}"
    return p.replace("\\", "/")


def _run_filter(
    tmp_path: Path,
    content: str,
    *,
    strip_torch: int,
    strip_ui: int,
) -> list[str]:
    bash = _find_bash()
    src = tmp_path / "requirements.txt"
    dst = tmp_path / "filtered.txt"
    src.write_text(content, encoding="utf-8")
    proc = subprocess.run(
        [
            bash,
            "-c",
            'set -euo pipefail; source "$1"; filter_comfy_requirements "$2" "$3" "$4" "$5"',
            "_",
            _to_bash_path(BOOTSTRAP_SCRIPT),
            _to_bash_path(src),
            _to_bash_path(dst),
            str(strip_torch),
            str(strip_ui),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    return [line.strip() for line in dst.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_bootstrap_script_syntax_valid() -> None:
    bash = _find_bash()
    proc = subprocess.run(
        [bash, "-n", _to_bash_path(BOOTSTRAP_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_filter_strips_torch_and_ui_packages_while_keeping_core_deps(tmp_path: Path) -> None:
    lines = _run_filter(tmp_path, SAMPLE_COMFY_REQUIREMENTS, strip_torch=1, strip_ui=1)
    for dep in CORE_DEPS_THAT_MUST_REMAIN:
        assert dep in lines, f"core dependency was mistakenly filtered out: {dep}"
    for ui_pkg in UI_PACKAGES_TO_STRIP:
        assert ui_pkg not in lines, f"UI package should be filtered out: {ui_pkg}"
    for torch_pkg in TORCH_PACKAGES_TO_STRIP:
        assert torch_pkg not in lines, f"torch package should be filtered out: {torch_pkg}"


def test_filter_keeps_ui_packages_when_strip_ui_is_disabled(tmp_path: Path) -> None:
    lines = _run_filter(tmp_path, SAMPLE_COMFY_REQUIREMENTS, strip_torch=1, strip_ui=0)
    for ui_pkg in UI_PACKAGES_TO_STRIP:
        assert ui_pkg in lines
    for torch_pkg in TORCH_PACKAGES_TO_STRIP:
        assert torch_pkg not in lines
    for dep in CORE_DEPS_THAT_MUST_REMAIN:
        assert dep in lines


def test_filter_strips_ui_packages_even_without_preinstalled_torch(tmp_path: Path) -> None:
    lines = _run_filter(tmp_path, SAMPLE_COMFY_REQUIREMENTS, strip_torch=0, strip_ui=1)
    for ui_pkg in UI_PACKAGES_TO_STRIP:
        assert ui_pkg not in lines
    for torch_pkg in TORCH_PACKAGES_TO_STRIP:
        assert torch_pkg in lines
    for dep in CORE_DEPS_THAT_MUST_REMAIN:
        assert dep in lines


def test_filter_passthrough_keeps_everything_when_both_disabled(tmp_path: Path) -> None:
    lines = _run_filter(tmp_path, SAMPLE_COMFY_REQUIREMENTS, strip_torch=0, strip_ui=0)
    for pkg in UI_PACKAGES_TO_STRIP + TORCH_PACKAGES_TO_STRIP + CORE_DEPS_THAT_MUST_REMAIN:
        assert pkg in lines


def test_filter_handles_all_filtered_file_without_failing(tmp_path: Path) -> None:
    lines = _run_filter(
        tmp_path,
        "torch\ncomfyui-frontend-package==1.62.4\ncomfyui-workflow-templates==0.11.145\n",
        strip_torch=1,
        strip_ui=1,
    )
    assert lines == []


def test_py_install_prefers_uv_no_cache_and_falls_back_to_pip_no_cache_dir(tmp_path: Path) -> None:
    bash = _find_bash()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    fake_uv = bin_dir / "uv"
    fake_uv.write_text("#!/bin/sh\necho \"UV:$*\"\n", encoding="utf-8")
    fake_uv.chmod(0o755)

    fake_py = bin_dir / "python3"
    fake_py.write_text("#!/bin/sh\necho \"PY:$*\"\n", encoding="utf-8")
    fake_py.chmod(0o755)

    bash_script = _to_bash_path(BOOTSTRAP_SCRIPT)
    bash_bin = _to_bash_path(bin_dir)

    # 1. uv present, no VIRTUAL_ENV -> uses `uv pip install -q --system --no-cache`
    p_uv_sys = subprocess.run(
        [
            bash,
            "-c",
            f'set -euo pipefail; unset VIRTUAL_ENV; export PATH="{bash_bin}:$PATH"; source "{bash_script}"; py_install -r reqs.txt',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_uv_sys.returncode == 0, p_uv_sys.stderr
    assert p_uv_sys.stdout.strip() == "UV:pip install -q --system --no-cache -r reqs.txt"

    # 2. uv present, VIRTUAL_ENV set -> omits --system
    p_uv_venv = subprocess.run(
        [
            bash,
            "-c",
            f'set -euo pipefail; export VIRTUAL_ENV="/tmp/venv"; export PATH="{bash_bin}:$PATH"; source "{bash_script}"; py_install pkg',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_uv_venv.returncode == 0, p_uv_venv.stderr
    assert p_uv_venv.stdout.strip() == "UV:pip install -q --no-cache pkg"

    # 3. uv absent -> falls back to `python3 -m pip install -q --no-cache-dir`
    fake_uv.unlink()
    p_pip = subprocess.run(
        [
            bash,
            "-c",
            f'set -euo pipefail; export PATH="{bash_bin}"; source "{bash_script}"; py_install --only-binary=:all: sageattention',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pip.returncode == 0, p_pip.stderr
    assert p_pip.stdout.strip() == "PY:-m pip install -q --no-cache-dir --only-binary=:all: sageattention"


def test_bootstrap_script_contains_no_bare_pip_install() -> None:
    text = BOOTSTRAP_SCRIPT.read_text(encoding="utf-8")
    assert "INSTALL_COMFY_UI_PACKAGES" in text
    assert "comfy_extras/nodes_minimax_h3.py" in text
    assert "models/loras" in text
    assert "sageattention" in text
    assert "--no-cache-dir" in text
    assert "--no-cache" in text
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "pip install" in stripped and "py_install" not in stripped:
            assert ("--no-cache-dir" in stripped) or ("--no-cache" in stripped), (
                f"Found uncached pip install line: {stripped}"
            )


def test_bootstrap_script_exits_cleanly_and_cleans_up_filtered_reqs(tmp_path: Path) -> None:
    bash = _find_bash()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / ".git").mkdir(parents=True)
    (comfy_dir / "comfy_extras").mkdir(parents=True)
    (comfy_dir / "comfy_extras" / "nodes_minimax_h3.py").write_text("# stub\n", encoding="utf-8")
    (comfy_dir / "requirements.txt").write_text(SAMPLE_COMFY_REQUIREMENTS, encoding="utf-8")
    runner_dir = tmp_path / "runner"
    runner_dir.mkdir()

    req_path_log = tmp_path / "filtered_req_path.txt"
    bash_req_log = _to_bash_path(req_path_log)

    def write_stub(name: str, body: str) -> None:
        stub = bin_dir / name
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)

    write_stub("ffmpeg", 'echo "ffmpeg version stub"')
    write_stub("nvidia-smi", 'echo "NVIDIA L4, 23034 MiB, 550.0, 8.9"')
    write_stub("git", "exit 0")
    write_stub("python3", "exit 0")
    write_stub(
        "uv",
        "\n".join(
            [
                'while [ "$#" -gt 0 ]; do',
                '  if [ "$1" = "-r" ] && [ "$#" -ge 2 ]; then',
                '    test -f "$2" || exit 97',
                f'    printf "%s" "$2" > "{bash_req_log}"',
                "    shift 2",
                "    continue",
                "  fi",
                "  shift",
                "done",
                "exit 0",
            ]
        ),
    )

    bash_bin = _to_bash_path(bin_dir)
    bash_script = _to_bash_path(BOOTSTRAP_SCRIPT)
    bash_comfy = _to_bash_path(comfy_dir)
    bash_runner = _to_bash_path(runner_dir)

    proc = subprocess.run(
        [
            bash,
            "-c",
            (
                'export PATH="$1:$PATH"; '
                'export COMFY_DIR="$2" RUNNER_DIR="$3" INSTALL_SAGE_ATTENTION=0; '
                'exec bash "$4"'
            ),
            "_",
            bash_bin,
            bash_comfy,
            bash_runner,
            bash_script,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "unbound variable" not in proc.stderr
    assert "[bootstrap] ready!" in proc.stdout

    captured_path = req_path_log.read_text(encoding="utf-8").strip()
    assert captured_path.startswith("/tmp/comfy_reqs_filtered.")
    check_removed = subprocess.run(
        [bash, "-c", 'test ! -e "$1"', "_", captured_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_removed.returncode == 0, f"Filtered requirements temp file was not removed: {captured_path}"


def test_comfy_server_passes_empty_front_end_root_by_default_and_creates_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("# stub\n", encoding="utf-8")

    profile = build_gpu_profile("NVIDIA L4", 23034, "8.9", torch_cuda_version="13.0", sage_attention=False)
    server = ComfyUIServer(comfy_dir, gpu_profile=profile)

    cmd = server.build_command()
    expected_root = comfy_dir / "web_headless"
    assert "--front-end-root" in cmd
    idx = cmd.index("--front-end-root")
    assert cmd[idx + 1] == str(expected_root)
    assert "--listen" in cmd and "--port" in cmd
    assert "--disable-auto-launch" in cmd and "--disable-metadata" in cmd
    assert "--lowvram" in cmd

    # start() must create the empty web_headless directory before spawning main.py
    assert not expected_root.exists()
    popen_calls: list[list[str]] = []

    def fake_popen(spawn_cmd, **_kw):
        assert expected_root.is_dir()
        assert list(expected_root.iterdir()) == []
        popen_calls.append(list(spawn_cmd))
        return MagicMock()

    monkeypatch.setattr(server, "is_running_healthy", lambda: False)
    monkeypatch.setattr(server, "wait_ready", lambda log=print: None)
    monkeypatch.setattr("colab_h3_runner.comfy_server.subprocess.Popen", fake_popen)

    server.start(log=lambda _: None)
    assert len(popen_calls) == 1
    assert "--front-end-root" in popen_calls[0]


@pytest.mark.parametrize(
    "extra_args",
    [
        ("--front-end-root", "/custom/web"),
        ("--front-end-root=/custom/web",),
    ],
)
def test_comfy_server_respects_custom_front_end_root_in_extra_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_args: tuple[str, ...]
) -> None:
    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("# stub\n", encoding="utf-8")

    server = ComfyUIServer(comfy_dir, extra_args=extra_args)
    cmd = server.build_command()

    front_end_flags = [a for a in cmd if a == "--front-end-root" or a.startswith("--front-end-root=")]
    assert len(front_end_flags) == 1
    assert str(comfy_dir / "web_headless") not in cmd

    monkeypatch.setattr(server, "is_running_healthy", lambda: False)
    monkeypatch.setattr(server, "wait_ready", lambda log=print: None)
    monkeypatch.setattr("colab_h3_runner.comfy_server.subprocess.Popen", lambda *_a, **_kw: MagicMock())

    server.start(log=lambda _: None)
    assert not (comfy_dir / "web_headless").exists()
