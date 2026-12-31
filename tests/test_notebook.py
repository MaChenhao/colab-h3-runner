"""Tests for notebooks/run_manifest.ipynb structure, defaults, streaming output, and auto-unassign safety net."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

NOTEBOOK_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "run_manifest.ipynb"


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_source(nb: dict, index: int) -> str:
    return "".join(nb["cells"][index]["source"])


def test_notebook_valid_json_structure() -> None:
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert [c["cell_type"] for c in nb["cells"][1:]] == ["code", "code", "code"]


def test_notebook_cell1_defaults_point_to_drive_and_auto_unassign(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "H3_WORKSPACE",
        "H3_MANIFEST",
        "H3_INDICES",
        "H3_QUANT",
        "H3_VIDEO_VAE_QUANT",
        "H3_MODEL_CACHE_DIR",
        "H3_SUMMARY_JSON",
        "H3_MOUNT_DRIVE",
        "H3_DRY_RUN",
        "H3_AUTO_UNASSIGN",
    ):
        monkeypatch.delenv(var, raising=False)

    nb = _load_notebook()
    ns: dict = {}
    exec(_cell_source(nb, 1), ns)

    assert ns["WORKSPACE"] == "/content/drive/MyDrive/heroine_studio"
    assert ns["MOUNT_DRIVE"] == "auto"
    assert ns["SUMMARY_JSON"] == ""
    assert ns["AUTO_UNASSIGN"] is True
    assert ns["DRY_RUN"] is False


def test_notebook_cell1_preserves_cli_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_WORKSPACE", "/content/job_workspace")
    monkeypatch.setenv("H3_MOUNT_DRIVE", "never")
    monkeypatch.setenv("H3_SUMMARY_JSON", "/content/job_workspace/_h3_last_summary.json")
    monkeypatch.setenv("H3_AUTO_UNASSIGN", "false")
    monkeypatch.setenv("H3_DRY_RUN", "true")
    monkeypatch.setenv("H3_INDICES", "1-3")

    nb = _load_notebook()
    ns: dict = {}
    exec(_cell_source(nb, 1), ns)

    assert ns["WORKSPACE"] == "/content/job_workspace"
    assert ns["MOUNT_DRIVE"] == "never"
    assert ns["SUMMARY_JSON"] == "/content/job_workspace/_h3_last_summary.json"
    assert ns["AUTO_UNASSIGN"] is False
    assert ns["DRY_RUN"] is True
    assert ns["INDICES"] == "1-3"


def test_notebook_cell2_uses_streaming_popen_and_unbuffered_env() -> None:
    nb = _load_notebook()
    src = _cell_source(nb, 2)
    assert "subprocess.Popen" in src
    assert "subprocess.PIPE" in src
    assert "subprocess.STDOUT" in src
    assert "PYTHONUNBUFFERED" in src
    assert "flush=True" in src
    assert "subprocess.run(" not in src


def test_notebook_cell3_uses_streaming_popen_and_outer_unassign_finally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nb = _load_notebook()
    src = _cell_source(nb, 3)

    assert "subprocess.Popen" in src
    assert "subprocess.PIPE" in src
    assert "subprocess.STDOUT" in src
    assert "PYTHONUNBUFFERED" in src
    assert "flush=True" in src
    assert "subprocess.run(" not in src
    assert "finally:" in src
    assert "runtime.unassign()" in src

    # Behavioral check: if subprocess launch crashes before run_h3_jobs.py runs,
    # Cell 3's outer finally must still sync + sleep(5) + unassign() when AUTO_UNASSIGN=True and DRY_RUN=False.
    events: list[str] = []

    fake_runtime = types.SimpleNamespace(unassign=lambda: events.append("unassign"))
    fake_colab = types.SimpleNamespace(runtime=fake_runtime)
    fake_google = types.SimpleNamespace(colab=fake_colab)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)

    import os as real_os
    import subprocess as real_subprocess
    import time as real_time

    monkeypatch.setattr(real_os, "sync", lambda: events.append("sync"), raising=False)
    monkeypatch.setattr(real_time, "sleep", lambda s: events.append(f"sleep:{int(s)}"))

    def failing_popen(*_a, **_kw):
        raise RuntimeError("boom before child started")

    monkeypatch.setattr(real_subprocess, "Popen", failing_popen)

    base_ns = {
        "WORKSPACE": "/content/drive/MyDrive/heroine_studio",
        "MANIFEST": "_flow_queues/stage21_videos.json",
        "INDICES": "",
        "SKIP_EXISTING": True,
        "SNAP_FRAMES": False,
        "KEEP_PARTS": False,
        "QUANT": "auto",
        "VIDEO_VAE_QUANT": "auto",
        "MODEL_CACHE_DIR": "",
        "SUMMARY_JSON": "",
        "DRY_RUN": False,
        "AUTO_UNASSIGN": True,
    }
    with pytest.raises(RuntimeError, match="boom before child started"):
        exec(src, dict(base_ns))
    assert events == ["sync", "sleep:5", "unassign"]

    # When DRY_RUN=True, outer finally must NOT unassign even if AUTO_UNASSIGN=True
    events.clear()
    dry_ns = dict(base_ns, DRY_RUN=True, AUTO_UNASSIGN=True)
    with pytest.raises(RuntimeError, match="boom before child started"):
        exec(src, dry_ns)
    assert events == []

    # When AUTO_UNASSIGN=False, outer finally must NOT unassign
    events.clear()
    no_unassign_ns = dict(base_ns, DRY_RUN=False, AUTO_UNASSIGN=False)
    with pytest.raises(RuntimeError, match="boom before child started"):
        exec(src, no_unassign_ns)
    assert events == []
