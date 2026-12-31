#!/usr/bin/env python3
"""Top-level CLI entry point for colab-h3-runner."""

from __future__ import annotations

import sys

from colab_h3_runner.runner import run_batch

if __name__ == "__main__":
    sys.exit(run_batch())
