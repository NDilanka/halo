#!/usr/bin/env python3
"""Launch Halo environmental GRPO with the ``spacebench_dock`` environment registered."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_existing_pp = os.environ.get("PYTHONPATH", "")
if _REPO_ROOT not in _existing_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{_existing_pp}" if _existing_pp else _REPO_ROOT

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

import spacebench_dock.environment  # noqa: E402, F401  # registers "spacebench_dock"

if __name__ == "__main__":
    with_distributed_teardown(main)()
