"""Probe one H100 on Modal: report the container's Python version and the GPU that nvidia-smi sees.

Needs the optional ``modal`` extra and a configured Modal account. Run it with ``modal run modal_probe.py``.
"""

from __future__ import annotations

import subprocess
import sys

import modal

app = modal.App("spacebench-gpu-probe")
image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, gpu="H100", timeout=120)
def probe_h100() -> dict[str, str]:
    """Return the Python version and the GPU name, memory and driver from nvidia-smi."""
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
        capture_output=True,
        text=True,
        check=True,
    )
    return {"python": sys.version.split()[0], "gpu": query.stdout.strip()}


@app.local_entrypoint()
def main() -> None:
    """Run the probe once and print a pass or fail verdict."""
    report = probe_h100.remote()
    if "H100" not in report["gpu"]:
        raise SystemExit(f"FAIL: expected an H100, got {report['gpu']!r}")
    print(f"PASS: python {report['python']}, gpu {report['gpu']!r}")
