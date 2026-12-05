"""Submit SpaceBench Dock probe and evaluation jobs to Hugging Face Jobs.

Jobs are submitted with the ``hf`` CLI (``hf jobs run``), which uploads the local ``-v`` sources and attaches the
network group. A submission needs ``huggingface_hub>=1.8.0``, ``hf auth login`` and a plan that allows Jobs.
``--dry-run`` prints the job specs as JSON and needs none of them.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PYTHON_IMAGE = "python:3.12-slim"
PROBE_MODES = ("cpu-auth", "cpu-disk", "gpu-smoke")
SUITES = ("stage-a", "stage-b", "custom")
CODE_MOUNT = "/code"
STAGING_DIR = "/tmp/sb"
RUN_ROOT = "/tmp/runs"
SERVER_ALIAS = "vllm"
SERVER_PORT = 8000
SERVER_MAX_MODEL_LEN = 8192
HEALTH_POLLS = 120
HEALTH_POLL_SECONDS = 5
HF_TOKEN = "HF_TOKEN"
EVAL_KEY = "EVAL_API_KEY"
JOB_NAME_PREFIX = "halo-eval-"
OUTPUT_ROOT = "/tmp/outputs"
SFT_JOB_NAME_PREFIX = "halo-sft-"
JOB_NAME_PREFIXES = (JOB_NAME_PREFIX, SFT_JOB_NAME_PREFIX)
DEFAULT_SFT_CONFIG = "configs/sft_qwen3_4b_lora.yaml"
SFT_PROBE_MAX_STEPS = 20
SFT_PROBE_TIMEOUT = "20m"
DEFAULT_SFT_TIMEOUT_BUFFER_MINUTES = 60
CHECKPOINT_PREFIX = "checkpoint-"
CHECKPOINT_READY_MARKER = "trainer_state.json"
DEFAULT_WATCH_POLL_SECONDS = 30.0
DEFAULT_WATCH_SETTLE_SECONDS = 5.0
WATCHER_STOP_FILE = "/tmp/sft_ckpt_watcher.stop"
WATCHER_LOG_FILE = "/tmp/sft_ckpt_watcher.log"
DURATION_PATTERN = re.compile(r"^(\d+)([smhd])$")
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
JOB_ID_PATTERN = re.compile(r"\b[0-9a-f]{24}\b")

AUTH_CHECK = """import json, os, urllib.request
request = urllib.request.Request(
    "https://huggingface.co/api/whoami-v2",
    headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
)
with urllib.request.urlopen(request, timeout=30) as response:
    print("hf user:", json.load(response)["name"])
"""

BASELINE_CHECK = """from spacebench_dock.scoring import run_baseline_suite
records = run_baseline_suite([(1, 2000)], teacher="classical", encoding="ladder16", threads=1)
assert records[0].turns_taken > 0, records[0]
print("baseline flight:", records[0])
"""

SMOKE_CHECK = """import torch
import halo
assert torch.cuda.is_available(), "CUDA is unavailable"
print("gpu:", torch.cuda.get_device_name(0), "halo:", halo.__name__)
""" + BASELINE_CHECK


TRANSPORTS = ("expose", "network-group")


@dataclass
class JobSpec:
    """One detached ``hf jobs run`` submission; secrets are passed by name and read from the environment."""

    name: str
    flavor: str
    timeout: str
    image: str
    command: list[str]
    secret_names: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    volumes: list[str] = field(default_factory=list)
    expose_ports: list[int] = field(default_factory=list)
    network_group: str | None = None
    network_alias: str | None = None


@dataclass(frozen=True)
class Arm:
    """One evaluate_docking run of a suite; its outputs land under the run directory."""

    name: str
    encoding: str
    system_instruction: str
    split_preset: str
    seed_count: int
    max_turns: int
    max_tokens: int
    seed: int | None = None


def job_argv(spec: JobSpec) -> list[str]:
    """Return the argv that submits ``spec`` detached; secret values never appear in it."""
    argv = ["hf", "jobs", "run", "--detach", "--name", spec.name, "--flavor", spec.flavor, "--timeout", spec.timeout]
    for port in spec.expose_ports:
        argv += ["--expose", str(port)]
    if spec.network_group is not None:
        argv += ["--network-group", spec.network_group]
    if spec.network_alias is not None:
        argv += ["--network-alias", spec.network_alias]
    for name in spec.secret_names:
        argv += ["--secrets", name]
    for key, value in spec.env.items():
        argv += ["-e", f"{key}={value}"]
    for volume in spec.volumes:
        argv += ["-v", volume]
    return [*argv, spec.image, "--", *spec.command]


def _hf(argv: list[str], env: dict[str, str] | None = None) -> str:
    """Run an ``hf`` command and return its stdout; exit with its error output on failure."""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    except FileNotFoundError as exc:
        raise SystemExit("hf CLI not found: install huggingface_hub>=1.8.0") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise SystemExit(f"`{' '.join(argv[:3])}` exited {proc.returncode}: {detail}")
    return proc.stdout


def submit(spec: JobSpec, env: dict[str, str] | None = None) -> str:
    """Submit ``spec`` detached and return the job id the CLI prints."""
    stdout = _hf(job_argv(spec), env)
    match = JOB_ID_PATTERN.search(stdout)
    if match is None:
        raise SystemExit(f"no job id in the output for {spec.name}: {stdout.strip()!r}")
    return match.group(0)


def _cancel(job_id: str) -> None:
    """Cancel ``job_id``, reporting a failure rather than masking the run's own result."""
    try:
        _hf(["hf", "jobs", "cancel", job_id])
    except SystemExit as exc:
        print(f"warning: could not cancel job {job_id}: {exc}", file=sys.stderr)


def _job_stage(job_id: str) -> str | None:
    """Return the uppercase HF Jobs stage string, or None if unavailable."""
    try:
        info = _hub().HfApi().inspect_job(job_id=job_id)
        stage = getattr(getattr(info, "status", None), "stage", None)
        return str(stage).upper() if stage is not None else None
    except (SystemExit, OSError, ValueError, RuntimeError):
        return None


def _wait_and_log(job_id: str) -> None:
    """Wait for ``job_id`` to finish (surviving transient SSE disconnects), then print its logs."""
    terminal = {"COMPLETED", "ERROR", "CANCELED", "FAILED"}
    try:
        while True:
            try:
                _hf(["hf", "jobs", "wait", job_id])
            except SystemExit:
                stage = _job_stage(job_id)
                if stage is not None and stage not in terminal:
                    print(f"wait stream interrupted while job {job_id} is {stage}; reattaching...", flush=True)
                    time.sleep(30)
                    continue
                raise
            stage = _job_stage(job_id)
            if stage is None or stage in terminal:
                if stage in {"ERROR", "CANCELED", "FAILED"}:
                    raise SystemExit(f"job {job_id} ended with stage {stage}")
                break
            time.sleep(30)
    finally:
        _print_logs(job_id)


def _print_logs(job_id: str) -> None:
    """Print the logs of ``job_id``, warning rather than masking the wait's own result."""
    try:
        print(_hf(["hf", "jobs", "logs", job_id]), end="")
    except SystemExit as exc:
        print(f"warning: could not read logs for job {job_id}: {exc}", file=sys.stderr)


def _hub() -> Any:
    """Import huggingface_hub, which only publishing needs."""
    try:
        return importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise SystemExit("publish needs huggingface_hub>=1.8.0: pip install 'huggingface_hub>=1.8.0'") from exc


def publish(folder: Path, repo: str, path_in_repo: str, repo_type: str) -> None:
    """Upload ``folder`` under ``path_in_repo`` and check each file's size on the Hub."""
    clean_path = path_in_repo.strip("/")
    api = _hub().HfApi()
    api.upload_folder(repo_id=repo, repo_type=repo_type, folder_path=str(folder), path_in_repo=clean_path or None)
    local = {path.relative_to(folder).as_posix(): path.stat().st_size for path in folder.rglob("*") if path.is_file()}
    prefix = f"{clean_path}/" if clean_path else ""
    listing = api.list_repo_tree(
        repo_id=repo, repo_type=repo_type, path_in_repo=clean_path or None, recursive=True
    )
    remote = {item.path.removeprefix(prefix): item.size for item in listing if getattr(item, "size", None) is not None}
    unverified = sorted(name for name, size in local.items() if remote.get(name) != size)
    if unverified:
        raise SystemExit(
            f"publish to {repo}:{path_in_repo} left {len(unverified)} file(s) unverified: {unverified[:5]}"
        )
    print(f"published {len(local)} file(s) to {repo}:{path_in_repo}", flush=True)


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    """Order ``checkpoint-<step>`` directories numerically by step, then lexicographically."""
    suffix = path.name.removeprefix(CHECKPOINT_PREFIX)
    if suffix.isdigit():
        return (0, int(suffix), path.name)
    return (1, 0, path.name)


def _dir_snapshot(folder: Path) -> tuple[tuple[str, int, int], ...] | None:
    """Return a sorted ``(relpath, size, mtime_ns)`` snapshot, or None if files disappear mid-scan."""
    entries: list[tuple[str, int, int]] = []
    try:
        for path in folder.rglob("*"):
            if path.is_file():
                st = path.stat()
                entries.append((path.relative_to(folder).as_posix(), st.st_size, st.st_mtime_ns))
    except FileNotFoundError:
        return None
    entries.sort()
    return tuple(entries)


def watch_checkpoints(
    output_dir: Path,
    repo: str,
    path_in_repo: str,
    repo_type: str,
    *,
    poll_seconds: float = DEFAULT_WATCH_POLL_SECONDS,
    settle_seconds: float = DEFAULT_WATCH_SETTLE_SECONDS,
    stop_file: Path | None = None,
) -> list[str]:
    """Poll ``output_dir`` for completed ``checkpoint-*`` folders and upload+verify each via ``publish``."""
    clean_path = path_in_repo.strip("/")
    uploaded: set[str] = set()
    pending_snap: dict[str, tuple[tuple[str, int, int], ...]] = {}
    pending_since: dict[str, float] = {}

    def _scan_once() -> None:
        if not output_dir.is_dir():
            return
        candidates = sorted(
            (p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith(CHECKPOINT_PREFIX)),
            key=_checkpoint_sort_key,
        )
        now = time.monotonic()
        for ckpt in candidates:
            if ckpt.name in uploaded:
                continue
            if not (ckpt / CHECKPOINT_READY_MARKER).is_file():
                continue
            snap = _dir_snapshot(ckpt)
            if not snap:
                continue
            if pending_snap.get(ckpt.name) != snap:
                pending_snap[ckpt.name] = snap
                pending_since[ckpt.name] = now
                if settle_seconds > 0:
                    continue
            if now - pending_since[ckpt.name] < settle_seconds:
                continue
            snap2 = _dir_snapshot(ckpt)
            if snap2 != snap:
                pending_snap[ckpt.name] = snap2 or ()
                pending_since[ckpt.name] = time.monotonic()
                continue
            dest = f"{clean_path}/{ckpt.name}" if clean_path else ckpt.name
            try:
                publish(ckpt, repo, dest, repo_type)
            except (SystemExit, OSError, RuntimeError) as exc:
                print(
                    f"[ckpt-watcher] warning: upload failed for {ckpt.name} ({exc}); will retry",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            uploaded.add(ckpt.name)
            pending_snap.pop(ckpt.name, None)
            pending_since.pop(ckpt.name, None)
            print(f"[ckpt-watcher] verified upload {ckpt.name} -> {repo}:{dest}", flush=True)

    while True:
        _scan_once()
        if stop_file is not None and stop_file.exists():
            if pending_snap and settle_seconds > 0:
                time.sleep(settle_seconds)
                _scan_once()
            break
        sleep_until = time.monotonic() + max(0.05, poll_seconds)
        while time.monotonic() < sleep_until:
            if stop_file is not None and stop_file.exists():
                break
            time.sleep(min(0.5, max(0.0, sleep_until - time.monotonic())))
    return sorted(uploaded)


def _parse_duration_seconds(spec: str) -> int:
    """Parse an HF Jobs duration string (e.g. '20m', '8h') into positive seconds."""
    match = DURATION_PATTERN.fullmatch(spec.strip())
    if match is None:
        raise SystemExit(f"invalid timeout {spec!r}: expected positive integer with unit s, m, h or d (e.g. '7h', '450m')")
    value = int(match.group(1))
    if value <= 0:
        raise SystemExit(f"timeout must be > 0, got {spec!r}")
    return value * _DURATION_UNITS[match.group(2)]


def _format_timeout_minutes(total_minutes: int) -> str:
    """Format a positive minute count as 'Nh' when exact hours, else 'Nm'."""
    if total_minutes <= 0:
        raise SystemExit(f"computed timeout must be > 0 minutes, got {total_minutes}")
    if total_minutes % 60 == 0:
        return f"{total_minutes // 60}h"
    return f"{total_minutes}m"


def resolve_sft_timeout(args: argparse.Namespace) -> str:
    """Compute an explicit HF Jobs timeout (projected wall time + buffer), never silently defaulting to 4h."""
    buffer_minutes = int(getattr(args, "timeout_buffer_minutes", DEFAULT_SFT_TIMEOUT_BUFFER_MINUTES))
    if buffer_minutes < 0:
        raise SystemExit(f"--timeout_buffer_minutes must be >= 0, got {buffer_minutes}")

    projected_hours = getattr(args, "projected_hours", None)
    sec_per_step = getattr(args, "sec_per_step", None)
    max_steps = getattr(args, "max_steps", None)

    projected_minutes: int | None = None
    if projected_hours is not None:
        if projected_hours <= 0:
            raise SystemExit(f"--projected_hours must be > 0, got {projected_hours}")
        projected_minutes = math.ceil(projected_hours * 60.0)
    elif sec_per_step is not None:
        if sec_per_step <= 0:
            raise SystemExit(f"--sec_per_step must be > 0, got {sec_per_step}")
        if max_steps is None or max_steps <= 0:
            raise SystemExit("--sec_per_step requires positive --max_steps to calculate projected wall time")
        projected_minutes = math.ceil((max_steps * sec_per_step) / 60.0)

    if args.timeout is not None:
        explicit_seconds = _parse_duration_seconds(args.timeout)
        if projected_minutes is not None:
            needed_minutes = projected_minutes + buffer_minutes
            if explicit_seconds < needed_minutes * 60:
                raise SystemExit(
                    f"--timeout {args.timeout!r} is shorter than projected wall time + {buffer_minutes}m buffer "
                    f"({_format_timeout_minutes(needed_minutes)})"
                )
        return args.timeout.strip()

    if args.probe:
        return SFT_PROBE_TIMEOUT

    if projected_minutes is not None:
        return _format_timeout_minutes(projected_minutes + buffer_minutes)

    raise SystemExit(
        "non-probe SFT runs require explicit --timeout, --projected_hours, or (--max_steps and --sec_per_step) "
        "so long runs never silently fall back to a 4h timeout"
    )


def _py(code: str) -> str:
    """Return a shell command that runs ``code`` with the image's python."""
    return "python -c " + shlex.quote(code)


def stage_lines() -> list[str]:
    """Return shell lines that stage the mounted code and check the library against BUILD_INFO.txt."""
    return [
        f"rm -rf {STAGING_DIR} && mkdir -p {STAGING_DIR}/spacebench_dock",
        f"cp -r {CODE_MOUNT}/. {STAGING_DIR}/spacebench_dock/",
        f"rm -rf {STAGING_DIR}/spacebench_dock/__pycache__",
        f"cd {STAGING_DIR}",
        "pinned=$(awk '$1 == \"sha256:\" {print $2}' spacebench_dock/lib/BUILD_INFO.txt)",
        "actual=$(sha256sum spacebench_dock/lib/libspacebench_dock_ffi.so | awk '{print $1}')",
        'test -n "$pinned" && test "$actual" = "$pinned" || { echo "sha256 $actual != pinned $pinned" >&2; exit 1; }',
    ]


def probe_spec(mode: str, flavor: str | None, image: str | None) -> JobSpec:
    """Return the probe job for ``mode``; ``flavor`` and ``image`` override the mode's defaults."""
    code_volume = f"{PACKAGE_DIR}:{CODE_MOUNT}:ro"
    if mode == "cpu-auth":
        return JobSpec(
            name="halo-probe-cpu-auth",
            flavor=flavor or "cpu-basic",
            timeout="5m",
            image=image or PYTHON_IMAGE,
            command=["python", "-c", AUTH_CHECK],
            secret_names=[HF_TOKEN],
        )
    if mode == "cpu-disk":
        script = ["set -euo pipefail", "df -h /tmp /workspace", *stage_lines(), _py(BASELINE_CHECK)]
        return JobSpec(
            name="halo-probe-cpu-disk",
            flavor=flavor or "cpu-upgrade",
            timeout="15m",
            image=image or HOPPER_IMAGE,
            command=["bash", "-lc", "\n".join(script)],
            volumes=[code_volume],
        )
    if mode == "gpu-smoke":
        gpu_flavor = flavor or "h200"
        gpu_image = image or (BLACKWELL_IMAGE if gpu_flavor.startswith("rtx") else HOPPER_IMAGE)
        script = ["set -euo pipefail", "nvidia-smi", *stage_lines(), _py(SMOKE_CHECK)]
        return JobSpec(
            name="halo-probe-gpu-smoke",
            flavor=gpu_flavor,
            timeout="15m",
            image=gpu_image,
            command=["bash", "-lc", "\n".join(script)],
            volumes=[code_volume],
        )
    raise ValueError(f"unknown probe mode {mode!r}")


def suite_arms(args: argparse.Namespace) -> list[Arm]:
    """Return the evaluate_docking runs of ``args.suite``; stage-b takes its encoding and instruction from the CLI."""
    if args.suite == "stage-a":
        return [
            Arm(f"{enc}-{ins}", enc, ins, "dev", 2, 60, 256)
            for enc in ("ticks", "ladder16")
            for ins in ("none", "concise")
        ]
    if args.suite == "stage-b":
        if args.encoding is None or args.system_instruction is None:
            raise SystemExit("stage-b needs --encoding and --system_instruction, the stage-a winner")
        return [
            Arm(f"seed{seed}", args.encoding, args.system_instruction, "dev", 10, 600, 128, seed=seed)
            for seed in (0, 1)
        ]
    name = "custom" if args.seed is None else f"custom-seed{args.seed}"
    return [
        Arm(
            name,
            args.encoding or "ladder16",
            args.system_instruction or "none",
            args.split_preset,
            args.seed_count,
            args.max_turns,
            args.max_tokens,
            seed=args.seed,
        )
    ]


def _evaluate_line(arm: Arm, model: str, trajectories: str, report: str) -> str:
    """Return the evaluate_docking command for one arm; ``$BASE_URL`` is expanded by the job's shell."""
    flags = [
        ("--model", model),
        ("--split_preset", arm.split_preset),
        ("--seed_count", str(arm.seed_count)),
        ("--encoding", arm.encoding),
        ("--system_instruction", arm.system_instruction),
        ("--max_turns", str(arm.max_turns)),
        ("--max_tokens", str(arm.max_tokens)),
        ("--save_trajectories", trajectories),
        ("--report_json", report),
    ]
    if arm.seed is not None:
        flags.append(("--seed", str(arm.seed)))
    words = " ".join(f"{flag} {shlex.quote(value)}" for flag, value in flags)
    return f'python -m spacebench_dock.evaluate_docking --base_url "$BASE_URL" {words}'


def expose_url(server_job_id: str, port: int = SERVER_PORT) -> str:
    """Return the private HF Jobs proxy URL for ``port`` on ``server_job_id``."""
    return f"https://{server_job_id}--{port}.hf.jobs"


def _resolve_expose_url(server_job_id: str) -> str:
    """Read the exposed proxy URL from HF Jobs inspect_job, falling back to the standard URL shape."""
    try:
        info = _hub().HfApi().inspect_job(job_id=server_job_id)
        urls = getattr(getattr(info, "status", None), "expose_urls", None) or []
        if urls:
            return str(urls[0]).rstrip("/")
    except (SystemExit, OSError, ValueError, RuntimeError):
        pass
    return expose_url(server_job_id)


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def _parse_lora_modules(specs: list[str] | None) -> list[tuple[str, str]]:
    """Parse ``alias=relpath`` LoRA module specs."""
    parsed: list[tuple[str, str]] = []
    for item in specs or []:
        if "=" not in item:
            raise SystemExit(f"--lora_modules entry must be alias=relpath, got {item!r}")
        alias, rel = item.split("=", 1)
        alias = alias.strip()
        rel = rel.strip().strip("/")
        if not alias:
            raise SystemExit(f"empty alias in --lora_modules entry {item!r}")
        parsed.append((alias, rel))
    return parsed


def client_script(
    arms: list[Arm],
    *,
    model: str,
    run_id: str,
    artifact_repo: str,
    repo_type: str,
    transport: str = "expose",
    eval_models: list[str] | None = None,
    kill_gate_first_model: bool = False,
    general_cap_models: list[str] | None = None,
) -> str:
    """Return the client job's bash script: stage the code, wait for the server, then run and publish each arm."""
    run_dir = f"{RUN_ROOT}/{run_id}"
    auth_curl = 'curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" "$BASE_URL/health"'
    health = f"for _ in $(seq 1 {HEALTH_POLLS}); do {auth_curl} >/dev/null && break; sleep {HEALTH_POLL_SECONDS}; done"
    publish_cmd = (
        f"python -m spacebench_dock.hf_jobs_runner publish --folder {run_dir} "
        f"--repo {shlex.quote(artifact_repo)} --path_in_repo {run_id} --repo_type {shlex.quote(repo_type)}"
    )
    if transport == "expose":
        endpoint_lines = [
            'export VLLM_API_KEY="$HF_TOKEN"',
            'export BASE_URL="$VLLM_BASE_URL"',
        ]
    else:
        endpoint_lines = [
            'export VLLM_API_KEY="$EVAL_API_KEY"',
            f'export BASE_URL="http://${{HF_NETWORK_GROUP_PREFIX}}{SERVER_ALIAS}:{SERVER_PORT}"',
        ]
    lines = [
        "set -euo pipefail",
        (
            f'cleanup() {{ if [ -d {run_dir} ] && [ -n "$(ls -A {run_dir} 2>/dev/null)" ]; '
            f'then {publish_cmd} || true; fi; hf jobs cancel "$SERVER_JOB_ID" || true; }}'
        ),
        "trap cleanup EXIT",
        *stage_lines(),
        f"mkdir -p {run_dir}",
        *endpoint_lines,
        health,
        f"{auth_curl} >/dev/null",
        "failed=0",
    ]
    models_to_eval = list(eval_models) if eval_models else [model]
    multi = len(models_to_eval) > 1
    for m_idx, target_model in enumerate(models_to_eval):
        prefix = f"{_safe_slug(target_model)}_" if multi else ""
        first_report: str | None = None
        for arm in arms:
            base = f"{run_dir}/{prefix}{arm.name}"
            if first_report is None:
                first_report = f"{base}.report.json"
            lines += [
                f"arm_rc=0; {_evaluate_line(arm, target_model, f'{base}.jsonl', f'{base}.report.json')} || arm_rc=$?",
                f"if [ -f {base}.jsonl ]; then "
                f"python -m spacebench_dock.analyze_trajectories {base}.jsonl "
                f"--json_out {base}.analysis.json > {base}.analysis.txt && cat {base}.analysis.txt; fi",
                publish_cmd,
                'if [ "$arm_rc" -ne 0 ]; then failed=1; fi',
            ]
        if kill_gate_first_model and m_idx == 0 and first_report is not None:
            gate_code = (
                "import json, pathlib, sys; "
                f"r = json.loads(pathlib.Path({first_report!r}).read_text()); "
                "ov = r['model_summary']['overall']; "
                "valid_rate = ov['total_turns'] / max(1, ov['total_completions']); "
                "ok = ov['strict_count'] > 0 and valid_rate >= 0.999; "
                "print(f'kill_gate: strict={ov[\"strict_count\"]}/{ov[\"flights\"]} valid_rate={valid_rate:.5f} pass={ok}'); "
                "sys.exit(0 if ok else 2)"
            )
            lines.append(_py(gate_code))
    for g_model in general_cap_models or []:
        g_out = f"{run_dir}/gencap_{_safe_slug(g_model)}.json"
        lines += [
            f'g_rc=0; python -m spacebench_dock.eval_general_cap --base_url "$BASE_URL" '
            f"--model {shlex.quote(g_model)} --report_json {shlex.quote(g_out)} || g_rc=$?",
            publish_cmd,
            'if [ "$g_rc" -ne 0 ]; then failed=1; fi',
        ]
    lines.append('exit "$failed"')
    return "\n".join(lines) + "\n"


def server_spec(args: argparse.Namespace, run_id: str, group: str) -> JobSpec:
    """Return the vLLM server job, reached via private ``--expose`` or ``--network-group``."""
    transport = getattr(args, "transport", "expose")
    lora_repo = getattr(args, "lora_repo", None)
    lora_repo_type = getattr(args, "lora_repo_type", "model")
    lora_modules = _parse_lora_modules(getattr(args, "lora_modules", None))
    max_lora_rank = int(getattr(args, "max_lora_rank", 64))
    if lora_modules and not lora_repo:
        raise SystemExit("--lora_repo is required when --lora_modules is set")

    serve_parts = [
        "vllm",
        "serve",
        shlex.quote(args.model),
        "--served-model-name",
        shlex.quote(args.model),
        "--host",
        "0.0.0.0",
        "--port",
        str(SERVER_PORT),
        "--dtype",
        "auto",
        "--max-model-len",
        str(SERVER_MAX_MODEL_LEN),
        "--enable-prefix-caching",
        "--generation-config",
        "vllm",
    ]
    pre_cmds: list[str] = ["set -euo pipefail"]
    if lora_modules and lora_repo:
        adapter_root = "/tmp/adapters"
        patterns = [f"{rel}/*" if rel and rel != "." else "*" for _, rel in lora_modules]
        dl_code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={lora_repo!r}, repo_type={lora_repo_type!r}, "
            f"local_dir={adapter_root!r}, allow_patterns={patterns!r})"
        )
        pre_cmds += [f"mkdir -p {adapter_root}", "python3 -c " + shlex.quote(dl_code)]
        serve_parts += ["--enable-lora", "--max-loras", str(max(1, len(lora_modules))), "--max-lora-rank", str(max_lora_rank), "--lora-modules"]
        for alias, rel in lora_modules:
            local_path = f"{adapter_root}/{rel}" if rel and rel != "." else adapter_root
            serve_parts.append(shlex.quote(f"{alias}={local_path}"))
    if transport == "network-group":
        serve_parts += ["--api-key", '"$EVAL_API_KEY"']
    cmd_str = "\n".join([*pre_cmds, "exec " + " ".join(serve_parts)]) if len(pre_cmds) > 1 else " ".join(serve_parts)
    return JobSpec(
        name=f"{JOB_NAME_PREFIX}vllm-{run_id}",
        flavor=args.server_flavor,
        timeout=args.server_timeout,
        image=VLLM_IMAGE,
        command=["bash", "-lc", cmd_str],
        secret_names=[HF_TOKEN, EVAL_KEY] if transport == "network-group" else [HF_TOKEN],
        env={"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/tmp/hf"},
        expose_ports=[SERVER_PORT] if transport == "expose" else [],
        network_group=group if transport == "network-group" else None,
        network_alias=SERVER_ALIAS if transport == "network-group" else None,
    )


def client_spec(
    args: argparse.Namespace,
    run_id: str,
    group: str,
    arms: list[Arm],
    server_job_id: str,
    artifact_repo: str,
    *,
    base_url: str | None = None,
) -> JobSpec:
    """Return the client job that runs the arms against the server job."""
    transport = getattr(args, "transport", "expose")
    script = client_script(
        arms,
        model=args.model,
        run_id=run_id,
        artifact_repo=artifact_repo,
        repo_type=args.repo_type,
        transport=transport,
        eval_models=getattr(args, "eval_models", None),
        kill_gate_first_model=bool(getattr(args, "kill_gate_first_model", False)),
        general_cap_models=getattr(args, "general_cap_models", None),
    )
    client_env = {"SERVER_JOB_ID": server_job_id}
    if transport == "expose":
        client_env["VLLM_BASE_URL"] = base_url or expose_url(server_job_id)
    return JobSpec(
        name=f"{JOB_NAME_PREFIX}client-{run_id}",
        flavor=args.client_flavor,
        timeout=args.client_timeout,
        image=HOPPER_IMAGE,
        command=["bash", "-lc", script],
        secret_names=[HF_TOKEN, EVAL_KEY] if transport == "network-group" else [HF_TOKEN],
        env=client_env,
        volumes=[f"{PACKAGE_DIR}:{CODE_MOUNT}:ro"],
        network_group=group if transport == "network-group" else None,
    )


def _dry_run(specs: list[JobSpec]) -> int:
    """Print the job specs and their argv as JSON, submitting nothing."""
    print(json.dumps({"jobs": [{**asdict(spec), "argv": job_argv(spec)} for spec in specs]}, indent=2))
    return 0


def _resolve_secret_env(secret_names: list[str], extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a subprocess env carrying every required secret, loading HF_TOKEN from huggingface_hub if cached."""
    env = {**os.environ, **(extra or {})}
    if HF_TOKEN in secret_names and not env.get(HF_TOKEN):
        try:
            token = _hub().get_token()
        except SystemExit:
            token = None
        if token:
            env[HF_TOKEN] = token
    missing = [name for name in secret_names if not env.get(name)]
    if missing:
        raise SystemExit(
            f"missing required secret env var(s) {missing}: run `hf auth login` or export them first"
        )
    return env


def run_probe(args: argparse.Namespace) -> int:
    """Submit one probe job, wait for it and print its logs."""
    spec = probe_spec(args.mode, args.flavor, args.image)
    if args.dry_run:
        return _dry_run([spec])
    env = _resolve_secret_env(spec.secret_names)
    job_id = submit(spec, env)
    print(f"probe {args.mode} job {job_id}", flush=True)
    _wait_and_log(job_id)
    return 0


def run_eval(args: argparse.Namespace) -> int:
    """Serve the model in one job, evaluate it from a second job, then cancel the server."""
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    group = f"{JOB_NAME_PREFIX}{run_id}"
    arms = suite_arms(args)
    if args.artifact_repo is None:
        raise SystemExit("--artifact_repo is required: the client job publishes each arm to it")
    if args.dry_run:
        server = server_spec(args, run_id, group)
        client = client_spec(args, run_id, group, arms, "<server-job-id>", args.artifact_repo)
        return _dry_run([server, client])
    need_eval_key = args.transport == "network-group"
    extra = {EVAL_KEY: secrets.token_urlsafe(32)} if need_eval_key else None
    env = _resolve_secret_env([HF_TOKEN, EVAL_KEY] if need_eval_key else [HF_TOKEN], extra)
    server_id = submit(server_spec(args, run_id, group), env)
    print(f"server job {server_id}", flush=True)
    try:
        base_url = _resolve_expose_url(server_id) if args.transport == "expose" else None
        if base_url:
            print(f"server url {base_url}", flush=True)
        client_id = submit(
            client_spec(args, run_id, group, arms, server_id, args.artifact_repo, base_url=base_url),
            env,
        )
        print(f"client job {client_id}", flush=True)
        _wait_and_log(client_id)
    finally:
        _cancel(server_id)
    return 0


def _sft_config_relpath(config: str) -> str:
    """Resolve ``config`` to a path relative to ``spacebench_dock/`` so the staged container finds it."""
    path = Path(config)
    candidates = [
        path if path.is_absolute() else (PACKAGE_DIR / path),
        PACKAGE_DIR.parent / path,
    ]
    for cand in candidates:
        try:
            rel = cand.resolve().relative_to(PACKAGE_DIR.resolve())
        except ValueError:
            continue
        if cand.is_file():
            return rel.as_posix()
    raise SystemExit(f"SFT config not found inside {PACKAGE_DIR}: {config}")


def _sft_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Collect explicit SFT YAML overrides, adding probe and Blackwell attention defaults."""
    overrides: dict[str, Any] = {}
    scalar_map = (
        ("model", "model_name_or_path"),
        ("learning_rate", "learning_rate"),
        ("max_steps", "max_steps"),
        ("num_train_epochs", "num_train_epochs"),
        ("save_steps", "save_steps"),
        ("per_device_train_batch_size", "per_device_train_batch_size"),
        ("gradient_accumulation_steps", "gradient_accumulation_steps"),
        ("max_length", "max_length"),
        ("attn_implementation", "attn_implementation"),
    )
    for cli_name, yaml_key in scalar_map:
        value = getattr(args, cli_name, None)
        if value is not None:
            overrides[yaml_key] = value
    if args.probe:
        overrides["max_steps"] = args.max_steps if args.max_steps is not None else SFT_PROBE_MAX_STEPS
        overrides["save_strategy"] = "steps" if args.save_steps is not None else "no"
        overrides["eval_strategy"] = "no"
        overrides["logging_steps"] = 1
    if args.flavor.startswith("rtx") and "attn_implementation" not in overrides:
        overrides["attn_implementation"] = "sdpa"
    return overrides


def sft_script(args: argparse.Namespace, run_id: str, config_relpath: str) -> str:
    """Return the SFT job's bash script: stage code, materialize Arrow dataset, watch & upload checkpoints live, train, and publish."""
    output_dir = f"{OUTPUT_ROOT}/{run_id}"
    data_root = "/tmp/data"
    arrow_dir = "/tmp/data_arrow"
    resolved_cfg = "/tmp/sft_run.yaml"
    train_log = "/tmp/train.log"
    watcher_stop = WATCHER_STOP_FILE
    watcher_log = WATCHER_LOG_FILE
    poll_seconds = float(getattr(args, "watch_poll_seconds", DEFAULT_WATCH_POLL_SECONDS))
    settle_seconds = float(getattr(args, "watch_settle_seconds", DEFAULT_WATCH_SETTLE_SECONDS))
    watch_enabled = not bool(getattr(args, "no_checkpoint_watcher", False))
    subdir = (args.dataset_subdir or "").strip("/")
    data_dir = f"{data_root}/{subdir}" if subdir else data_root
    path_in_repo = (args.path_in_repo if args.path_in_repo is not None else run_id).strip("/")
    publish_cmd = (
        f"python -m spacebench_dock.hf_jobs_runner publish --folder {shlex.quote(output_dir)} "
        f"--repo {shlex.quote(args.artifact_repo)} --path_in_repo {shlex.quote(path_in_repo)} "
        f"--repo_type {shlex.quote(args.artifact_repo_type)}"
    )
    watch_cmd = (
        f"python -m spacebench_dock.hf_jobs_runner watch-checkpoints "
        f"--output_dir {shlex.quote(output_dir)} "
        f"--repo {shlex.quote(args.artifact_repo)} "
        f"--path_in_repo {shlex.quote(path_in_repo)} "
        f"--repo_type {shlex.quote(args.artifact_repo_type)} "
        f"--poll_seconds {poll_seconds:g} "
        f"--settle_seconds {settle_seconds:g} "
        f"--stop_file {shlex.quote(watcher_stop)}"
    )

    download_code = (
        "from huggingface_hub import snapshot_download; "
        f"kw = dict(repo_id={args.dataset_repo!r}, repo_type={args.dataset_repo_type!r}, local_dir={data_root!r}); "
        + (f"kw['allow_patterns'] = [{f'{subdir}/*'!r}]; " if subdir else "")
        + "snapshot_download(**kw)"
    )

    overrides = _sft_overrides(args)
    patch_cfg_code = (
        "import json, pathlib, yaml; "
        f"cfg = yaml.safe_load(pathlib.Path({f'spacebench_dock/{config_relpath}'!r}).read_text(encoding='utf-8')); "
        f"cfg['dataset'] = {arrow_dir!r}; "
        f"cfg['output_dir'] = {output_dir!r}; "
        "cfg['report_to'] = 'none'; "
        f"cfg.update({overrides!r}); "
        f"has_test = (pathlib.Path({data_dir!r}) / 'test.jsonl').is_file() and (pathlib.Path({data_dir!r}) / 'test.jsonl').stat().st_size > 0; "
        "cfg['eval_strategy'] = 'no' if not has_test else cfg.get('eval_strategy', 'steps'); "
        "cfg.pop('eval_steps', None) if cfg.get('eval_strategy') == 'no' else None; "
        "cfg.pop('save_steps', None) if cfg.get('save_strategy') == 'no' else None; "
        f"out_yaml = yaml.safe_dump(cfg, sort_keys=False); "
        f"pathlib.Path({resolved_cfg!r}).write_text(out_yaml, encoding='utf-8'); "
        "print('resolved_sft_config:', json.dumps(cfg, sort_keys=True))"
    )

    collect_logs = (
        f"mkdir -p {shlex.quote(output_dir)}; "
        f"[ -f {shlex.quote(resolved_cfg)} ] && cp {shlex.quote(resolved_cfg)} {shlex.quote(output_dir)}/sft_run.yaml || true; "
        f"[ -f {shlex.quote(train_log)} ] && cp {shlex.quote(train_log)} {shlex.quote(output_dir)}/train.log || true; "
        f"[ -f {shlex.quote(watcher_log)} ] && cp {shlex.quote(watcher_log)} {shlex.quote(output_dir)}/ckpt_watcher.log || true"
    )
    launch_cmd = (
        f"halo launch sft {shlex.quote(resolved_cfg)} -n {int(args.nproc)} --report_to=none "
        f"2>&1 | tee {shlex.quote(train_log)}"
    )

    lines = [
        "set -euo pipefail",
        "published=0",
        'watcher_pid=""',
        (
            f'stop_watcher() {{ if [ -n "${{watcher_pid:-}}" ]; then '
            f'touch {shlex.quote(watcher_stop)}; wait "$watcher_pid" || true; watcher_pid=""; fi; }}'
        ),
        (
            f'cleanup() {{ stop_watcher; if [ "${{published:-0}}" -eq 0 ]; then {collect_logs}; '
            f'if [ -d {shlex.quote(output_dir)} ] && [ -n "$(ls -A {shlex.quote(output_dir)} 2>/dev/null)" ]; '
            f"then {publish_cmd} || true; fi; fi; }}"
        ),
        "trap cleanup EXIT",
        "nvidia-smi",
        "df -h /tmp /workspace || true",
        *stage_lines(),
        f"rm -rf {shlex.quote(output_dir)} {shlex.quote(watcher_stop)} {shlex.quote(watcher_log)} && mkdir -p {shlex.quote(data_root)}",
        _py(download_code),
        (
            f"python -m spacebench_dock.prepare_sft_dataset --output_dir {shlex.quote(data_dir)} "
            f"--materialize_arrow {shlex.quote(arrow_dir)}"
        ),
        _py(patch_cfg_code),
    ]
    if watch_enabled:
        lines += [
            f"{watch_cmd} > {shlex.quote(watcher_log)} 2>&1 &",
            "watcher_pid=$!",
        ]
    lines += [
        launch_cmd,
        "stop_watcher",
        collect_logs,
        publish_cmd,
        "published=1",
    ]
    return "\n".join(lines) + "\n"


def sft_spec(args: argparse.Namespace, run_id: str) -> JobSpec:
    """Return the single-node SFT training (or ``--probe`` throughput) job spec."""
    config_relpath = _sft_config_relpath(args.config)
    image = args.image or (BLACKWELL_IMAGE if args.flavor.startswith("rtx") else HOPPER_IMAGE)
    timeout = resolve_sft_timeout(args)
    script = sft_script(args, run_id, config_relpath)
    return JobSpec(
        name=f"{SFT_JOB_NAME_PREFIX}{run_id}",
        flavor=args.flavor,
        timeout=timeout,
        image=image,
        command=["bash", "-lc", script],
        secret_names=[HF_TOKEN],
        env={
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        volumes=[f"{PACKAGE_DIR}:{CODE_MOUNT}:ro"],
    )


def run_sft(args: argparse.Namespace) -> int:
    """Submit an SFT (or ``--probe``) job to HF Jobs, wait for it, and print its logs."""
    prefix = "probe-" if args.probe else ""
    run_id = args.run_id or f"{prefix}{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    spec = sft_spec(args, run_id)
    if args.dry_run:
        return _dry_run([spec])
    env = _resolve_secret_env(spec.secret_names)
    job_id = submit(spec, env)
    print(f"sft job {job_id} ({spec.name})", flush=True)
    _wait_and_log(job_id)
    return 0

def run_check_orphans(args: argparse.Namespace) -> int:
    """List the account's eval and SFT jobs so a leftover job can be cancelled by id."""
    argv = ["hf", "jobs", "ls"]
    if args.dry_run:
        print(json.dumps({"argv": argv, "name_filters": list(JOB_NAME_PREFIXES)}, indent=2))
        return 0
    listed = [line for line in _hf(argv).splitlines() if any(p in line for p in JOB_NAME_PREFIXES)]
    print("\n".join(listed) if listed else f"no listed job name matches {JOB_NAME_PREFIXES!r}")
    return 0


def run_publish(args: argparse.Namespace) -> int:
    """Upload a run folder to a Hub repo and verify the file sizes."""
    publish(Path(args.folder), args.repo, args.path_in_repo, args.repo_type)
    return 0


def run_watch_checkpoints(args: argparse.Namespace) -> int:
    """Watch ``--output_dir`` and upload+verify every completed ``checkpoint-*`` directory live."""
    stop_path = Path(args.stop_file) if args.stop_file else None
    uploaded = watch_checkpoints(
        Path(args.output_dir),
        args.repo,
        args.path_in_repo,
        args.repo_type,
        poll_seconds=args.poll_seconds,
        settle_seconds=args.settle_seconds,
        stop_file=stop_path,
    )
    print(f"[ckpt-watcher] exiting cleanly; uploaded={uploaded}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Submit SpaceBench Dock jobs to Hugging Face Jobs.")
    commands = parser.add_subparsers(dest="command", required=True)

    probe = commands.add_parser("probe", help="Run a smoke probe: cpu-auth, cpu-disk or gpu-smoke.")
    probe.add_argument("mode", choices=PROBE_MODES)
    probe.add_argument("--flavor", default=None, help="Hardware flavor; defaults per mode.")
    probe.add_argument("--image", default=None, help="Image; defaults per mode.")
    probe.add_argument("--dry-run", action="store_true", help="Print the job spec as JSON and submit nothing.")
    probe.set_defaults(handler=run_probe)

    evaluate = commands.add_parser("eval", help="Serve a model with vLLM and evaluate it from a second job.")
    evaluate.add_argument("--model", required=True, help="Model id; vLLM serves it under this name.")
    evaluate.add_argument("--suite", choices=SUITES, default="stage-a")
    evaluate.add_argument("--artifact_repo", default=None, help="Hub repo that receives each arm's outputs.")
    evaluate.add_argument("--repo_type", default="dataset", help="Hub repo type of --artifact_repo.")
    evaluate.add_argument("--run_id", default=None, help="Run name; defaults to the UTC time.")
    evaluate.add_argument("--encoding", choices=("ticks", "ladder16"), default=None, help="stage-b and custom.")
    evaluate.add_argument("--system_instruction", default=None, help="stage-b and custom: none, concise or text.")
    evaluate.add_argument("--split_preset", choices=("dev", "test", "custom", "judge"), default="dev")
    evaluate.add_argument("--seed_count", type=int, default=10, help="custom only.")
    evaluate.add_argument("--max_turns", type=int, default=600, help="custom only.")
    evaluate.add_argument("--max_tokens", type=int, default=128, help="custom only.")
    evaluate.add_argument("--seed", type=int, default=None, help="custom only: sampling seed.")
    evaluate.add_argument(
        "--transport",
        choices=TRANSPORTS,
        default="expose",
        help="How the client reaches vLLM: private --expose proxy (cross-cluster) or --network-group.",
    )
    evaluate.add_argument("--lora_repo", default=None, help="Optional HF Hub repo containing LoRA adapter subfolders.")
    evaluate.add_argument("--lora_repo_type", default="model", help="Hub repo type of --lora_repo.")
    evaluate.add_argument("--lora_modules", nargs="+", default=None, help="LoRA modules as alias=relpath entries.")
    evaluate.add_argument("--max_lora_rank", type=int, default=64, help="vLLM --max-lora-rank when serving LoRA.")
    evaluate.add_argument("--eval_models", nargs="+", default=None, help="Model/adapter names to evaluate (default: --model).")
    evaluate.add_argument(
        "--kill_gate_first_model",
        action="store_true",
        help="Abort remaining models if first evaluated model fails strict>0 and valid>=99.9%%.",
    )
    evaluate.add_argument(
        "--general_cap_models",
        nargs="+",
        default=None,
        help="Run eval_general_cap (MMLU/GSM8K/chat) for each listed model/adapter.",
    )
    evaluate.add_argument("--server_flavor", default="h200")
    evaluate.add_argument("--server_timeout", default="2h")
    evaluate.add_argument("--client_flavor", default="cpu-upgrade")
    evaluate.add_argument("--client_timeout", default="4h")
    evaluate.add_argument("--dry-run", action="store_true", help="Print both job specs as JSON and submit nothing.")
    evaluate.set_defaults(handler=run_eval)

    sft = commands.add_parser("sft", help="Run a Halo SFT training (or --probe throughput) job on HF Jobs.")
    sft.add_argument("--dataset_repo", required=True, help="HF Hub repo containing train.jsonl (and optional test.jsonl).")
    sft.add_argument("--dataset_subdir", default="", help="Optional subdirectory inside --dataset_repo.")
    sft.add_argument("--dataset_repo_type", default="dataset", help="Hub repo type of --dataset_repo.")
    sft.add_argument("--config", default=DEFAULT_SFT_CONFIG, help="Base SFT YAML under spacebench_dock/.")
    sft.add_argument("--artifact_repo", required=True, help="Hub repo that receives checkpoints and train.log.")
    sft.add_argument("--artifact_repo_type", default="model", help="Hub repo type of --artifact_repo.")
    sft.add_argument("--path_in_repo", default=None, help="Destination path inside --artifact_repo (default: run_id).")
    sft.add_argument("--run_id", default=None, help="Run name; defaults to UTC timestamp.")
    sft.add_argument("--flavor", default="h200", help="HF Jobs GPU flavor (e.g. h200, rtx-pro-6000, h200x4).")
    sft.add_argument("--image", default=None, help="Override container image; defaults to Hopper or Blackwell per flavor.")
    sft.add_argument(
        "--timeout",
        default=None,
        help="Explicit job timeout (e.g. '8h', '450m'); required unless --probe or projection flags are set.",
    )
    sft.add_argument(
        "--projected_hours",
        type=float,
        default=None,
        help="Projected wall time in hours; timeout is computed as projected_hours + --timeout_buffer_minutes.",
    )
    sft.add_argument(
        "--sec_per_step",
        type=float,
        default=None,
        help="Measured seconds/step (paired with --max_steps) to compute projected wall time + buffer.",
    )
    sft.add_argument(
        "--timeout_buffer_minutes",
        type=int,
        default=DEFAULT_SFT_TIMEOUT_BUFFER_MINUTES,
        help="Buffer minutes added to projected SFT wall time (default: 60).",
    )
    sft.add_argument(
        "--watch_poll_seconds",
        type=float,
        default=DEFAULT_WATCH_POLL_SECONDS,
        help="Polling interval for live mid-run checkpoint-* uploader (default: 30s).",
    )
    sft.add_argument(
        "--watch_settle_seconds",
        type=float,
        default=DEFAULT_WATCH_SETTLE_SECONDS,
        help="File-stability settle window before uploading a checkpoint-* directory (default: 5s).",
    )
    sft.add_argument(
        "--no_checkpoint_watcher",
        action="store_true",
        help="Disable background mid-run checkpoint-* uploader (EXIT trap publish still runs).",
    )
    sft.add_argument("--nproc", type=int, default=1, help="Number of GPUs passed to halo launch sft -n.")
    sft.add_argument("--probe", action="store_true", help="Short throughput probe (20 steps, no eval/save, 20m timeout).")
    sft.add_argument("--model", default=None, help="Override model_name_or_path in the SFT YAML.")
    sft.add_argument("--learning_rate", type=float, default=None, help="Override learning_rate.")
    sft.add_argument("--max_steps", type=int, default=None, help="Override max_steps.")
    sft.add_argument("--num_train_epochs", type=float, default=None, help="Override num_train_epochs.")
    sft.add_argument("--save_steps", type=int, default=None, help="Override save_steps.")
    sft.add_argument("--per_device_train_batch_size", type=int, default=None, help="Override per_device_train_batch_size.")
    sft.add_argument("--gradient_accumulation_steps", type=int, default=None, help="Override gradient_accumulation_steps.")
    sft.add_argument("--max_length", type=int, default=None, help="Override max_length.")
    sft.add_argument("--attn_implementation", default=None, help="Override attn_implementation (auto sdpa on rtx*).")
    sft.add_argument("--dry-run", action="store_true", help="Print the job spec as JSON and submit nothing.")
    sft.set_defaults(handler=run_sft)
    orphans = commands.add_parser("check-orphans", help="List eval and SFT jobs on the account for manual cancellation.")
    orphans.add_argument("--dry-run", action="store_true")
    orphans.set_defaults(handler=run_check_orphans)

    upload = commands.add_parser("publish", help="Upload a run folder to a Hub repo and verify file sizes.")
    upload.add_argument("--folder", required=True)
    upload.add_argument("--repo", required=True)
    upload.add_argument("--path_in_repo", required=True)
    upload.add_argument("--repo_type", default="dataset")
    upload.set_defaults(handler=run_publish)

    watcher = commands.add_parser(
        "watch-checkpoints",
        help="Watch an SFT output directory and upload+verify each completed checkpoint-* folder live.",
    )
    watcher.add_argument("--output_dir", required=True)
    watcher.add_argument("--repo", required=True)
    watcher.add_argument("--path_in_repo", required=True)
    watcher.add_argument("--repo_type", default="model")
    watcher.add_argument("--poll_seconds", type=float, default=DEFAULT_WATCH_POLL_SECONDS)
    watcher.add_argument("--settle_seconds", type=float, default=DEFAULT_WATCH_SETTLE_SECONDS)
    watcher.add_argument("--stop_file", default=WATCHER_STOP_FILE)
    watcher.set_defaults(handler=run_watch_checkpoints)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the subcommand named on the command line and return its exit status."""
    args = parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
