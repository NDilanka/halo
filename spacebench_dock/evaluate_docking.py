#!/usr/bin/env python3
"""Evaluate a served model on SpaceBench Dock through Halo's eval runner beside deterministic baselines."""

from __future__ import annotations

import argparse
import collections
import contextlib
import inspect
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from halo.entrypoints.generic_env_eval import DEFAULT_ID_FIELD, run_generic_env_eval  # noqa: E402
from halo.env import env_pinned, env_str  # noqa: E402
from halo.environments.rollouts.eval_runner import collect_results  # noqa: E402
from halo.log import configure_cli_logging

from spacebench_dock.environment import DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES, ENVIRONMENT_NAME
from spacebench_dock.scoring import (
    format_summary_table,
    load_trajectory_records,
    run_baseline_suite,
    summarize_records,
)
from spacebench_dock.window import (
    DEFAULT_HISTORY_TURNS,
    DEFAULT_MAX_INVALID_ACTIONS,
    DEV_SEEDS,
    TEST_SEEDS,
    TIERS,
    judge_seed_range,
)

DEFAULT_SEED_COUNT = 30


def _parse_tiers(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(TIERS)
    tiers = [int(part.strip()) for part in spec.split(",") if part.strip()]
    for t in tiers:
        if t not in TIERS:
            raise ValueError(f"tier must be 1..6, got {t}")
    return tiers


def _resolve_base_url(arg: str | None) -> str:
    """Server root from --base_url, else VLLM_SERVER_URL or HALO_VLLM_SERVER_URL; the result ends in /v1."""
    raw = (arg or env_str("VLLM_SERVER_URL") or env_str("HALO_VLLM_SERVER_URL") or "").strip().rstrip("/")
    if not raw:
        raise SystemExit("no endpoint: pass --base_url or set VLLM_SERVER_URL (or HALO_VLLM_SERVER_URL)")
    return raw if raw.endswith("/v1") else f"{raw}/v1"


def _resolve_api_key(arg: str | None) -> str:
    return arg or env_str("VLLM_API_KEY") or env_str("OPENAI_API_KEY") or "EMPTY"


def verify_model_served(base_url: str, api_key: str, model: str) -> None:
    """Raise SystemExit unless the endpoint lists `model` at `{base_url}/models`; the message lists what it serves."""
    url = f"{base_url}/models"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot list models at {url}: {exc}") from exc
    served = [str(item["id"]) for item in payload.get("data", [])]
    if model not in served:
        raise SystemExit(f"--model {model!r} is not served at {url}; served ids: {served}")


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    """Seeds of the chosen split: a dev or test slice, a judge draw (needs --seed) or a custom range."""
    count = args.seed_count or DEFAULT_SEED_COUNT
    if args.split_preset == "judge":
        if args.seed is None:
            raise SystemExit("--split_preset judge needs --seed, the judge draw index")
        return list(judge_seed_range(args.seed, count))
    if args.split_preset == "custom":
        return list(range(args.seed_start, args.seed_start + count))
    preset = {"dev": DEV_SEEDS, "test": TEST_SEEDS}[args.split_preset]
    return list(preset)[: args.seed_count]


def _halo_supports_eval_seed() -> bool:
    """Return True when Halo's collect_results derives per-request seeds natively from args.seed."""
    return "seed" in inspect.signature(collect_results).parameters


def _sampling_seed_scope(seed: int | None, *, num_samples: int = 1) -> contextlib.AbstractContextManager[None]:
    """Overlay `seed` via HALO_EVAL_EXTRA_BODY only on Halo builds without native per-request seeding."""
    if seed is None or _halo_supports_eval_seed():
        return contextlib.nullcontext()
    if num_samples > 1:
        raise SystemExit("this Halo build has no native --seed support for --num_samples > 1")
    body = json.loads(env_str("HALO_EVAL_EXTRA_BODY") or "{}")
    if not isinstance(body, dict):
        raise SystemExit("HALO_EVAL_EXTRA_BODY must be a JSON object of endpoint options")
    body["seed"] = seed
    return env_pinned("HALO_EVAL_EXTRA_BODY", json.dumps(body))


def _write_eval_jsonl(path: Path, pairs: list[tuple[int, int]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for tier, seed in pairs:
            row = {
                "id": f"t{tier}_s{seed}",
                "prompt": "Fly the SpaceBench Dock mission.",
                "tier": tier,
                "seed": seed,
                "group": f"tier{tier}",
            }
            fh.write(json.dumps(row) + "\n")


def _write_report(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a served model on SpaceBench Dock and compare against simulator baselines."
    )
    parser.add_argument(
        "--base_url",
        default=None,
        help=(
            "Server root, e.g. http://localhost:8000; /v1 is appended. "
            "Default: VLLM_SERVER_URL or HALO_VLLM_SERVER_URL."
        ),
    )
    parser.add_argument("--model", required=True, help="Served model name.")
    parser.add_argument(
        "--api_key", default=None, help="Endpoint key. Default: VLLM_API_KEY, OPENAI_API_KEY, else EMPTY."
    )
    parser.add_argument("--skip_model_check", action="store_true", help="Skip listing the endpoint's served models.")
    parser.add_argument("--split_preset", choices=("dev", "test", "custom", "judge"), default="test")
    parser.add_argument("--tiers", default="all", help="Comma-separated tiers (1..6) or 'all'.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed sent with every request; for --split_preset judge, also the judge draw index.",
    )
    parser.add_argument("--seed_start", type=int, default=3000, help="First seed of --split_preset custom.")
    parser.add_argument(
        "--seed_count", type=int, default=None, help="Seeds per tier (default 30 for custom and judge)."
    )
    parser.add_argument("--encoding", choices=("ticks", "ladder16"), default="ladder16")
    parser.add_argument("--history_turns", type=int, default=DEFAULT_HISTORY_TURNS)
    parser.add_argument("--max_invalid_actions", type=int, default=DEFAULT_MAX_INVALID_ACTIONS)
    parser.add_argument(
        "--max_length_cutoff_recoveries",
        type=int,
        default=DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES,
        help="Length-cut replies recovered per episode before it ends.",
    )
    parser.add_argument(
        "--system_instruction",
        default="none",
        help="'none', 'concise', or instruction text appended to the system brief.",
    )
    parser.add_argument("--max_turns", type=int, default=600)
    parser.add_argument("--teacher", default="none", help="Optional DAgger teacher to record during eval.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--request_timeout", type=float, default=120.0)
    parser.add_argument("--max_workers", type=int, default=32)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--training_config", default=None)
    parser.add_argument("--baseline_threads", type=int, default=4)
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--save_trajectories", default=None, help="Path for Halo trajectory JSONL (outside repo).")
    parser.add_argument("--report_json", default=None, help="Path to write full JSON evaluation report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_cli_logging()
    args = parse_args(argv)
    base_url = _resolve_base_url(args.base_url)
    api_key = _resolve_api_key(args.api_key)
    if not args.skip_model_check:
        verify_model_served(base_url, api_key, args.model)
    tiers = _parse_tiers(args.tiers)
    seeds = _resolve_seeds(args)
    pairs = [(t, s) for t in tiers for s in seeds]
    expected_episodes = len(pairs) * args.num_samples
    report_path = Path(args.report_json) if args.report_json else None

    with tempfile.TemporaryDirectory(prefix="spacebench_eval_") as tmpdir:
        tmp = Path(tmpdir)
        dataset_path = tmp / "eval_flights.jsonl"
        _write_eval_jsonl(dataset_path, pairs)
        traj_path = Path(args.save_trajectories) if args.save_trajectories else tmp / "trajectories.jsonl"
        env_kwargs: dict[str, Any] = {
            "encoding": args.encoding,
            "history_turns": args.history_turns,
            "max_invalid_actions": args.max_invalid_actions,
            "teacher": args.teacher,
            "max_length_cutoff_recoveries": args.max_length_cutoff_recoveries,
            "system_instruction": args.system_instruction,
        }

        eval_ns = argparse.Namespace(
            env_type=ENVIRONMENT_NAME,
            dataset=str(dataset_path),
            config=None,
            split="train",
            prompt_field="prompt",
            answer_field="answer",
            context_fields=["tier", "seed"],
            group_by="group",
            id_field=DEFAULT_ID_FIELD,
            env_kwargs=json.dumps(env_kwargs),
            num_examples=0,
            num_samples=args.num_samples,
            success_threshold=1.0,
            max_turns=args.max_turns,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            request_timeout=args.request_timeout,
            max_workers=args.max_workers,
            base_url=base_url,
            model=args.model,
            api_key=api_key,
            training_config=args.training_config,
            output_path=None,
            save_trajectories=str(traj_path),
            trajectory_dir=None,
            save_reasoning=False,
            seed=args.seed,
        )
        started = time.monotonic()
        with _sampling_seed_scope(args.seed, num_samples=args.num_samples):
            run_generic_env_eval(eval_ns)
        elapsed = time.monotonic() - started

        model_records = load_trajectory_records(traj_path)
        completions = sum(r.completions for r in model_records)
        model_summary = summarize_records(model_records)
        report: dict[str, Any] = {
            "model": args.model,
            "base_url": base_url,
            "encoding": args.encoding,
            "history_turns": args.history_turns,
            "system_instruction": args.system_instruction,
            "max_length_cutoff_recoveries": args.max_length_cutoff_recoveries,
            "split_preset": args.split_preset,
            "seed": args.seed,
            "tiers": tiers,
            "seed_count": len(seeds),
            "seed_min": min(seeds) if seeds else None,
            "seed_max": max(seeds) if seeds else None,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "elapsed_seconds": elapsed,
            "completions": completions,
            "completions_per_second": completions / elapsed if elapsed > 0 else 0.0,
            "model_summary": model_summary,
            "baselines": {},
        }
        expected_identities = collections.Counter(pairs * args.num_samples)
        actual_identities = collections.Counter((r.tier, r.seed) for r in model_records)
        problems: list[str] = []
        if len(model_records) != expected_episodes:
            problems.append(f"{len(model_records)} of {expected_episodes} episodes were written to {traj_path}")
        elif actual_identities != expected_identities:
            problems.append(f"episode (tier, seed) identity set mismatch against expected {expected_episodes} flights")
        if model_summary["overall"]["generation_errors"]:
            problems.append(f"{model_summary['overall']['generation_errors']} episode(s) ended on a generation_error")
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            print(format_summary_table([(f"model ({args.encoding})", model_summary)]))
            return 1

        baseline_rows: list[tuple[str, dict[str, Any]]] = []
        if not args.skip_baselines:
            classical_records = run_baseline_suite(
                pairs, teacher="classical", encoding="ticks", threads=args.baseline_threads
            )
            rule4_records = run_baseline_suite(
                pairs, teacher="rule4", encoding=args.encoding, threads=args.baseline_threads
            )
            model_summary = summarize_records(model_records, reference_records=classical_records)
            classical_summary = summarize_records(classical_records, reference_records=classical_records)
            rule4_summary = summarize_records(rule4_records, reference_records=classical_records)
            baseline_rows = [
                ("classical (ticks)", classical_summary),
                (f"rule:4 ({args.encoding})", rule4_summary),
            ]
            report["model_summary"] = model_summary
            report["baselines"] = {
                "classical_ticks": classical_summary,
                f"rule4_{args.encoding}": rule4_summary,
            }
        _write_report(report_path, report)

        print(
            f"wall time {elapsed:.1f}s, {completions} model completions, "
            f"{report['completions_per_second']:.2f} completions/s"
        )
        print("\n=== SpaceBench Dock Evaluation Summary ===")
        print(format_summary_table([(f"model ({args.encoding})", model_summary), *baseline_rows]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
