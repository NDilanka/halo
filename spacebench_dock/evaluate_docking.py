#!/usr/bin/env python3
"""Evaluate a served model on SpaceBench Dock through Halo's eval runner beside deterministic baselines."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from halo.entrypoints.generic_env_eval import DEFAULT_ID_FIELD, run_generic_env_eval  # noqa: E402
from halo.log import configure_cli_logging

from spacebench_dock.environment import ENVIRONMENT_NAME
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
)


def _parse_tiers(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(TIERS)
    tiers = [int(part.strip()) for part in spec.split(",") if part.strip()]
    for t in tiers:
        if t not in TIERS:
            raise ValueError(f"tier must be 1..6, got {t}")
    return tiers


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.split_preset == "dev":
        seeds = list(DEV_SEEDS)
    elif args.split_preset == "test":
        seeds = list(TEST_SEEDS)
    elif args.split_preset is None:
        seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    else:
        raise ValueError(f"unknown split_preset {args.split_preset!r}")
    if args.split_preset is not None and args.seed_count is not None:
        seeds = seeds[: args.seed_count]
    return seeds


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a served model on SpaceBench Dock and compare against simulator baselines."
    )
    parser.add_argument("--base_url", required=True, help="OpenAI-compatible endpoint (e.g. http://localhost:8000/v1).")
    parser.add_argument("--model", required=True, help="Served model name.")
    parser.add_argument("--api_key", default=None, help="Optional API key for the endpoint.")
    parser.add_argument("--split_preset", choices=("dev", "test"), default="test")
    parser.add_argument("--tiers", default="all", help="Comma-separated tiers (1..6) or 'all'.")
    parser.add_argument("--seed_start", type=int, default=3000)
    parser.add_argument("--seed_count", type=int, default=None)
    parser.add_argument("--encoding", choices=("ticks", "ladder16"), default="ladder16")
    parser.add_argument("--history_turns", type=int, default=DEFAULT_HISTORY_TURNS)
    parser.add_argument("--max_invalid_actions", type=int, default=DEFAULT_MAX_INVALID_ACTIONS)
    parser.add_argument("--max_turns", type=int, default=600)
    parser.add_argument("--teacher", default="none", help="Optional DAgger teacher to record during eval.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=64)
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
    tiers = _parse_tiers(args.tiers)
    seeds = _resolve_seeds(args)
    pairs = [(t, s) for t in tiers for s in seeds]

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
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            training_config=args.training_config,
            output_path=None,
            save_trajectories=str(traj_path),
            trajectory_dir=None,
        )
        run_generic_env_eval(eval_ns)

        model_records = load_trajectory_records(traj_path)
        classical_records = (
            None
            if args.skip_baselines
            else run_baseline_suite(
                pairs, teacher="classical", encoding="ticks", threads=args.baseline_threads
            )
        )
        model_summary = summarize_records(model_records, reference_records=classical_records)
        rows: list[tuple[str, dict[str, Any]]] = [(f"model ({args.encoding})", model_summary)]

        report: dict[str, Any] = {
            "model": args.model,
            "encoding": args.encoding,
            "history_turns": args.history_turns,
            "tiers": tiers,
            "seed_count": len(seeds),
            "seed_min": min(seeds) if seeds else None,
            "seed_max": max(seeds) if seeds else None,
            "temperature": args.temperature,
            "model_summary": model_summary,
            "baselines": {},
        }

        if not args.skip_baselines and classical_records is not None:
            classical_summary = summarize_records(classical_records, reference_records=classical_records)
            rule4_records = run_baseline_suite(
                pairs, teacher="rule4", encoding=args.encoding, threads=args.baseline_threads
            )
            rule4_summary = summarize_records(rule4_records, reference_records=classical_records)
            rows.append(("classical (ticks)", classical_summary))
            rows.append((f"rule:4 ({args.encoding})", rule4_summary))
            report["baselines"] = {
                "classical_ticks": classical_summary,
                f"rule4_{args.encoding}": rule4_summary,
            }

        print("\n=== SpaceBench Dock Evaluation Summary ===")
        print(format_summary_table(rows))
        if args.report_json:
            out = Path(args.report_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
