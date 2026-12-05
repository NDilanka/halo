#!/usr/bin/env python3
"""Generate SFT sliding-window JSONL datasets and RL prompt JSONL datasets from SpaceBench Dock."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacebench_dock import ffi  # noqa: E402
from spacebench_dock.window import (
    DEFAULT_HISTORY_TURNS,
    DEV_SEEDS,
    RL_TRAIN_SEEDS,
    SFT_TRAIN_SEEDS,
    TEST_SEEDS,
    TIERS,
    encoding_code,
    format_system_prompt,
    require_non_eval_seeds,
    resolve_library_path,
    resolve_system_instruction,
    slice_conversation,
    teacher_code,
)

MAX_FLIGHT_TURNS = 8000
DEFAULT_RL_PROMPT = "Fly the SpaceBench Dock mission."


def _parse_tiers(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(TIERS)
    tiers = [int(part.strip()) for part in spec.split(",") if part.strip()]
    for t in tiers:
        if t not in TIERS:
            raise ValueError(f"tier must be 1..6, got {t}")
    return tiers


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.preset == "sft_train":
        seeds = list(SFT_TRAIN_SEEDS)
    elif args.preset == "rl_train":
        seeds = list(RL_TRAIN_SEEDS)
    elif args.preset == "dev":
        seeds = list(DEV_SEEDS)
    elif args.preset == "test":
        seeds = list(TEST_SEEDS)
    elif args.preset is None:
        if args.seed_start is None or args.seed_count is None:
            raise ValueError("specify --preset or both --seed_start and --seed_count")
        seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    else:
        raise ValueError(f"unknown preset {args.preset!r}")
    if args.seed_count is not None and args.preset is not None:
        seeds = seeds[: args.seed_count]
    return seeds


def _collect_flight_sft_rows(
    lib_path: str,
    tier: int,
    seed: int,
    teacher_name: str,
    encoding_name: str,
    history_turns: int,
    strict_only: bool,
    stride: int,
    system_instruction: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding_name)
    spec = teacher_code(teacher_name)
    if spec is None:
        raise ValueError("SFT data generation requires a teacher (classical, rule4, oracle, ...)")
    t_kind, t_param = spec

    flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
    try:
        brief = flight.brief(enc)
        system_text = format_system_prompt(brief, system_instruction)
        history: list[dict[str, str]] = [{"role": "system", "content": system_text}]
        rows: list[dict[str, Any]] = []
        used_fallback = False

        for turn_idx in range(MAX_FLIGHT_TURNS):
            display = flight.display()
            history.append({"role": "user", "content": display})
            try:
                action = flight.teacher_action(t_kind, t_param, enc)
            except ffi.SpaceBenchError as exc:
                if exc.status == ffi.SB_ERR_NO_REFERENCE:
                    used_fallback = True
                    action = flight.teacher_action(ffi.TEACHER_CLASSICAL, 0, enc)
                else:
                    raise

            window_prefix = slice_conversation(history, history_turns)
            if stride <= 1 or turn_idx % stride == 0:
                rows.append(
                    {
                        "messages": [*window_prefix, {"role": "assistant", "content": action}],
                        "tier": tier,
                        "seed": seed,
                        "turn": turn_idx,
                        "encoding": encoding_name,
                        "teacher": teacher_name,
                    }
                )
            history.append({"role": "assistant", "content": action})
            turn = flight.step(action, encoding=enc)
            if turn.outcome != 0:
                break

        m = flight.metrics()
        strict = bool(m.strict_success)
        meta = {
            "tier": tier,
            "seed": seed,
            "strict_success": strict,
            "outcome": int(m.outcome),
            "turns_taken": int(m.turns_taken),
            "elapsed_ticks": int(m.elapsed_ticks),
            "total_impulse_n_s": float(m.total_impulse_n_s),
            "used_classical_fallback": used_fallback,
            "rows_kept": len(rows) if (strict or not strict_only) else 0,
        }
        return (rows if (strict or not strict_only) else [], meta)
    finally:
        flight.close()


def _write_rl_prompts(
    output: Path,
    tiers: list[int],
    seeds: list[int],
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output, "w", encoding="utf-8") as fh:
        for tier in tiers:
            for seed in seeds:
                row = {
                    "id": f"t{tier}_s{seed}",
                    "prompt": DEFAULT_RL_PROMPT,
                    "tier": tier,
                    "seed": seed,
                    "group": f"tier{tier}",
                }
                fh.write(json.dumps(row) + "\n")
                count += 1
    return {
        "mode": "rl_prompts",
        "tiers": tiers,
        "seed_count": len(seeds),
        "seed_min": min(seeds) if seeds else None,
        "seed_max": max(seeds) if seeds else None,
        "rows": count,
        "output": str(output),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SpaceBench Dock SFT or RL prompt JSONL datasets.")
    parser.add_argument("--mode", choices=("sft", "rl_prompts"), default="sft")
    parser.add_argument("--preset", choices=("sft_train", "rl_train", "dev", "test"), default=None)
    parser.add_argument("--tiers", default="all", help="Comma-separated tiers (1..6) or 'all'.")
    parser.add_argument("--seed_start", type=int, default=None)
    parser.add_argument("--seed_count", type=int, default=None)
    parser.add_argument("--teacher", default="rule4", help="Teacher for SFT: classical, rule4, oracle, rule:<k>.")
    parser.add_argument("--encoding", choices=("ticks", "ladder16"), default="ladder16")
    parser.add_argument("--history_turns", type=int, default=DEFAULT_HISTORY_TURNS)
    parser.add_argument("--system_instruction", default="none", help="'none', 'concise' or literal text.")
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth turn per flight (default 1 = all).")
    parser.add_argument("--include_non_strict", action="store_true", help="Keep non-strict teacher flights too.")
    parser.add_argument("--allow_eval_seeds", action="store_true", help="Allow generating on DEV_SEEDS/TEST_SEEDS.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--library", default=None)
    parser.add_argument("--output", required=True, help="Output JSONL path (keep outside the repo for large files).")
    parser.add_argument("--meta_output", default=None, help="Optional JSON metadata summary path.")
    args = parser.parse_args(argv)

    tiers = _parse_tiers(args.tiers)
    seeds = _resolve_seeds(args)
    if args.mode == "sft" and not args.allow_eval_seeds:
        require_non_eval_seeds(seeds)

    output = Path(args.output)
    if args.mode == "rl_prompts":
        summary = _write_rl_prompts(output, tiers, seeds)
    else:
        lib_path = resolve_library_path(args.library)
        pairs = [(t, s) for t in tiers for s in seeds]
        strict_only = not args.include_non_strict
        system_instruction = resolve_system_instruction(args.system_instruction)
        results: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        if args.threads <= 1:
            for t, s in pairs:
                results.append(
                    _collect_flight_sft_rows(
                        lib_path,
                        t,
                        s,
                        args.teacher,
                        args.encoding,
                        args.history_turns,
                        strict_only,
                        args.stride,
                        system_instruction,
                    )
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as pool:
                futures = [
                    pool.submit(
                        _collect_flight_sft_rows,
                        lib_path,
                        t,
                        s,
                        args.teacher,
                        args.encoding,
                        args.history_turns,
                        strict_only,
                        args.stride,
                        system_instruction,
                    )
                    for t, s in pairs
                ]
                results = [f.result() for f in futures]

        output.parent.mkdir(parents=True, exist_ok=True)
        total_rows = 0
        strict_flights = 0
        total_turns = 0
        total_impulse = 0.0
        with open(output, "w", encoding="utf-8") as fh:
            for rows, meta in results:
                if meta["strict_success"]:
                    strict_flights += 1
                total_turns += meta["turns_taken"]
                total_impulse += meta["total_impulse_n_s"]
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
                    total_rows += 1

        summary = {
            "mode": "sft",
            "teacher": args.teacher,
            "encoding": args.encoding,
            "history_turns": args.history_turns,
            "system_instruction": args.system_instruction,
            "stride": args.stride,
            "strict_only": strict_only,
            "tiers": tiers,
            "seed_count": len(seeds),
            "seed_min": min(seeds) if seeds else None,
            "seed_max": max(seeds) if seeds else None,
            "flights": len(pairs),
            "strict_flights": strict_flights,
            "total_turns": total_turns,
            "total_impulse_n_s": total_impulse,
            "rows": total_rows,
            "output": str(output),
        }

    if args.meta_output:
        meta_path = Path(args.meta_output)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
