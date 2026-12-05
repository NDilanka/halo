"""Pure-stdlib baseline runner, trajectory summarizer and bootstrap CI calculator for SpaceBench Dock."""

from __future__ import annotations

import concurrent.futures
import json
import math
import random
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from spacebench_dock import ffi
from spacebench_dock.window import encoding_code, resolve_library_path, teacher_code

MAX_BASELINE_TURNS = 8000
_EPISODE_ID = re.compile(r"t(\d+)_s(\d+)")

OUTCOME_NAMES: dict[int, str] = {
    0: "in_flight",
    1: "docked",
    2: "contact_out_of_limits",
    3: "hull_collision",
    4: "corridor_breach",
    5: "fuel_exhausted",
    6: "timeout",
}


@dataclass(frozen=True)
class FlightRecord:
    """Summary of one finished SpaceBench Dock flight."""

    tier: int
    seed: int
    strict_success: bool
    docked: bool
    outcome: int
    turns_taken: int
    elapsed_ticks: int
    total_impulse_n_s: float
    safety_violations: int
    holds_completed: int
    invalid_actions: int = 0
    completions: int = 0
    length_cutoff_turns: int = 0
    empty_turns: int = 0
    termination_reason: str = ""
    generation_error: str | None = None


def _fly_one_baseline(
    lib_path: str,
    tier: int,
    seed: int,
    teacher_name: str,
    encoding_name: str,
) -> FlightRecord:
    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding_name)
    spec = teacher_code(teacher_name)
    if spec is None:
        raise ValueError("baseline teacher cannot be 'none'")
    t_kind, t_param = spec

    flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
    try:
        for _ in range(MAX_BASELINE_TURNS):
            try:
                action = flight.teacher_action(t_kind, t_param, enc)
            except ffi.SpaceBenchError as exc:
                if exc.status == ffi.SB_ERR_NO_REFERENCE:
                    action = flight.teacher_action(ffi.TEACHER_CLASSICAL, 0, enc)
                else:
                    raise
            turn = flight.step(action, encoding=enc)
            if turn.outcome != 0:
                break
        m = flight.metrics()
        holds = sum(1 for i in range(3) if m.holds_completed[i])
        return FlightRecord(
            tier=tier,
            seed=seed,
            strict_success=bool(m.strict_success),
            docked=(int(m.outcome) == 1),
            outcome=int(m.outcome),
            turns_taken=int(m.turns_taken),
            elapsed_ticks=int(m.elapsed_ticks),
            total_impulse_n_s=float(m.total_impulse_n_s),
            safety_violations=int(m.safety_violations),
            holds_completed=holds,
        )
    finally:
        flight.close()


def run_baseline_suite(
    pairs: list[tuple[int, int]],
    *,
    teacher: str,
    encoding: str = "ticks",
    library_path: str | None = None,
    threads: int = 4,
) -> list[FlightRecord]:
    """Fly all ``(tier, seed)`` pairs under a deterministic simulator teacher in parallel."""
    lib_path = resolve_library_path(library_path)
    if threads <= 1:
        return [_fly_one_baseline(lib_path, t, s, teacher, encoding) for t, s in pairs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(_fly_one_baseline, lib_path, t, s, teacher, encoding) for t, s in pairs]
        return [f.result() for f in futures]


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` using deterministic percentile bootstrap."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean = sum(values) / n
    if n == 1:
        return (mean, mean, mean)
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return (mean, means[lo_idx], means[hi_idx])


def _counts(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _tier_seed(row: dict[str, Any], info: dict[str, Any]) -> tuple[int, int]:
    """Return (tier, seed) from episode info, falling back to the t<tier>_s<seed> row id."""
    if "tier" in info and "seed" in info:
        return int(info["tier"]), int(info["seed"])
    match = _EPISODE_ID.fullmatch(str(row.get("id", "")))
    if match is None:
        raise ValueError(f"episode {row.get('id')!r} has no tier/seed in info and no t<tier>_s<seed> id")
    return int(match.group(1)), int(match.group(2))


def load_trajectory_records(jsonl_path: str | Path) -> list[FlightRecord]:
    """Read episode records written by Halo's ``write_trajectories_jsonl`` into ``FlightRecord``s."""
    records: list[FlightRecord] = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("type") != "episode":
                continue
            info = row.get("info") or {}
            holds = info.get("holds_completed") or []
            tier, seed = _tier_seed(row, info)
            turn_statuses = [t.get("status") for t in info.get("turn_log") or []]
            err = row.get("generation_error") or row.get("error")
            records.append(
                FlightRecord(
                    tier=tier,
                    seed=seed,
                    strict_success=bool(info.get("strict_success", False)),
                    docked=(int(info.get("outcome", 0)) == 1),
                    outcome=int(info.get("outcome", 0)),
                    turns_taken=int(info.get("turns_taken", 0)),
                    elapsed_ticks=int(info.get("elapsed_ticks", 0)),
                    total_impulse_n_s=float(info.get("total_impulse_n_s", 0.0)),
                    safety_violations=int(info.get("safety_violations", 0)),
                    holds_completed=sum(1 for h in holds if h),
                    invalid_actions=int(info.get("invalid_actions", 0)),
                    completions=len(turn_statuses),
                    length_cutoff_turns=turn_statuses.count("length_cutoff"),
                    empty_turns=turn_statuses.count("empty"),
                    termination_reason=str(info.get("termination_reason") or ""),
                    generation_error=None if err is None else str(err),
                )
            )
    return records


def summarize_records(
    records: list[FlightRecord],
    *,
    reference_records: list[FlightRecord] | None = None,
) -> dict[str, Any]:
    """Compute overall and per-tier strict success, turns, impulse, ratios and 95% bootstrap CIs."""
    ref_map = {(r.tier, r.seed): r for r in reference_records} if reference_records else {}

    def _agg(subset: list[FlightRecord]) -> dict[str, Any]:
        n = len(subset)
        strict_vals = [1.0 if r.strict_success else 0.0 for r in subset]
        strict_mean, strict_lo, strict_hi = bootstrap_mean_ci(strict_vals)
        docked_count = sum(1 for r in subset if r.docked)
        strict_count = sum(1 for r in subset if r.strict_success)
        total_turns = sum(r.turns_taken for r in subset)
        total_impulse = sum(r.total_impulse_n_s for r in subset)
        total_invalid = sum(r.invalid_actions for r in subset)
        outcome_counts = _counts(OUTCOME_NAMES.get(r.outcome, f"code_{r.outcome}") for r in subset)

        strict_sub = [r for r in subset if r.strict_success]
        strict_turns = sum(r.turns_taken for r in strict_sub)
        strict_impulse = sum(r.total_impulse_n_s for r in strict_sub)

        summary: dict[str, Any] = {
            "flights": n,
            "strict_count": strict_count,
            "strict_rate": strict_mean,
            "strict_ci95": [strict_lo, strict_hi],
            "docked_count": docked_count,
            "total_turns": total_turns,
            "mean_turns": total_turns / n if n else 0.0,
            "total_impulse_n_s": total_impulse,
            "mean_impulse_n_s": total_impulse / n if n else 0.0,
            "strict_mean_turns": strict_turns / len(strict_sub) if strict_sub else 0.0,
            "strict_mean_impulse_n_s": strict_impulse / len(strict_sub) if strict_sub else 0.0,
            "total_invalid_actions": total_invalid,
            "invalid_episodes": sum(1 for r in subset if r.invalid_actions > 0),
            "total_completions": sum(r.completions for r in subset),
            "total_length_cutoff_turns": sum(r.length_cutoff_turns for r in subset),
            "total_empty_turns": sum(r.empty_turns for r in subset),
            "generation_errors": sum(1 for r in subset if r.generation_error is not None),
            "termination_reasons": _counts(r.termination_reason or "unset" for r in subset),
            "outcomes": outcome_counts,
        }
        if ref_map:
            matched = [(r, ref_map[(r.tier, r.seed)]) for r in subset if (r.tier, r.seed) in ref_map]
            ref_turns = sum(ref.turns_taken for _, ref in matched)
            ref_impulse = sum(ref.total_impulse_n_s for _, ref in matched)
            sub_turns = sum(r.turns_taken for r, _ in matched)
            sub_impulse = sum(r.total_impulse_n_s for r, _ in matched)
            summary["turns_ratio_vs_classical"] = sub_turns / ref_turns if ref_turns else None
            summary["impulse_ratio_vs_classical"] = sub_impulse / ref_impulse if ref_impulse else None
            both_strict = [(r, ref) for r, ref in matched if r.strict_success and ref.strict_success]
            bs_ref_turns = sum(ref.turns_taken for _, ref in both_strict)
            bs_ref_imp = sum(ref.total_impulse_n_s for _, ref in both_strict)
            bs_sub_turns = sum(r.turns_taken for r, _ in both_strict)
            bs_sub_imp = sum(r.total_impulse_n_s for r, _ in both_strict)
            summary["both_strict_count"] = len(both_strict)
            summary["both_strict_turns_ratio"] = bs_sub_turns / bs_ref_turns if bs_ref_turns else None
            summary["both_strict_impulse_ratio"] = bs_sub_imp / bs_ref_imp if bs_ref_imp else None
        return summary

    tiers = sorted({r.tier for r in records})
    return {
        "overall": _agg(records),
        "by_tier": {f"tier{t}": _agg([r for r in records if r.tier == t]) for t in tiers},
        "records": [asdict(r) for r in records],
    }


def _ratio(value: float | None, width: int) -> str:
    text = "n/a" if value is None else f"{value:.4f}x"
    return f"{text:>{width}}"


def format_summary_table(named_summaries: list[tuple[str, dict[str, Any]]]) -> str:
    """Format a compact ASCII comparison table across evaluated policies and baselines."""
    header = (
        f"{'Policy':<24} {'Strict':>12} {'95% CI':>17} {'Turns':>9} {'TurnsX':>8} {'BothTurnsX':>11} "
        f"{'ImpulseX':>9} {'BothImpX':>9} {'Invalid':>8} {'Cutoffs':>8} {'GenErr':>7}"
    )
    lines = [header, "-" * len(header)]
    for name, summary in named_summaries:
        ov = summary["overall"]
        strict_str = f"{ov['strict_count']}/{ov['flights']} ({100.0 * ov['strict_rate']:5.1f}%)"
        lo, hi = ov["strict_ci95"]
        ci_str = f"[{100.0 * lo:5.1f}%, {100.0 * hi:5.1f}%]"
        lines.append(
            f"{name:<24} {strict_str:>12} {ci_str:>17} {ov['total_turns']:>9d} "
            f"{_ratio(ov.get('turns_ratio_vs_classical'), 8)} {_ratio(ov.get('both_strict_turns_ratio'), 11)} "
            f"{_ratio(ov.get('impulse_ratio_vs_classical'), 9)} {_ratio(ov.get('both_strict_impulse_ratio'), 9)} "
            f"{ov['total_invalid_actions']:>8d} {ov['total_length_cutoff_turns']:>8d} {ov['generation_errors']:>7d}"
        )
    return "\n".join(lines)
