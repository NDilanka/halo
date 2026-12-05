#!/usr/bin/env python3
"""Build, token-audit, and contamination-audit the SFT-v2 dense multi-turn + CPU recovery dataset.

Constructs ``sft_v2_dense_recovery`` (~60,000 train rows + 400 flight-disjoint val rows) with $0 GPU spend:
  1. ~45,000 non-overlapping 5-turn expert windows from ``rule4_ladder16_concise_stride1.jsonl``
     (random starting phase per flight, turn >= 4, stratified across Tiers 1-6, zero turn-0 oversampling).
  2. ~12,000 CPU-generated perturbed ``rule:4`` recovery windows (50% Mode A negative-velocity back-outs
     with ``closing_m_s < -0.05 m/s``, 50% Mode B lateral/attitude drift, missed/over-long braking,
     action-repeat bursts, tick jitter & jet drops across Tiers 1-6), strictly filtered to 100% verified
     ``rule:4`` strict-dockable states on train seeds only.
  3. ~2,500-3,000 length-capped UltraChat replay rows (every assistant turn <= 500 chars, complete turns
     never chopped mid-sentence) calibrated with the exact ``Qwen/Qwen3-4B-Instruct-2507`` tokenizer so
     under ``train_on_last_assistant_only: false``, SpaceBench = 88-92% and UltraChat = 8-12% of total
     unmasked assistant tokens, with max_seq_len <= 4,096 and 0 truncated rows.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacebench_dock import ffi  # noqa: E402
from spacebench_dock.prepare_sft_dataset import (  # noqa: E402
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_FRACTION,
    audit_contamination,
    flight_phase,
    split_flights_by_tier,
)
from spacebench_dock.window import (  # noqa: E402
    DEFAULT_SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION_SHA256,
    TIERS,
    encoding_code,
    format_system_prompt,
    require_non_eval_seeds,
    resolve_library_path,
    teacher_code,
    verify_library_sha256,
)

PULSE_LADDER: tuple[int, ...] = (7, 9, 12, 16, 22, 29, 38, 50, 67, 88, 117, 155, 206, 273, 362, 480)
COAST_LADDER: tuple[int, ...] = (0, 3, 5, 8, 14, 23, 39, 66, 110, 183, 306, 512, 856, 1431, 2392, 4000)
PULSE_SET: frozenset[int] = frozenset(PULSE_LADDER)
COAST_SET: frozenset[int] = frozenset(COAST_LADDER)

DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_EXPERT_JSONL = "/tmp/spacebench_datasets/rule4_ladder16_concise_stride1.jsonl"
DEFAULT_OUTPUT_DIR = "/tmp/spacebench_datasets/sft_v2_dense_recovery"
DEFAULT_MAX_SEQ_LEN = 4096
DEFAULT_MAX_ASSISTANT_CHARS = 500
DEFAULT_MIN_ASSISTANT_CHARS = 20
DEFAULT_WINDOW_TURNS = 5
MAX_RECOVERY_ROLLOUT_TURNS = 2500

# 4 retro jets (1, 5, 9, 13) * 400 N * 0.005 s / 12,000 kg = 0.00066667 m/s per tick.
_RETRO_DV_PER_TICK = (4.0 * 400.0 * 0.005) / 12000.0

_CLOSING_RE = re.compile(r"closing_m_s\s+([+-]?\d+(?:\.\d+)?)")
_RANGE_RE = re.compile(r"range_m\s+([+-]?\d+(?:\.\d+)?)")
_COAST_RE = re.compile(r"^coast\s+(0|[1-9][0-9]*)$")
_FIRE_RE = re.compile(r"^fire\s+((?:[0-9]|1[0-5]):(?:[1-9][0-9]*)(?:\s+(?:[0-9]|1[0-5]):(?:[1-9][0-9]*))*)\s+coast\s+(0|[1-9][0-9]*)$")

# Balanced Mode B thruster pairs from the SpaceBench Dock brief.
_LATERAL_PAIRS: tuple[tuple[int, int], ...] = ((10, 14), (11, 15), (2, 6), (3, 7))
_TORQUE_PAIRS: tuple[tuple[int, int], ...] = ((2, 7), (3, 6), (8, 13), (9, 12), (1, 4), (0, 5))
_RETRO_JETS: frozenset[int] = frozenset((1, 5, 9, 13))

# Worker-local tokenizer state (initialized once per worker process for fast parallel auditing).
_TOK_STATE: dict[str, Any] = {}


def is_valid_ladder16_action(action: str) -> bool:
    """Return True iff ``action`` strictly conforms to SpaceBench Dock ``ladder16`` grammar."""
    s = action.strip()
    if s != action or "\n" in s or not s:
        return False
    m_coast = _COAST_RE.match(s)
    if m_coast:
        c = int(m_coast.group(1))
        return c in COAST_SET and 1 <= c <= 4000
    m_fire = _FIRE_RE.match(s)
    if not m_fire:
        return False
    coast = int(m_fire.group(2))
    if coast not in COAST_SET:
        return False
    prev_jet = -1
    max_pulse = 0
    for token in m_fire.group(1).split():
        jet_s, ticks_s = token.split(":", 1)
        jet = int(jet_s)
        ticks = int(ticks_s)
        if jet <= prev_jet or not (0 <= jet <= 15):
            return False
        if ticks not in PULSE_SET:
            return False
        prev_jet = jet
        if ticks > max_pulse:
            max_pulse = ticks
    total = max_pulse + coast
    return 1 <= total <= 4000


def parse_closing_m_s(display: str) -> float | None:
    m = _CLOSING_RE.search(display)
    return float(m.group(1)) if m else None


def parse_range_m(display: str) -> float | None:
    m = _RANGE_RE.search(display)
    return float(m.group(1)) if m else None


def nearest_pulse(ticks: float) -> int:
    return min(PULSE_LADDER, key=lambda p: abs(p - ticks))


def jitter_ladder16_action(action: str, rng: random.Random) -> str:
    """Perturb a valid ladder16 action by ±1-2 ladder rungs or dropping one jet from a multi-jet burn."""
    s = action.strip()
    m_coast = _COAST_RE.match(s)
    if m_coast:
        c = int(m_coast.group(1))
        idx = COAST_LADDER.index(c)
        step = rng.choice((-2, -1, 1, 2))
        new_idx = max(1, min(len(COAST_LADDER) - 1, idx + step))
        return f"coast {COAST_LADDER[new_idx]}"
    m_fire = _FIRE_RE.match(s)
    if not m_fire:
        return "coast 110"
    pulses: list[tuple[int, int]] = []
    for tok in m_fire.group(1).split():
        j_s, t_s = tok.split(":", 1)
        pulses.append((int(j_s), int(t_s)))
    coast = int(m_fire.group(2))
    op = rng.choice(("drop_jet", "jitter_pulse", "jitter_coast"))
    if op == "drop_jet" and len(pulses) >= 2:
        drop_idx = rng.randrange(len(pulses))
        pulses = [p for i, p in enumerate(pulses) if i != drop_idx]
    elif op == "jitter_pulse":
        new_pulses: list[tuple[int, int]] = []
        for j, t in pulses:
            p_idx = PULSE_LADDER.index(t)
            step = rng.choice((-2, -1, 1, 2))
            new_t = PULSE_LADDER[max(0, min(len(PULSE_LADDER) - 1, p_idx + step))]
            new_pulses.append((j, new_t))
        pulses = new_pulses
    else:
        c_idx = COAST_LADDER.index(coast)
        step = rng.choice((-2, -1, 1, 2))
        coast = COAST_LADDER[max(0, min(len(COAST_LADDER) - 1, c_idx + step))]

    max_p = max(t for _, t in pulses)
    while max_p + coast > 4000 and coast > 0:
        c_idx = COAST_LADDER.index(coast)
        coast = COAST_LADDER[max(0, c_idx - 1)]
    pulse_str = " ".join(f"{j}:{t}" for j, t in sorted(pulses))
    cand = f"fire {pulse_str} coast {coast}"
    return cand if is_valid_ladder16_action(cand) else "coast 110"


def _apply_mode_a_perturbation(
    twin: ffi.Flight,
    disp: str,
    last_act: str | None,
    curr_act: str,
    enc: int,
    rng: random.Random,
) -> tuple[bool, str]:
    """Perturb twin into a negative-velocity back-out state (closing_m_s < -0.05 m/s)."""
    c_now = parse_closing_m_s(disp)
    if c_now is None:
        c_now = 0.2

    # 25% of the time when current/last action fires retro jets, repeat it to mimic SFT-v1 repeat collapse.
    used_submode = "a1_retro_overshoot"
    repeat_src = curr_act if any(f"{j}:" in curr_act for j in _RETRO_JETS) else (
        last_act if (last_act and any(f"{j}:" in last_act for j in _RETRO_JETS)) else None
    )
    if repeat_src is not None and rng.random() < 0.30:
        used_submode = "a2_braking_repeat_backout"
        for _ in range(rng.randint(2, 4)):
            if twin.step(repeat_src, enc).outcome != 0:
                return False, used_submode
            c_check = parse_closing_m_s(twin.display())
            if c_check is not None and c_check < -0.08:
                break

    # Check current closing velocity; apply physics-calibrated retro pulses if still >= -0.06 m/s.
    d_mid = twin.display()
    c_mid = parse_closing_m_s(d_mid)
    if c_mid is None:
        return False, used_submode
    if c_mid >= -0.06:
        target_neg = rng.uniform(0.08, 0.55)
        need_dv = max(0.08, c_mid + target_neg)
        rem_ticks = need_dv / _RETRO_DV_PER_TICK
        for _ in range(3):
            if rem_ticks <= 0:
                break
            p = nearest_pulse(min(480.0, max(16.0, rem_ticks)))
            rem_ticks -= p
            c_coast = rng.choice((14, 23, 39, 66, 110))
            if twin.step(f"fire 1:{p} 5:{p} 9:{p} 13:{p} coast {c_coast}", enc).outcome != 0:
                return False, used_submode

    # Optionally add one coast turn (~40%) so the chaser genuinely drifts backward before recovery starts.
    if rng.random() < 0.40:
        c_drift = rng.choice((66, 110, 183))
        if twin.step(f"coast {c_drift}", enc).outcome != 0:
            return False, used_submode

    c_final = parse_closing_m_s(twin.display())
    return (c_final is not None and c_final < -0.05), used_submode


def _apply_mode_b_perturbation(
    twin: ffi.Flight,
    last_act: str | None,
    curr_act: str,
    enc: int,
    rng: random.Random,
) -> tuple[bool, str]:
    """Perturb twin with lateral/attitude drift, missed braking, repeat bursts, or tick jitter/jet drops."""
    r = rng.random()
    if r < 0.25 and last_act is not None:
        submode = "b1_repeat_burst"
        for _ in range(rng.randint(2, 4)):
            if twin.step(last_act, enc).outcome != 0:
                return False, submode
        return True, submode
    if r < 0.45:
        submode = "b2_missed_braking_coast"
        c_coast = rng.choice((110, 183, 306, 512))
        if twin.step(f"coast {c_coast}", enc).outcome != 0:
            return False, submode
        return True, submode
    if r < 0.65:
        submode = "b3_lateral_drift"
        j0, j1 = rng.choice(_LATERAL_PAIRS)
        p = rng.choice((38, 50, 67, 88, 117, 155))
        c_coast = rng.choice((39, 66, 110, 183))
        if twin.step(f"fire {j0}:{p} {j1}:{p} coast {c_coast}", enc).outcome != 0:
            return False, submode
        return True, submode
    if r < 0.80:
        submode = "b4_attitude_drift"
        j0, j1 = rng.choice(_TORQUE_PAIRS)
        p = rng.choice((16, 22, 29, 38, 50, 67))
        c_coast = rng.choice((39, 66, 110))
        if twin.step(f"fire {j0}:{p} {j1}:{p} coast {c_coast}", enc).outcome != 0:
            return False, submode
        return True, submode

    submode = "b5_tick_jitter_jet_drop"
    n_steps = rng.randint(1, 2)
    act = curr_act
    for _ in range(n_steps):
        pert = jitter_ladder16_action(act, rng)
        if twin.step(pert, enc).outcome != 0:
            return False, submode
        act = pert
    return True, submode


def _rollout_strict_recovery_window(
    twin: ffi.Flight,
    system_text: str,
    t_kind: int,
    t_param: int,
    enc: int,
    window_turns: int = DEFAULT_WINDOW_TURNS,
) -> list[dict[str, str]] | None:
    """Roll out ``rule:4`` to completion from perturbed ``twin``; return 5-turn window iff strictly docked."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_text}]
    turns_recorded = 0
    for _ in range(MAX_RECOVERY_ROLLOUT_TURNS):
        disp = twin.display()
        try:
            act = twin.teacher_action(t_kind, t_param, enc)
        except ffi.SpaceBenchError as exc:
            if exc.status == ffi.SB_ERR_NO_REFERENCE:
                return None
            raise
        if turns_recorded < window_turns:
            if not is_valid_ladder16_action(act):
                return None
            messages.append({"role": "user", "content": disp})
            messages.append({"role": "assistant", "content": act})
            turns_recorded += 1
        step = twin.step(act, enc)
        if step.outcome != 0:
            break
    if turns_recorded < window_turns:
        return None
    if not twin.metrics().strict_success:
        return None
    return messages


def _recovery_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Generate Mode A and Mode B verified strict-dockable recovery windows for one worker shard."""
    worker_id: int = task["worker_id"]
    lib_path: str = task["lib_path"]
    flights: list[tuple[int, int]] = task["flights"]
    quota_a_by_tier: dict[int, int] = dict(task["quota_a_by_tier"])
    quota_b_by_tier: dict[int, int] = dict(task["quota_b_by_tier"])
    split_seed: int = task["split_seed"]
    encoding_name: str = task["encoding_name"]

    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding_name)
    spec = teacher_code("rule4")
    assert spec is not None
    t_kind, t_param = spec

    rng = random.Random(f"{split_seed}:recovery_worker:{worker_id}")
    rows: list[dict[str, Any]] = []
    got_a: dict[int, int] = defaultdict(int)
    got_b: dict[int, int] = defaultdict(int)
    attempts_a = 0
    attempts_b = 0
    submode_counts: Counter[str] = Counter()
    flights_processed = 0

    by_tier: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for tier, seed in flights:
        by_tier[tier].append((tier, seed))
    for tier in by_tier:
        rng.shuffle(by_tier[tier])

    for tier in sorted(by_tier):
        need_a = quota_a_by_tier.get(tier, 0)
        need_b = quota_b_by_tier.get(tier, 0)
        if need_a <= 0 and need_b <= 0:
            continue
        tier_flights = by_tier[tier]
        # Pass over flights (with a second randomized pass if needed to hit exact quota).
        for pass_idx in range(3):
            if got_a[tier] >= need_a and got_b[tier] >= need_b:
                break
            order = list(tier_flights)
            if pass_idx > 0:
                rng.shuffle(order)
            for _, seed in order:
                if got_a[tier] >= need_a and got_b[tier] >= need_b:
                    break
                flights_processed += 1
                if flights_processed % 150 == 0:
                    print(
                        f"[recovery w{worker_id}] flights={flights_processed} tier={tier} "
                        f"got_a={sum(got_a.values())} got_b={sum(got_b.values())}",
                        flush=True,
                    )
                rem_a = need_a - got_a[tier]
                rem_b = need_b - got_b[tier]
                # Choose 4-8 anchor turns across approach, hold neighborhoods, and near-field.
                n_anchors = min(8, max(3, rem_a + rem_b))
                # Span early/mid/late approach turns; base flight stops once last anchor passes.
                anchor_pool = list(range(10, 230))
                anchors = sorted(rng.sample(anchor_pool, n_anchors))
                max_anchor = anchors[-1]

                flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
                try:
                    brief = flight.brief(enc)
                    system_text = format_system_prompt(brief, DEFAULT_SYSTEM_INSTRUCTION)
                    last_act: str | None = None
                    anchor_pos = 0
                    for turn_idx in range(max_anchor + 1):
                        if got_a[tier] >= need_a and got_b[tier] >= need_b:
                            break
                        disp = flight.display()
                        try:
                            curr_act = flight.teacher_action(t_kind, t_param, enc)
                        except ffi.SpaceBenchError:
                            break

                        if anchor_pos < len(anchors) and turn_idx == anchors[anchor_pos]:
                            anchor_pos += 1
                            need_a_now = got_a[tier] < need_a
                            need_b_now = got_b[tier] < need_b
                            if need_a_now and need_b_now:
                                # Prioritize Mode A near hold/approach zones, balance overall 50/50.
                                choose_a = (got_a[tier] <= got_b[tier])
                            else:
                                choose_a = need_a_now

                            twin = flight.clone()
                            try:
                                if choose_a:
                                    attempts_a += 1
                                    ok, submode = _apply_mode_a_perturbation(twin, disp, last_act, curr_act, enc, rng)
                                else:
                                    attempts_b += 1
                                    ok, submode = _apply_mode_b_perturbation(twin, last_act, curr_act, enc, rng)
                                if ok:
                                    start_disp = twin.display()
                                    start_closing = parse_closing_m_s(start_disp)
                                    start_range = parse_range_m(start_disp)
                                    if choose_a and (start_closing is None or start_closing >= -0.05):
                                        ok = False
                                    if ok:
                                        msgs = _rollout_strict_recovery_window(
                                            twin, system_text, t_kind, t_param, enc, DEFAULT_WINDOW_TURNS
                                        )
                                        if msgs is not None:
                                            rows.append(
                                                {
                                                    "messages": msgs,
                                                    "tier": tier,
                                                    "seed": seed,
                                                    "turn": turn_idx,
                                                    "source": "spacebench_recovery",
                                                    "recovery_mode": "mode_a_neg_vel_backout" if choose_a else "mode_b_drift_jitter",
                                                    "recovery_submode": submode,
                                                    "start_closing_m_s": round(start_closing, 4) if start_closing is not None else None,
                                                    "start_range_m": round(start_range, 4) if start_range is not None else None,
                                                }
                                            )
                                            submode_counts[submode] += 1
                                            if choose_a:
                                                got_a[tier] += 1
                                            else:
                                                got_b[tier] += 1
                            finally:
                                twin.close()

                        last_act = curr_act
                        step = flight.step(curr_act, enc)
                        if step.outcome != 0:
                            break
                finally:
                    flight.close()

    return {
        "worker_id": worker_id,
        "rows": rows,
        "got_a": dict(got_a),
        "got_b": dict(got_b),
        "attempts_a": attempts_a,
        "attempts_b": attempts_b,
        "submode_counts": dict(submode_counts),
        "flights_processed": flights_processed,
    }


def _distribute_int(total: int, weights: Sequence[float]) -> list[int]:
    """Deterministically allocate ``total`` integers proportionally to ``weights`` summing exactly to ``total``."""
    s = sum(weights)
    raw = [total * w / s for w in weights]
    base = [int(math.floor(x)) for x in raw]
    rem = total - sum(base)
    order = sorted(range(len(weights)), key=lambda i: (raw[i] - base[i], -i), reverse=True)
    for idx in order[:rem]:
        base[idx] += 1
    return base


def extract_non_overlapping_expert_windows(
    expert_jsonl: Path,
    *,
    expert_target: int,
    val_target: int,
    val_fraction: float,
    split_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[tuple[int, int]], set[tuple[int, int]], dict[str, Any]]:
    """Extract non-overlapping 5-turn expert windows (turn >= 4, random per-flight phase in 0..4)."""
    # Pass 1: discover all flights & verify seed isolation.
    flights: set[tuple[int, int]] = set()
    total_input_rows = 0
    with open(expert_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            total_input_rows += 1
            flights.add((int(row["tier"]), int(row["seed"])))

    require_non_eval_seeds([seed for _, seed in flights])
    train_flights, val_flights = split_flights_by_tier(flights, val_fraction=val_fraction, split_seed=split_seed)
    # Random per-flight phase in {0, 1, 2, 3, 4} so opening turns 0-4 (coast 306) are NOT oversampled.
    phases = {fl: flight_phase(fl[0], fl[1], DEFAULT_WINDOW_TURNS, split_seed) for fl in flights}

    train_by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)
    val_by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_turn_spans: set[tuple[int, int, int]] = set()

    # Pass 2: collect non-overlapping 5-turn windows (turn >= 4 and (turn - 4 - phase) % 5 == 0).
    with open(expert_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tier = int(row["tier"])
            seed = int(row["seed"])
            turn = int(row["turn"])
            if turn < DEFAULT_WINDOW_TURNS - 1:
                continue
            key = (tier, seed)
            if (turn - (DEFAULT_WINDOW_TURNS - 1) - phases[key]) % DEFAULT_WINDOW_TURNS != 0:
                continue
            msgs = row["messages"]
            if len(msgs) != 1 + 2 * DEFAULT_WINDOW_TURNS:
                continue
            # Assert non-overlapping turn coverage within each flight.
            for covered_t in range(turn - DEFAULT_WINDOW_TURNS + 1, turn + 1):
                span_key = (tier, seed, covered_t)
                if span_key in seen_turn_spans:
                    raise AssertionError(f"overlapping expert turn detected: {span_key}")
                seen_turn_spans.add(span_key)
            out_row = {
                "messages": msgs,
                "tier": tier,
                "seed": seed,
                "turn": turn,
                "source": "spacebench_expert",
                "recovery_mode": None,
                "recovery_submode": None,
                "start_closing_m_s": None,
                "start_range_m": None,
            }
            if key in val_flights:
                val_by_tier[tier].append(out_row)
            else:
                train_by_tier[tier].append(out_row)

    # Stratified equal-per-tier subsampling to exact expert_target & val_target.
    tiers_present = sorted(train_by_tier.keys())
    train_quotas = _distribute_int(expert_target, [1.0] * len(tiers_present))
    expert_train_rows: list[dict[str, Any]] = []
    for tier, quota in zip(tiers_present, train_quotas, strict=True):
        pool = train_by_tier[tier]
        if len(pool) < quota:
            raise ValueError(f"tier {tier} has only {len(pool)} non-overlapping expert windows, need {quota}")
        rng = random.Random(f"{split_seed}:expert_tier:{tier}")
        rng.shuffle(pool)
        expert_train_rows.extend(pool[:quota])

    val_tiers = sorted(val_by_tier.keys())
    val_quotas = _distribute_int(val_target, [1.0] * len(val_tiers))
    val_rows: list[dict[str, Any]] = []
    for tier, quota in zip(val_tiers, val_quotas, strict=True):
        pool = val_by_tier[tier]
        if len(pool) < quota:
            raise ValueError(f"val tier {tier} has only {len(pool)} non-overlapping windows, need {quota}")
        rng = random.Random(f"{split_seed}:val_tier:{tier}")
        rng.shuffle(pool)
        val_rows.extend(pool[:quota])

    stats = {
        "total_input_rows": total_input_rows,
        "total_flights": len(flights),
        "train_flights": len(train_flights),
        "val_flights": len(val_flights),
        "candidate_non_overlapping_train_by_tier": {f"tier{t}": len(train_by_tier[t]) for t in tiers_present},
        "selected_expert_train_by_tier": {f"tier{t}": q for t, q in zip(tiers_present, train_quotas, strict=True)},
        "selected_val_by_tier": {f"tier{t}": q for t, q in zip(val_tiers, val_quotas, strict=True)},
        "turn4_opening_windows_in_expert_train": sum(1 for r in expert_train_rows if r["turn"] == 4),
    }
    return expert_train_rows, val_rows, train_flights, val_flights, stats


def generate_recovery_windows(
    train_flights: set[tuple[int, int]],
    *,
    lib_path: str,
    mode_a_target: int,
    mode_b_target: int,
    split_seed: int,
    workers: int,
    encoding_name: str = "ladder16",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate strict-dockable CPU perturbed recovery windows in parallel on train_flights ONLY."""
    require_non_eval_seeds([seed for _, seed in train_flights])
    if mode_a_target == 0 and mode_b_target == 0:
        return [], {"mode_a_rows": 0, "mode_b_rows": 0, "total_rows": 0}

    # Tier weights: emphasize Tiers 2-6 (where SFT-v1 scored 0/50) while still covering Tier 1 cleanly.
    tier_weights = [0.12, 0.176, 0.176, 0.176, 0.176, 0.176]
    a_by_tier = {t: q for t, q in zip(TIERS, _distribute_int(mode_a_target, tier_weights), strict=True)}
    b_by_tier = {t: q for t, q in zip(TIERS, _distribute_int(mode_b_target, tier_weights), strict=True)}

    # Partition flights across workers by tier so every worker has disjoint flights.
    sorted_flights = sorted(train_flights)
    rng = random.Random(f"{split_seed}:shard_flights")
    by_tier: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for fl in sorted_flights:
        by_tier[fl[0]].append(fl)
    for t in by_tier:
        rng.shuffle(by_tier[t])

    n_workers = max(1, workers)
    worker_flights: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
    worker_qa: list[dict[int, int]] = [{} for _ in range(n_workers)]
    worker_qb: list[dict[int, int]] = [{} for _ in range(n_workers)]
    for t in TIERS:
        t_fl = by_tier.get(t, [])
        qa_split = _distribute_int(a_by_tier[t], [1.0] * n_workers)
        qb_split = _distribute_int(b_by_tier[t], [1.0] * n_workers)
        for w in range(n_workers):
            worker_flights[w].extend(t_fl[w::n_workers])
            worker_qa[w][t] = qa_split[w]
            worker_qb[w][t] = qb_split[w]

    tasks = [
        {
            "worker_id": w,
            "lib_path": lib_path,
            "flights": worker_flights[w],
            "quota_a_by_tier": worker_qa[w],
            "quota_b_by_tier": worker_qb[w],
            "split_seed": split_seed,
            "encoding_name": encoding_name,
        }
        for w in range(n_workers)
    ]

    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    got_a: Counter[int] = Counter()
    got_b: Counter[int] = Counter()
    attempts_a = 0
    attempts_b = 0
    submodes: Counter[str] = Counter()
    flights_processed = 0

    if n_workers == 1:
        results = [_recovery_worker(tasks[0])]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_recovery_worker, tasks))

    for res in results:
        rows.extend(res["rows"])
        for t, c in res["got_a"].items():
            got_a[int(t)] += int(c)
        for t, c in res["got_b"].items():
            got_b[int(t)] += int(c)
        attempts_a += int(res["attempts_a"])
        attempts_b += int(res["attempts_b"])
        submodes.update(res["submode_counts"])
        flights_processed += int(res["flights_processed"])

    elapsed = time.monotonic() - t0
    mode_a_actual = sum(got_a.values())
    mode_b_actual = sum(got_b.values())
    if mode_a_actual != mode_a_target or mode_b_actual != mode_b_target:
        raise RuntimeError(
            f"recovery generation fell short: mode_a={mode_a_actual}/{mode_a_target}, mode_b={mode_b_actual}/{mode_b_target}"
        )

    stats = {
        "mode_a_rows": mode_a_actual,
        "mode_b_rows": mode_b_actual,
        "total_rows": len(rows),
        "mode_a_attempts": attempts_a,
        "mode_b_attempts": attempts_b,
        "mode_a_acceptance_rate": round(mode_a_actual / max(1, attempts_a), 4),
        "mode_b_acceptance_rate": round(mode_b_actual / max(1, attempts_b), 4),
        "mode_a_by_tier": {f"tier{t}": got_a[t] for t in TIERS},
        "mode_b_by_tier": {f"tier{t}": got_b[t] for t in TIERS},
        "submode_counts": dict(sorted(submodes.items())),
        "flights_processed": flights_processed,
        "elapsed_s": round(elapsed, 2),
    }
    return rows, stats


def _init_tokenizer_worker(tok_path: str, cfg_path: str) -> None:
    from jinja2 import Environment
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    tmpl = Environment().from_string(cfg["chat_template"])
    resp_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
    eos_id = tok.encode("<|im_end|>", add_special_tokens=False).ids[0]
    _TOK_STATE.clear()
    _TOK_STATE.update({"tok": tok, "tmpl": tmpl, "resp_ids": resp_ids, "eos_id": eos_id})


def _count_row_tokens_single(messages: Sequence[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Return (total_seq_tokens, unmasked_incl_marker, unmasked_content_plus_eos, num_spans)."""
    tok = _TOK_STATE["tok"]
    tmpl = _TOK_STATE["tmpl"]
    resp_ids: list[int] = _TOK_STATE["resp_ids"]
    eos_id: int = _TOK_STATE["eos_id"]

    rendered = tmpl.render(messages=messages, add_generation_prompt=False, tools=None)
    ids: list[int] = tok.encode(rendered, add_special_tokens=False).ids
    m = len(resp_ids)
    n = len(ids)
    incl = 0
    excl = 0
    spans = 0
    i = 0
    while i <= n - m:
        if ids[i] == resp_ids[0] and ids[i : i + m] == resp_ids:
            end = -1
            for k in range(i + m, n):
                if ids[k] == eos_id:
                    end = k
                    break
            if end != -1:
                incl += end - i + 1
                excl += end - (i + m) + 1
                spans += 1
                i = end + 1
                continue
        i += 1
    return n, incl, excl, spans


def _tokenize_chunk_worker(chunk: list[list[dict[str, Any]]]) -> list[tuple[int, int, int, int]]:
    return [_count_row_tokens_single(msgs) for msgs in chunk]


def resolve_qwen3_tokenizer_files(model_id: str) -> tuple[str, str]:
    from huggingface_hub import hf_hub_download

    tok_path = hf_hub_download(model_id, "tokenizer.json")
    cfg_path = hf_hub_download(model_id, "tokenizer_config.json")
    return tok_path, cfg_path


def tokenize_rows_parallel(
    rows: Sequence[dict[str, Any]],
    *,
    tok_path: str,
    cfg_path: str,
    workers: int,
) -> list[tuple[int, int, int, int]]:
    """Compute exact Qwen3 (seq_len, unmasked_incl_marker, unmasked_content_eos, spans) for every row."""
    if not rows:
        return []
    n_workers = max(1, workers)
    msgs_list = [r["messages"] for r in rows]
    if n_workers == 1 or len(rows) < 400:
        _init_tokenizer_worker(tok_path, cfg_path)
        return [_count_row_tokens_single(m) for m in msgs_list]
    chunk_size = max(250, math.ceil(len(msgs_list) / (n_workers * 4)))
    chunks = [msgs_list[i : i + chunk_size] for i in range(0, len(msgs_list), chunk_size)]
    out: list[tuple[int, int, int, int]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_tokenizer_worker,
        initargs=(tok_path, cfg_path),
    ) as pool:
        for res in pool.map(_tokenize_chunk_worker, chunks):
            out.extend(res)
    return out


def load_clean_ultrachat_candidates(
    *,
    max_assistant_chars: int = DEFAULT_MAX_ASSISTANT_CHARS,
    min_assistant_chars: int = DEFAULT_MIN_ASSISTANT_CHARS,
    parquet_glob: str | None = None,
) -> list[dict[str, Any]]:
    """Load clean, complete-turn UltraChat train_sft rows where every assistant turn is <= max_assistant_chars."""
    import pyarrow.parquet as pq

    if parquet_glob is None:
        cache_dir = os.path.expanduser("~/.cache/huggingface/hub/datasets--HuggingFaceH4--ultrachat_200k")
        parquet_files = sorted(glob.glob(cache_dir + "/**/train_sft-*.parquet", recursive=True))
    else:
        parquet_files = sorted(glob.glob(parquet_glob, recursive=True))
    if not parquet_files:
        raise FileNotFoundError(
            "No cached HuggingFaceH4/ultrachat_200k train_sft parquet files found; download train_sft first."
        )

    full_candidates: list[dict[str, Any]] = []
    prefix_candidates: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for pf_path in parquet_files:
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
            for msgs in batch.column("messages").to_pylist():
                if not msgs or len(msgs) < 2:
                    continue
                clean: list[dict[str, str]] = []
                idx = 0
                while idx + 1 < len(msgs):
                    u, a = msgs[idx], msgs[idx + 1]
                    if u.get("role") != "user" or a.get("role") != "assistant":
                        break
                    uc = str(u.get("content") or "").strip()
                    ac = str(a.get("content") or "").strip()
                    if len(uc) < 5 or not (min_assistant_chars <= len(ac) <= max_assistant_chars):
                        break
                    if "<|im_start|>" in uc or "<|im_end|>" in uc or "<|im_start|>" in ac or "<|im_end|>" in ac:
                        clean = []
                        break
                    clean.append({"role": "user", "content": uc})
                    clean.append({"role": "assistant", "content": ac})
                    idx += 2
                if not clean:
                    continue
                is_full = len(clean) == len(msgs)
                h = hashlib.sha256(json.dumps(clean, ensure_ascii=True).encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                row = {
                    "messages": clean,
                    "tier": None,
                    "seed": None,
                    "turn": None,
                    "source": "replay",
                    "recovery_mode": None,
                    "recovery_submode": None,
                    "start_closing_m_s": None,
                    "start_range_m": None,
                    "_is_full": is_full,
                    "_n_turns": len(clean) // 2,
                }
                if is_full:
                    full_candidates.append(row)
                else:
                    prefix_candidates.append(row)

    return full_candidates + prefix_candidates


def calibrate_ultrachat_replay(
    candidates: list[dict[str, Any]],
    *,
    spacebench_unmasked_incl: int,
    spacebench_unmasked_excl: int,
    target_share: float,
    min_share: float,
    max_share: float,
    target_row_min: int,
    target_row_max: int,
    max_seq_len: int,
    tok_path: str,
    cfg_path: str,
    workers: int,
    split_seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]], dict[str, Any]]:
    """Select clean <=500-char UltraChat rows hitting target_share (within [min_share, max_share])."""
    tok_stats = tokenize_rows_parallel(candidates, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    valid: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    for row, st in zip(candidates, tok_stats, strict=True):
        seq_len, incl, excl, spans = st
        if seq_len <= max_seq_len and spans == row["_n_turns"] and incl > 0 and excl > 0:
            valid.append((row, st))

    # Target exact unmasked token budget so replay / (spacebench + replay) == target_share.
    target_replay_incl = int(round(spacebench_unmasked_incl * target_share / (1.0 - target_share)))
    # Target mean tokens/row so row count lands inside [target_row_min, target_row_max] (e.g. ~2,750 rows).
    desired_mid_rows = (target_row_min + target_row_max) / 2.0
    desired_tok_per_row = target_replay_incl / max(1.0, desired_mid_rows)

    # Prefer full complete multi-turn conversations first, then clean prefixes, prioritizing rows near desired_tok_per_row
    # with deterministic tie-breaking jitter so we keep high topical diversity.
    rng = random.Random(f"{split_seed}:replay_select")
    # Partition into multi-turn (>=3 turns, >=2 turns) and single-turn pools, shuffled deterministically.
    high_tok = [(r, st) for r, st in valid if st[1] >= desired_tok_per_row * 0.85]
    mid_tok = [(r, st) for r, st in valid if desired_tok_per_row * 0.55 <= st[1] < desired_tok_per_row * 0.85]
    low_tok = [(r, st) for r, st in valid if st[1] < desired_tok_per_row * 0.55]

    for bucket in (high_tok, mid_tok, low_tok):
        # Full conversations first within each bucket, deterministically shuffled within full vs prefix.
        full_part = [x for x in bucket if x[0]["_is_full"]]
        pref_part = [x for x in bucket if not x[0]["_is_full"]]
        rng.shuffle(full_part)
        rng.shuffle(pref_part)
        bucket[:] = full_part + pref_part

    # Greedily mix from high_tok / mid_tok / low_tok to hit BOTH target_replay_incl AND [target_row_min, target_row_max].
    selected: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    acc_incl = 0
    acc_excl = 0
    hi_i = mid_i = lo_i = 0

    while acc_incl < target_replay_incl:
        rem_tok = target_replay_incl - acc_incl
        rem_rows_target = max(1, int(round(desired_mid_rows)) - len(selected))
        need_per_row = rem_tok / rem_rows_target

        pick = None
        if need_per_row >= desired_tok_per_row * 0.90 and hi_i < len(high_tok):
            pick = high_tok[hi_i]
            hi_i += 1
        elif need_per_row >= desired_tok_per_row * 0.55 and mid_i < len(mid_tok):
            pick = mid_tok[mid_i]
            mid_i += 1
        elif lo_i < len(low_tok):
            pick = low_tok[lo_i]
            lo_i += 1
        elif mid_i < len(mid_tok):
            pick = mid_tok[mid_i]
            mid_i += 1
        elif hi_i < len(high_tok):
            pick = high_tok[hi_i]
            hi_i += 1
        else:
            break

        selected.append(pick)
        acc_incl += pick[1][1]
        acc_excl += pick[1][2]

    share_incl = acc_incl / max(1, spacebench_unmasked_incl + acc_incl)
    share_excl = acc_excl / max(1, spacebench_unmasked_excl + acc_excl)
    if not (min_share <= share_incl <= max_share):
        raise RuntimeError(
            f"calibrated replay share (include_marker=True) {share_incl:.4f} outside [{min_share}, {max_share}]"
        )
    if not (min_share <= share_excl <= max_share):
        raise RuntimeError(
            f"calibrated replay share (content+eos) {share_excl:.4f} outside [{min_share}, {max_share}]"
        )

    out_rows: list[dict[str, Any]] = []
    out_stats: list[tuple[int, int, int, int]] = []
    n_full = 0
    max_asst_chars_seen = 0
    for row, st in selected:
        if row["_is_full"]:
            n_full += 1
        for m in row["messages"]:
            if m["role"] == "assistant":
                max_asst_chars_seen = max(max_asst_chars_seen, len(m["content"]))
        clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
        out_rows.append(clean_row)
        out_stats.append(st)

    cal_info = {
        "candidates_total": len(candidates),
        "candidates_valid_le_max_seq": len(valid),
        "selected_rows": len(out_rows),
        "selected_full_conversations": n_full,
        "selected_clean_prefix_conversations": len(out_rows) - n_full,
        "max_assistant_turn_chars": max_asst_chars_seen,
        "target_replay_unmasked_incl": target_replay_incl,
        "actual_replay_unmasked_incl": acc_incl,
        "actual_replay_unmasked_excl": acc_excl,
        "replay_share_incl_marker": round(share_incl, 5),
        "replay_share_content_eos": round(share_excl, 5),
        "spacebench_share_incl_marker": round(1.0 - share_incl, 5),
        "spacebench_share_content_eos": round(1.0 - share_excl, 5),
    }
    return out_rows, out_stats, cal_info


def verify_spacebench_rows(rows: Sequence[dict[str, Any]], *, label: str) -> dict[str, Any]:
    """Audit grammar validity, 5-turn structure, system prompt SHA-256, and Mode A closing_m_s < -0.05."""
    invalid_actions = 0
    bad_sys = 0
    bad_turns = 0
    mode_a_count = 0
    mode_a_neg_ok = 0
    total_assistant_turns = 0
    coast_306_turns = 0

    for row in rows:
        msgs = row["messages"]
        if len(msgs) != 1 + 2 * DEFAULT_WINDOW_TURNS or msgs[0]["role"] != "system":
            bad_turns += 1
        sys_txt = str(msgs[0]["content"])
        if not sys_txt.rstrip().endswith(DEFAULT_SYSTEM_INSTRUCTION):
            bad_sys += 1
        for idx in range(1, len(msgs), 2):
            if msgs[idx]["role"] != "user" or msgs[idx + 1]["role"] != "assistant":
                bad_turns += 1
            act = str(msgs[idx + 1]["content"])
            total_assistant_turns += 1
            if not is_valid_ladder16_action(act):
                invalid_actions += 1
            if act == "coast 306":
                coast_306_turns += 1
        if row.get("recovery_mode") == "mode_a_neg_vel_backout":
            mode_a_count += 1
            c0 = parse_closing_m_s(str(msgs[1]["content"]))
            if c0 is not None and c0 < -0.05:
                mode_a_neg_ok += 1

    if invalid_actions or bad_sys or bad_turns or (mode_a_count != mode_a_neg_ok):
        raise AssertionError(
            f"{label} verification failed: invalid_actions={invalid_actions}, bad_sys={bad_sys}, "
            f"bad_turns={bad_turns}, mode_a_neg_ok={mode_a_neg_ok}/{mode_a_count}"
        )
    return {
        "rows": len(rows),
        "total_assistant_turns": total_assistant_turns,
        "invalid_actions": invalid_actions,
        "bad_system_prompts": bad_sys,
        "bad_turn_structures": bad_turns,
        "mode_a_verified_neg_vel": f"{mode_a_neg_ok}/{mode_a_count}",
        "coast_306_turn_fraction": round(coast_306_turns / max(1, total_assistant_turns), 5),
    }


def summarize_token_stats(
    rows: Sequence[dict[str, Any]],
    stats: Sequence[tuple[int, int, int, int]],
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    """Summarize exact Qwen3 sequence lengths and unmasked assistant token distributions by source."""
    by_src: dict[str, dict[str, Any]] = {}
    overall_max_seq = 0
    truncated = 0
    zero_span = 0

    groups: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for row, st in zip(rows, stats, strict=True):
        groups[str(row["source"])].append(st)
        seq_len, incl, excl, spans = st
        if seq_len > overall_max_seq:
            overall_max_seq = seq_len
        if seq_len > max_seq_len:
            truncated += 1
        if spans == 0 or incl == 0:
            zero_span += 1

    total_incl = sum(st[1] for st in stats)
    total_excl = sum(st[2] for st in stats)
    for src, items in sorted(groups.items()):
        n = len(items)
        seq_lens = [x[0] for x in items]
        incls = [x[1] for x in items]
        excls = [x[2] for x in items]
        spans = [x[3] for x in items]
        by_src[src] = {
            "rows": n,
            "seq_len_mean": round(sum(seq_lens) / n, 2),
            "seq_len_max": max(seq_lens),
            "unmasked_incl_mean": round(sum(incls) / n, 2),
            "unmasked_incl_total": sum(incls),
            "unmasked_incl_share": round(sum(incls) / max(1, total_incl), 5),
            "unmasked_excl_mean": round(sum(excls) / n, 2),
            "unmasked_excl_total": sum(excls),
            "unmasked_excl_share": round(sum(excls) / max(1, total_excl), 5),
            "spans_mean": round(sum(spans) / n, 2),
            "spans_min": min(spans),
            "spans_max": max(spans),
        }

    sb_incl = sum(v["unmasked_incl_total"] for k, v in by_src.items() if k.startswith("spacebench"))
    sb_excl = sum(v["unmasked_excl_total"] for k, v in by_src.items() if k.startswith("spacebench"))
    sb_rows = sum(v["rows"] for k, v in by_src.items() if k.startswith("spacebench"))
    rp_incl = by_src.get("replay", {}).get("unmasked_incl_total", 0)
    rp_excl = by_src.get("replay", {}).get("unmasked_excl_total", 0)

    if truncated > 0 or zero_span > 0:
        raise AssertionError(f"token audit failed: truncated={truncated}, zero_span={zero_span}")

    return {
        "max_seq_len_limit": max_seq_len,
        "observed_max_seq_len": overall_max_seq,
        "truncated_rows": truncated,
        "zero_span_rows": zero_span,
        "total_unmasked_incl_marker": total_incl,
        "total_unmasked_content_eos": total_excl,
        "spacebench_rows": sb_rows,
        "spacebench_mean_unmasked_incl": round(sb_incl / max(1, sb_rows), 2),
        "spacebench_mean_unmasked_excl": round(sb_excl / max(1, sb_rows), 2),
        "spacebench_share_incl_marker": round(sb_incl / max(1, total_incl), 5),
        "spacebench_share_content_eos": round(sb_excl / max(1, total_excl), 5),
        "replay_share_incl_marker": round(rp_incl / max(1, total_incl), 5),
        "replay_share_content_eos": round(rp_excl / max(1, total_excl), 5),
        "by_source": by_src,
    }


def build_sft_v2_dataset(
    *,
    expert_jsonl: Path,
    output_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    expert_target: int = 45000,
    recovery_mode_a_target: int = 6000,
    recovery_mode_b_target: int = 6000,
    val_target: int = 400,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    target_replay_share: float = 0.10,
    min_replay_share: float = 0.08,
    max_replay_share: float = 0.12,
    replay_row_min: int = 2500,
    replay_row_max: int = 3000,
    max_assistant_chars: int = DEFAULT_MAX_ASSISTANT_CHARS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    workers: int = 4,
    check_eval_displays: bool = True,
) -> dict[str, Any]:
    """Build, audit, and write ``train.jsonl``, ``test.jsonl``, and ``dataset_meta.json``."""
    t_start = time.monotonic()
    lib_path = resolve_library_path()
    lib_sha = verify_library_sha256(lib_path)
    tok_path, cfg_path = resolve_qwen3_tokenizer_files(model_id)
    print(f"[sft-v2] verified FFI sha256={lib_sha[:16]}... | tokenizer={model_id}", flush=True)

    # 1. Extract non-overlapping 5-turn expert windows + flight-disjoint validation windows.
    t1 = time.monotonic()
    expert_rows, val_rows, train_flights, val_flights, expert_stats = extract_non_overlapping_expert_windows(
        expert_jsonl,
        expert_target=expert_target,
        val_target=val_target,
        val_fraction=val_fraction,
        split_seed=split_seed,
    )
    print(
        f"[sft-v2] extracted {len(expert_rows)} expert train + {len(val_rows)} val non-overlapping 5-turn windows "
        f"in {time.monotonic() - t1:.1f}s (turn4 opening={expert_stats['turn4_opening_windows_in_expert_train']})",
        flush=True,
    )

    # 2. Generate CPU perturbed rule:4 recovery windows (100% strict-dockable, train_flights only).
    t2 = time.monotonic()
    recovery_rows, recovery_stats = generate_recovery_windows(
        train_flights,
        lib_path=lib_path,
        mode_a_target=recovery_mode_a_target,
        mode_b_target=recovery_mode_b_target,
        split_seed=split_seed,
        workers=workers,
    )
    print(
        f"[sft-v2] generated {len(recovery_rows)} strict-dockable recovery windows "
        f"(Mode A={recovery_stats['mode_a_rows']} @ {recovery_stats.get('mode_a_acceptance_rate', 0):.1%}, "
        f"Mode B={recovery_stats['mode_b_rows']} @ {recovery_stats.get('mode_b_acceptance_rate', 0):.1%}) "
        f"in {time.monotonic() - t2:.1f}s",
        flush=True,
    )

    # 3. Verify all SpaceBench train & val rows before tokenization.
    sb_train_rows = expert_rows + recovery_rows
    sb_train_verify = verify_spacebench_rows(sb_train_rows, label="train_spacebench")
    sb_val_verify = verify_spacebench_rows(val_rows, label="val_spacebench")

    # 4. Exact Qwen3 tokenization of all SpaceBench train rows to calibrate UltraChat replay.
    t3 = time.monotonic()
    sb_tok_stats = tokenize_rows_parallel(sb_train_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    sb_incl_total = sum(st[1] for st in sb_tok_stats)
    sb_excl_total = sum(st[2] for st in sb_tok_stats)
    print(
        f"[sft-v2] tokenized {len(sb_train_rows)} SpaceBench train rows in {time.monotonic() - t3:.1f}s "
        f"(mean_unmasked_incl={sb_incl_total / len(sb_train_rows):.1f}, max_seq={max(st[0] for st in sb_tok_stats)})",
        flush=True,
    )

    # 5. Load clean <=500-char UltraChat candidates and calibrate exact Qwen3 unmasked token share (8-12%).
    t4 = time.monotonic()
    uc_candidates = load_clean_ultrachat_candidates(max_assistant_chars=max_assistant_chars)
    replay_rows, replay_tok_stats, replay_cal = calibrate_ultrachat_replay(
        uc_candidates,
        spacebench_unmasked_incl=sb_incl_total,
        spacebench_unmasked_excl=sb_excl_total,
        target_share=target_replay_share,
        min_share=min_replay_share,
        max_share=max_replay_share,
        target_row_min=replay_row_min,
        target_row_max=replay_row_max,
        max_seq_len=max_seq_len,
        tok_path=tok_path,
        cfg_path=cfg_path,
        workers=workers,
        split_seed=split_seed,
    )
    print(
        f"[sft-v2] calibrated {len(replay_rows)} clean <=500-char UltraChat replay rows in {time.monotonic() - t4:.1f}s "
        f"(replay_share_incl={replay_cal['replay_share_incl_marker']:.2%}, "
        f"replay_share_excl={replay_cal['replay_share_content_eos']:.2%})",
        flush=True,
    )

    # 6. Combine, deterministically shuffle, summarize exact token audit, and run contamination audit.
    combined_pairs = list(zip(sb_train_rows + replay_rows, sb_tok_stats + replay_tok_stats, strict=True))
    rng = random.Random(f"{split_seed}:final_shuffle")
    rng.shuffle(combined_pairs)
    train_rows = [p[0] for p in combined_pairs]
    train_tok_stats = [p[1] for p in combined_pairs]

    val_tok_stats = tokenize_rows_parallel(val_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    train_token_audit = summarize_token_stats(train_rows, train_tok_stats, max_seq_len=max_seq_len)
    val_token_audit = summarize_token_stats(val_rows, val_tok_stats, max_seq_len=max_seq_len)

    # Normalize source tags temporarily for audit_contamination (which checks source == "spacebench").
    audit_view = [
        {**r, "source": "spacebench" if str(r["source"]).startswith("spacebench") else "replay"}
        for r in train_rows
    ]
    contamination = audit_contamination(
        train_flights=train_flights,
        val_flights=val_flights,
        train_rows=audit_view,
        val_rows=val_rows,
        check_eval_displays=check_eval_displays,
        encoding_name="ladder16",
    )
    print(f"[sft-v2] contamination audit PASSED: {json.dumps(contamination)}", flush=True)

    # 7. Write train.jsonl, test.jsonl, dataset_meta.json with uniform clean schema.
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    test_path = output_dir / "test.jsonl"
    meta_path = output_dir / "dataset_meta.json"

    with open(train_path, "w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    with open(test_path, "w", encoding="utf-8") as fh:
        for row in val_rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    tier_train_counts = Counter(f"tier{r['tier']}" for r in train_rows if r["tier"] is not None)
    tier_val_counts = Counter(f"tier{r['tier']}" for r in val_rows if r["tier"] is not None)

    meta: dict[str, Any] = {
        "dataset_name": "sft_v2_dense_recovery",
        "model_tokenizer": model_id,
        "ffi_library_sha256": lib_sha,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "encoding": "ladder16",
        "teacher": "rule4",
        "window_turns": DEFAULT_WINDOW_TURNS,
        "train_on_last_assistant_only_target": False,
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_expert_rows": len(expert_rows),
        "train_recovery_rows": len(recovery_rows),
        "train_replay_rows": len(replay_rows),
        "train_spacebench_rows_by_tier": dict(sorted(tier_train_counts.items())),
        "val_rows_by_tier": dict(sorted(tier_val_counts.items())),
        "expert_stats": expert_stats,
        "recovery_stats": recovery_stats,
        "replay_calibration": replay_cal,
        "spacebench_train_verification": sb_train_verify,
        "spacebench_val_verification": sb_val_verify,
        "train_token_audit": train_token_audit,
        "val_token_audit": val_token_audit,
        "contamination_audit": contamination,
        "files": {
            "train.jsonl": {"bytes": train_path.stat().st_size, "rows": len(train_rows)},
            "test.jsonl": {"bytes": test_path.stat().st_size, "rows": len(val_rows)},
        },
        "total_build_elapsed_s": round(time.monotonic() - t_start, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_self_test(expert_jsonl: Path, workers: int) -> None:
    """Fast end-to-end smoke & invariant verification (~15s) before launching the 60k build."""
    import tempfile

    assert is_valid_ladder16_action("coast 306")
    assert is_valid_ladder16_action("fire 0:50 4:50 8:50 12:50 coast 110")
    assert not is_valid_ladder16_action("coast 0")
    assert not is_valid_ladder16_action("fire 4:50 0:50 coast 110")
    assert not is_valid_ladder16_action("fire 0:51 coast 110")
    assert not is_valid_ladder16_action("fire 0:480 coast 4000")

    with tempfile.TemporaryDirectory(prefix="sft_v2_selftest_") as tmp:
        meta = build_sft_v2_dataset(
            expert_jsonl=expert_jsonl,
            output_dir=Path(tmp),
            expert_target=180,
            recovery_mode_a_target=24,
            recovery_mode_b_target=24,
            val_target=24,
            replay_row_min=10,
            replay_row_max=15,
            workers=workers,
            check_eval_displays=False,
        )
        assert meta["train_expert_rows"] == 180
        assert meta["train_recovery_rows"] == 48
        assert meta["val_rows"] == 24
        assert meta["contamination_audit"]["passed"] is True
        assert meta["train_token_audit"]["truncated_rows"] == 0
        assert 0.08 <= meta["train_token_audit"]["replay_share_incl_marker"] <= 0.12
        assert 0.88 <= meta["train_token_audit"]["spacebench_share_incl_marker"] <= 0.92
        print("[self-test] PASSED:", json.dumps(meta["train_token_audit"], indent=2))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build & audit SFT-v2 dense multi-turn + CPU recovery dataset.")
    p.add_argument("--expert_jsonl", default=DEFAULT_EXPERT_JSONL)
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    p.add_argument("--expert_target", type=int, default=45000)
    p.add_argument("--recovery_mode_a_target", type=int, default=6000)
    p.add_argument("--recovery_mode_b_target", type=int, default=6000)
    p.add_argument("--val_target", type=int, default=400)
    p.add_argument("--val_fraction", type=float, default=DEFAULT_VAL_FRACTION)
    p.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED)
    p.add_argument("--target_replay_share", type=float, default=0.10)
    p.add_argument("--replay_row_min", type=int, default=2500)
    p.add_argument("--replay_row_max", type=int, default=3000)
    p.add_argument("--max_assistant_chars", type=int, default=DEFAULT_MAX_ASSISTANT_CHARS)
    p.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip_eval_display_check", action="store_true")
    p.add_argument("--self_test", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test(Path(args.expert_jsonl), workers=args.workers)
        return 0
    meta = build_sft_v2_dataset(
        expert_jsonl=Path(args.expert_jsonl),
        output_dir=Path(args.output_dir),
        model_id=args.model_id,
        expert_target=args.expert_target,
        recovery_mode_a_target=args.recovery_mode_a_target,
        recovery_mode_b_target=args.recovery_mode_b_target,
        val_target=args.val_target,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        target_replay_share=args.target_replay_share,
        replay_row_min=args.replay_row_min,
        replay_row_max=args.replay_row_max,
        max_assistant_chars=args.max_assistant_chars,
        max_seq_len=args.max_seq_len,
        workers=args.workers,
        check_eval_displays=not args.skip_eval_display_check,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
