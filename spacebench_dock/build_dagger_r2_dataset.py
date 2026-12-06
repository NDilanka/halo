#!/usr/bin/env python3
"""Build, audit, and upload the Redesigned Anti-Chatter DAgger Round 2 dataset (dagger_r2_v1).

Targets the two root causes identified in DAgger R1 ($0 GPU spend on CPU):
  1. Fuel exhaustion from `coast 0` bang-bang chatter (34/40 R1 failures) & marginal `0.105-0.139 m/s`
     terminal overspeed (6/40):
     - Pre-staged cruise, noisy-hold, and gentle terminal (<15 m) expert anchors (~5,800 rows).
     - Pre-staged CPU noise-injected teacher settling tails (~2,200 rows; 10-12-turn damped tails).
     - Pre-staged anti-chatter retained R1 rows (~4,000 rows; zero >=1,500 N*s mid-band chatter).
     - On-policy DAgger R2 takeover tails (~10,000 rows) from `dagger_r1_100` rollouts on fresh
       `DAGGER_R2_SEEDS` (50000..50039), selected by impulse waste, thrust/torque reversal, and
       terminal <15 m overspeed (>0.08 m/s), emitting verified strict-dockable 10-15-turn `rule:4`
       damped settling tails.
  2. GSM8K regression (-7.60 pp from terse ~91-token human GSM8K answers):
     - Base `Qwen/Qwen3-4B-Instruct-2507` self-distilled GSM8K-train CoT (100% verified correct,
       native CoT length, <=15% exact eval-prompt wording) + Base self-distilled general chat.

Hard pre-GPU audit gates (fail-loud before writing/uploading):
  - 35-245 m large-burn (>=1,500 N*s) share across SpaceBench train rows <= 15.0%.
  - Exact Qwen3 loss-token share (`train_on_last_assistant_only=true`, Halo PADDED_SPAN_POLICY):
    60-70% SpaceBench / 30-40% Replay on BOTH `include_marker=True` and `content+eos`.
  - 0 truncated rows (<=4,096), 0 zero-label rows, 0 invalid ladder16 actions, 0 bad system prompts.
  - 0 contamination across DEV/TEST/JUDGE seeds, val flights, GSM8K test (1,319), MMLU test,
    and UltraChat test_sft (plain_chat eval).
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
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacebench_dock import ffi  # noqa: E402
from spacebench_dock.build_dagger_r1_dataset import (  # noqa: E402
    _extract_tier_seed,
    _load_static_jsonl,
    _normalize_text,
    _verify_spacebench_single_label,
    load_rollout_episodes,
    summarize_last_token_audit,
    tokenize_last_assistant_parallel,
)
from spacebench_dock.build_sft_v2_dataset import (  # noqa: E402
    COAST_LADDER,
    DEFAULT_EXPERT_JSONL,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MODEL_ID,
    MAX_RECOVERY_ROLLOUT_TURNS,
    PULSE_LADDER,
    _distribute_int,
    is_valid_ladder16_action,
    jitter_ladder16_action,
    parse_closing_m_s,
    parse_range_m,
    resolve_qwen3_tokenizer_files,
)
from spacebench_dock.eval_general_cap import (  # noqa: E402
    has_dock_leak,
    parse_gsm8k_answer,
    parse_mmlu_answer,
)
from spacebench_dock.prepare_sft_dataset import (  # noqa: E402
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_FRACTION,
    audit_contamination,
    split_flights_by_tier,
)
from spacebench_dock.window import (  # noqa: E402
    DEFAULT_HISTORY_TURNS,
    DEFAULT_SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION_SHA256,
    TIERS,
    encoding_code,
    format_invalid_action_feedback,
    format_system_prompt,
    require_non_eval_seeds,
    resolve_library_path,
    slice_conversation,
    teacher_code,
    verify_library_sha256,
)

DEFAULT_R1_TRAIN_JSONL = "/tmp/dagger_r1/dagger_r1_v2/train.jsonl"
DEFAULT_STATIC_DIR = "/tmp/dagger_r2/static_pools"
DEFAULT_ROLLOUTS_DIR = "/tmp/dagger_r2/rollouts_240"
DEFAULT_SELF_DISTILL_DIR = "/tmp/dagger_r2/self_distill"
DEFAULT_OUTPUT_DIR = "/tmp/dagger_r2/dagger_r2_v1"

DEFAULT_ANCHOR_TARGET = 5800
DEFAULT_CPU_NOISE_TARGET = 2200
DEFAULT_RETAINED_R1_TARGET = 4000
DEFAULT_DAGGER_R2_TARGET = 10000
DEFAULT_VAL_TARGET = 400
DEFAULT_TAIL_LEN = 12
DEFAULT_CPU_NOISE_TAIL_LEN = 10

DEFAULT_TARGET_REPLAY_SHARE = 0.355
DEFAULT_MIN_REPLAY_SHARE = 0.30
DEFAULT_MAX_REPLAY_SHARE = 0.40
DEFAULT_GSM8K_TOKEN_FRACTION = 0.74
DEFAULT_MMLU_TOKEN_FRACTION = 0.05
DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE = 0.15
DEFAULT_LARGE_BURN_THRESHOLD_NS = 1500.0
DEFAULT_MIDBAND_RANGE_MIN_M = 35.0
DEFAULT_MIDBAND_RANGE_MAX_M = 245.0
DEFAULT_MAX_EXACT_EVAL_PROMPT_FRAC = 0.15
DEFAULT_MIN_GSM_COT_MEDIAN_TOKENS = 135.0
DEFAULT_MIN_GSM_COT_MEAN_TOKENS = 145.0
DEFAULT_MAX_TOTAL_TRAIN_ROWS = 26500

# Exact SpaceBench Dock thruster geometry from the frozen brief (dt_s=0.005s, thrust=400N -> 2.0 N*s/tick,
# torque=800 N*m -> 4.0 N*m*s/tick). Maps jet index -> (fx, fy, fz, tx, ty, tz) unit signs.
_JET_FORCE_TORQUE_SIGNS: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 0, 0, 0, 0, -1),   # 0
    (-1, 0, 0, 0, 0, 1),   # 1
    (0, 0, 1, 1, 0, 0),    # 2
    (0, 0, -1, -1, 0, 0),  # 3
    (1, 0, 0, 0, 0, 1),    # 4
    (-1, 0, 0, 0, 0, -1),  # 5
    (0, 0, 1, -1, 0, 0),   # 6
    (0, 0, -1, 1, 0, 0),   # 7
    (1, 0, 0, 0, 1, 0),    # 8
    (-1, 0, 0, 0, -1, 0),  # 9
    (0, 1, 0, -1, 0, 0),   # 10
    (0, -1, 0, 1, 0, 0),   # 11
    (1, 0, 0, 0, -1, 0),   # 12
    (-1, 0, 0, 0, 1, 0),   # 13
    (0, 1, 0, 1, 0, 0),    # 14
    (0, -1, 0, -1, 0, 0),  # 15
)

_FIRE_PARSE_RE = re.compile(r"^fire\s+(.+)\s+coast\s+(\d+)$")
_COAST_PARSE_RE = re.compile(r"^coast\s+(\d+)$")
_CORRIDOR_RE = re.compile(r"corridor_margin_m\s+([+-]?\d+(?:\.\d+)?)")
_EVAL_GSM8K_PREFIX_NORM = _normalize_text(
    "Solve the following math problem step by step. Put your final numeric answer at the end as '#### <number>'."
)
_EVAL_GSM8K_SHORT_PREFIX_NORM = _normalize_text(
    "Solve the following math problem step by step."
)

# Balanced thruster groups for CPU chatter/overspeed perturbation synthesis.
_PROGRADE_JETS: tuple[int, ...] = (0, 4, 8, 12)
_RETRO_JETS_TUPLE: tuple[int, ...] = (1, 5, 9, 13)
_OPPOSING_PAIRS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((0, 4, 8, 12), (1, 5, 9, 13)),
    ((10, 14), (11, 15)),
    ((2, 6), (3, 7)),
)


@dataclass(frozen=True)
class ActionPhysics:
    impulse_ns: float
    fx_ns: float
    fy_ns: float
    fz_ns: float
    tx_nms: float
    ty_nms: float
    tz_nms: float
    coast_ticks: int
    max_pulse_ticks: int
    is_coast_only: bool


def parse_ladder16_physics(action: str) -> ActionPhysics:
    """Compute exact 6-DOF nominal impulse (N*s, N*m*s) and coast ticks for a ladder16 action."""
    s = action.strip()
    m_c = _COAST_PARSE_RE.match(s)
    if m_c:
        return ActionPhysics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(m_c.group(1)), 0, True)
    m_f = _FIRE_PARSE_RE.match(s)
    if not m_f:
        return ActionPhysics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, True)
    coast = int(m_f.group(2))
    imp = fx = fy = fz = tx = ty = tz = 0.0
    max_p = 0
    for tok in m_f.group(1).split():
        j_s, t_s = tok.split(":", 1)
        j = int(j_s)
        ticks = int(t_s)
        if ticks > max_p:
            max_p = ticks
        if 0 <= j < 16:
            f_mag = 2.0 * ticks
            t_mag = 4.0 * ticks
            imp += f_mag
            sx, sy, sz, rx, ry, rz = _JET_FORCE_TORQUE_SIGNS[j]
            fx += sx * f_mag
            fy += sy * f_mag
            fz += sz * f_mag
            tx += rx * t_mag
            ty += ry * t_mag
            tz += rz * t_mag
    return ActionPhysics(imp, fx, fy, fz, tx, ty, tz, coast, max_p, False)


def parse_corridor_margin_m(display: str) -> float | None:
    m = _CORRIDOR_RE.search(display)
    return float(m.group(1)) if m else None


def is_thrust_reversal(prev: ActionPhysics | None, curr: ActionPhysics) -> bool:
    """Return True if ``curr`` reverses a significant translation or torque impulse from ``prev``."""
    if prev is None or prev.is_coast_only or curr.is_coast_only:
        return False
    # Opposing translation axis (>= 80 N*s each -> product <= -6400).
    if prev.fx_ns * curr.fx_ns <= -6400.0:
        return True
    if prev.fy_ns * curr.fy_ns <= -6400.0:
        return True
    if prev.fz_ns * curr.fz_ns <= -6400.0:
        return True
    # Opposing net torque vector.
    torque_dot = prev.tx_nms * curr.tx_nms + prev.ty_nms * curr.ty_nms + prev.tz_nms * curr.tz_nms
    return torque_dot <= -20000.0


def _uniform_r2_row(
    *,
    messages: list[dict[str, str]],
    source: str,
    tier: int | None = None,
    seed: int | None = None,
    turn: int | None = None,
    priority_tag: str | None = None,
    tail_offset: int | None = None,
    range_m: float | None = None,
    closing_m_s: float | None = None,
    action_impulse_ns: float | None = None,
    action_coast_ticks: int | None = None,
) -> dict[str, Any]:
    """Construct a row with a uniform Arrow-safe schema across all SpaceBench and replay splits."""
    return {
        "messages": messages,
        "source": source,
        "tier": tier,
        "seed": seed,
        "turn": turn,
        "priority_tag": priority_tag,
        "tail_offset": tail_offset,
        "range_m": round(range_m, 4) if range_m is not None else None,
        "closing_m_s": round(closing_m_s, 4) if closing_m_s is not None else None,
        "action_impulse_ns": round(action_impulse_ns, 1) if action_impulse_ns is not None else None,
        "action_coast_ticks": action_coast_ticks,
    }


def _apply_chatter_or_overspeed_perturbation(
    twin: ffi.Flight,
    *,
    disp: str,
    curr_act: str,
    regime: str,
    enc: int,
    rng: random.Random,
) -> tuple[bool, list[tuple[str, str]]]:
    """Inject a chatter/over-burn/overspeed perturbation and return (ok, [(disp, act), ...])."""
    steps_taken: list[tuple[str, str]] = []
    cur_disp = disp

    if regime == "midband_chatter":
        pair_a, pair_b = rng.choice(_OPPOSING_PAIRS)
        p1 = rng.choice((38, 50, 67, 88, 117))
        p2 = rng.choice((29, 38, 50, 67, 88))
        act1 = "fire " + " ".join(f"{j}:{p1}" for j in sorted(pair_a)) + " coast 0"
        act2 = "fire " + " ".join(f"{j}:{p2}" for j in sorted(pair_b)) + " coast 0"
        for act in (act1, act2):
            if not is_valid_ladder16_action(act):
                return False, steps_taken
            steps_taken.append((cur_disp, act))
            if twin.step(act, enc).outcome != 0:
                return False, steps_taken
            cur_disp = twin.display()
        return True, steps_taken

    if regime == "pre250_overburn":
        pair = rng.choice((_PROGRADE_JETS, (10, 14), (11, 15), (2, 6), (3, 7)))
        p = rng.choice((67, 88, 117, 155))
        act1 = "fire " + " ".join(f"{j}:{p}" for j in sorted(pair)) + " coast 0"
        steps_taken.append((cur_disp, act1))
        if twin.step(act1, enc).outcome != 0:
            return False, steps_taken
        cur_disp = twin.display()
        if rng.random() < 0.60:
            # Follow with an immediate jittered coast-0 burn.
            act2 = jitter_ladder16_action(act1, rng)
            act2 = re.sub(r"coast\s+\d+$", "coast 0", act2)
            if is_valid_ladder16_action(act2):
                steps_taken.append((cur_disp, act2))
                if twin.step(act2, enc).outcome != 0:
                    return False, steps_taken
        return True, steps_taken

    if regime == "terminal_overspeed":
        # Push closing velocity into marginal overspeed (~0.11-0.20 m/s) inside 4..16m.
        c_now = parse_closing_m_s(cur_disp)
        c_val = c_now if c_now is not None else 0.06
        need_dv = max(0.04, rng.uniform(0.115, 0.19) - c_val)
        # 4 prograde jets * 2.0 N*s/tick / 12000 kg = 0.0006667 m/s per tick.
        ticks_needed = need_dv / 0.0006666667
        p = min(PULSE_LADDER, key=lambda x: abs(x - min(155.0, max(16.0, ticks_needed))))
        coast = rng.choice((0, 8, 14, 23))
        act1 = f"fire 0:{p} 4:{p} 8:{p} 12:{p} coast {coast}"
        steps_taken.append((cur_disp, act1))
        if twin.step(act1, enc).outcome != 0:
            return False, steps_taken
        c_after = parse_closing_m_s(twin.display())
        return (c_after is not None and c_after > 0.09), steps_taken

    # Default: noisy_hold_jitter (1-2 jittered coast-0 perturbations near hold points).
    act = curr_act
    for _ in range(rng.randint(1, 2)):
        pert = jitter_ladder16_action(act, rng)
        if pert.startswith("fire ") and rng.random() < 0.70:
            pert_c0 = re.sub(r"coast\s+\d+$", "coast 0", pert)
            if is_valid_ladder16_action(pert_c0):
                pert = pert_c0
        steps_taken.append((cur_disp, pert))
        if twin.step(pert, enc).outcome != 0:
            return False, steps_taken
        cur_disp = twin.display()
        act = pert
    return True, steps_taken


def _rollout_verified_tail(
    twin: ffi.Flight,
    *,
    base_history: list[dict[str, str]],
    t_kind: int,
    t_param: int,
    enc: int,
    tail_len: int,
    history_turns: int,
) -> list[dict[str, Any]] | None:
    """Roll out ``rule:4`` to completion from ``twin``; return up to ``tail_len`` sliding windows iff strict dock."""
    tail_history = list(base_history)
    tail_items: list[dict[str, Any]] = []
    for step_i in range(MAX_RECOVERY_ROLLOUT_TURNS):
        disp = twin.display()
        try:
            act = twin.teacher_action(t_kind, t_param, enc)
        except ffi.SpaceBenchError as exc:
            if exc.status in (ffi.SB_ERR_NO_REFERENCE, ffi.SB_ERR_EPISODE_ENDED):
                return None
            raise
        if not is_valid_ladder16_action(act):
            return None
        if step_i < tail_len:
            tail_history.append({"role": "user", "content": disp})
            prefix = slice_conversation(tail_history, history_turns)
            msgs = [*prefix, {"role": "assistant", "content": act}]
            phys = parse_ladder16_physics(act)
            tail_items.append(
                {
                    "messages": msgs,
                    "tail_offset": step_i,
                    "range_m": parse_range_m(disp),
                    "closing_m_s": parse_closing_m_s(disp),
                    "action_impulse_ns": phys.impulse_ns,
                    "action_coast_ticks": phys.coast_ticks,
                }
            )
            tail_history.append({"role": "assistant", "content": act})
        step = twin.step(act, enc)
        if step.outcome != 0:
            break
    if not tail_items:
        return None
    if not twin.metrics().strict_success:
        return None
    return tail_items


def _cpu_noise_settling_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Generate CPU noise-injected teacher settling tails on strictly train-seed flights."""
    worker_id: int = task["worker_id"]
    lib_path: str = task["lib_path"]
    flights: list[tuple[int, int]] = task["flights"]
    quota_by_tier: dict[int, int] = dict(task["quota_by_tier"])
    tail_len: int = task["tail_len"]
    history_turns: int = task["history_turns"]
    split_seed: int = task["split_seed"]
    encoding_name: str = task["encoding_name"]

    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding_name)
    spec = teacher_code("rule4")
    assert spec is not None
    t_kind, t_param = spec

    rng = random.Random(f"{split_seed}:r2_cpu_noise:{worker_id}")
    flights_by_tier: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for fl in flights:
        flights_by_tier[fl[0]].append(fl)
    for fls in flights_by_tier.values():
        rng.shuffle(fls)

    rows: list[dict[str, Any]] = []
    got_by_tier: dict[int, int] = defaultdict(int)
    stats = Counter()

    for tier in TIERS:
        target_t = quota_by_tier.get(tier, 0)
        if target_t <= 0:
            continue
        tier_flights = flights_by_tier.get(tier, [])
        if not tier_flights:
            continue

        for _, seed in tier_flights:
            if got_by_tier[tier] >= target_t:
                break
            flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
            try:
                brief = flight.brief(enc)
                system_text = format_system_prompt(brief, DEFAULT_SYSTEM_INSTRUCTION)
                history: list[dict[str, str]] = [{"role": "system", "content": system_text}]
                # Run clean rule:4 trajectory, branching across all 4 regimes (incl. terminal <15m overspeed!).
                picked_regimes: set[str] = set()
                last_branch_turn = -20
                for sim_turn in range(MAX_RECOVERY_ROLLOUT_TURNS):
                    if got_by_tier[tier] >= target_t or len(picked_regimes) >= 4:
                        break
                    disp = flight.display()
                    try:
                        act = flight.teacher_action(t_kind, t_param, enc)
                    except ffi.SpaceBenchError as exc:
                        if exc.status in (ffi.SB_ERR_NO_REFERENCE, ffi.SB_ERR_EPISODE_ENDED):
                            break
                        raise
                    rng_m = parse_range_m(disp)

                    cand_regime: str | None = None
                    if sim_turn >= 4 and rng_m is not None:
                        # Always allow terminal <15m overspeed settling tails once per flight.
                        if 4.0 <= rng_m <= 15.5 and "terminal_overspeed" not in picked_regimes and rng.random() < 0.45:
                            cand_regime = "terminal_overspeed"
                        elif (sim_turn - last_branch_turn) >= 18:
                            if rng_m >= 252.0 and "pre250_overburn" not in picked_regimes and rng.random() < 0.20:
                                cand_regime = "pre250_overburn"
                            elif 45.0 <= rng_m <= 235.0 and "midband_chatter" not in picked_regimes and rng.random() < 0.14:
                                cand_regime = "midband_chatter"
                            elif (
                                (243.0 <= rng_m <= 257.0 or 26.0 <= rng_m <= 35.0 or 7.5 <= rng_m <= 13.5)
                                and "noisy_hold_jitter" not in picked_regimes
                                and rng.random() < 0.16
                            ):
                                cand_regime = "noisy_hold_jitter"

                    if cand_regime is not None:
                        stats["attempts"] += 1
                        twin = flight.clone()
                        try:
                            ok_p, pert_steps = _apply_chatter_or_overspeed_perturbation(
                                twin, disp=disp, curr_act=act, regime=cand_regime, enc=enc, rng=rng
                            )
                            if ok_p and pert_steps:
                                branch_hist = list(history)
                                for p_disp, p_act in pert_steps:
                                    branch_hist.append({"role": "user", "content": p_disp})
                                    branch_hist.append({"role": "assistant", "content": p_act})
                                tail_items = _rollout_verified_tail(
                                    twin,
                                    base_history=branch_hist,
                                    t_kind=t_kind,
                                    t_param=t_param,
                                    enc=enc,
                                    tail_len=tail_len,
                                    history_turns=history_turns,
                                )
                                if tail_items is not None:
                                    stats["strict_tails"] += 1
                                    picked_regimes.add(cand_regime)
                                    last_branch_turn = sim_turn
                                    need = target_t - got_by_tier[tier]
                                    for item in tail_items[:need]:
                                        rows.append(
                                            _uniform_r2_row(
                                                messages=item["messages"],
                                                source="spacebench_cpu_noise_tail",
                                                tier=tier,
                                                seed=seed,
                                                turn=sim_turn + len(pert_steps) + item["tail_offset"],
                                                priority_tag=f"cpu_noise_{cand_regime}",
                                                tail_offset=item["tail_offset"],
                                                range_m=item["range_m"],
                                                closing_m_s=item["closing_m_s"],
                                                action_impulse_ns=item["action_impulse_ns"],
                                                action_coast_ticks=item["action_coast_ticks"],
                                            )
                                        )
                                        got_by_tier[tier] += 1
                                else:
                                    stats["unrec_filtered"] += 1
                            else:
                                stats["pert_failed"] += 1
                        finally:
                            twin.close()

                    history.append({"role": "user", "content": disp})
                    history.append({"role": "assistant", "content": act})
                    if len(history) > 2 * history_turns + 6:
                        history = [history[0], *history[-(2 * history_turns + 4) :]]
                    if flight.step(act, enc).outcome != 0:
                        break
            finally:
                flight.close()

    return {"rows": rows, "stats": dict(stats)}


def build_static_r2_pools(
    *,
    expert_jsonl: Path,
    r1_train_jsonl: Path,
    static_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    anchor_target: int = DEFAULT_ANCHOR_TARGET,
    cpu_noise_target: int = DEFAULT_CPU_NOISE_TARGET,
    retained_r1_target: int = DEFAULT_RETAINED_R1_TARGET,
    val_target: int = DEFAULT_VAL_TARGET,
    cpu_noise_tail_len: int = DEFAULT_CPU_NOISE_TAIL_LEN,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 4,
) -> dict[str, Any]:
    """Pre-stage R2 CPU pools: 5.8k anchors + 2.2k CPU noise-settling tails + 4k anti-chatter R1 + val_400."""
    t0 = time.monotonic()
    lib_path = resolve_library_path()
    ffi_sha256 = verify_library_sha256(lib_path)
    tok_path, cfg_path = resolve_qwen3_tokenizer_files(model_id)
    static_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover expert flights & enforce exact seed isolation and train/val flight split.
    flights: set[tuple[int, int]] = set()
    with open(expert_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            flights.add((int(row["tier"]), int(row["seed"])))
    require_non_eval_seeds([seed for _, seed in flights])
    train_flights, val_flights = split_flights_by_tier(flights, val_fraction=val_fraction, split_seed=split_seed)

    # 2. Extract Cruise / Noisy-Hold / Gentle-Terminal-<15m / Opening Expert Anchors + Held-out Val Pool.
    anchor_buckets: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    val_by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)

    with open(expert_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tier = int(row["tier"])
            seed = int(row["seed"])
            turn = int(row["turn"])
            msgs = row["messages"]
            act = str(msgs[-1]["content"])
            if not is_valid_ladder16_action(act):
                continue
            disp = str(msgs[-2]["content"])
            rng_m = parse_range_m(disp)
            cls_v = parse_closing_m_s(disp)
            phys = parse_ladder16_physics(act)
            key = (tier, seed)

            if key in val_flights:
                if turn <= 4 or turn % 5 == 0:
                    val_by_tier[tier].append(
                        _uniform_r2_row(
                            messages=msgs,
                            source="spacebench_val",
                            tier=tier,
                            seed=seed,
                            turn=turn,
                            priority_tag="val_opening" if turn <= 4 else "val_mid_late",
                            range_m=rng_m,
                            closing_m_s=cls_v,
                            action_impulse_ns=phys.impulse_ns,
                            action_coast_ticks=phys.coast_ticks,
                        )
                    )
                continue

            if turn <= 8:
                bname = "opening_0_8"
            elif rng_m is not None and rng_m < 15.0:
                bname = "terminal_lt15m_gentle"
            elif rng_m is not None and (
                242.0 <= rng_m <= 258.0 or 25.0 <= rng_m <= 36.0 or 7.0 <= rng_m <= 14.0
            ):
                bname = "noisy_hold_zone"
            elif rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= rng_m <= DEFAULT_MIDBAND_RANGE_MAX_M:
                if turn % 3 != 0:
                    continue
                bname = "cruise_35_245m"
            else:
                continue

            anchor_buckets[(tier, bname)].append(
                _uniform_r2_row(
                    messages=msgs,
                    source="spacebench_r2_anchor",
                    tier=tier,
                    seed=seed,
                    turn=turn,
                    priority_tag=f"anchor_{bname}",
                    range_m=rng_m,
                    closing_m_s=cls_v,
                    action_impulse_ns=phys.impulse_ns,
                    action_coast_ticks=phys.coast_ticks,
                )
            )

    # Emphasize fuel-tight & noisy tiers (T1 8%, T2 14%, T3 22%, T4 16%, T5 22%, T6 18%).
    anchor_tier_weights = (0.08, 0.14, 0.22, 0.16, 0.22, 0.18)
    anchor_tier_quotas = _distribute_int(anchor_target, anchor_tier_weights)
    anchor_rows: list[dict[str, Any]] = []
    for tier, tq in zip(TIERS, anchor_tier_quotas, strict=True):
        b_names = ("cruise_35_245m", "noisy_hold_zone", "terminal_lt15m_gentle", "opening_0_8")
        b_quotas = _distribute_int(tq, (0.35, 0.25, 0.25, 0.15))
        picked_tier: list[dict[str, Any]] = []
        leftover: list[dict[str, Any]] = []
        for bname, bq in zip(b_names, b_quotas, strict=True):
            pool = anchor_buckets[(tier, bname)]
            rng = random.Random(f"{split_seed}:r2_anchor:t{tier}:{bname}")
            rng.shuffle(pool)
            picked_tier.extend(pool[:bq])
            leftover.extend(pool[bq:])
        if len(picked_tier) < tq:
            rng = random.Random(f"{split_seed}:r2_anchor_fill:t{tier}")
            rng.shuffle(leftover)
            picked_tier.extend(leftover[: tq - len(picked_tier)])
        anchor_rows.extend(picked_tier[:tq])

    # Validation pool: 400 rows stratified across Tiers 1-6 (25% opening, 75% mid/late).
    val_tier_quotas = _distribute_int(val_target, [1.0] * len(TIERS))
    val_rows: list[dict[str, Any]] = []
    for tier, vq in zip(TIERS, val_tier_quotas, strict=True):
        pool = val_by_tier[tier]
        v_open = [r for r in pool if r["turn"] is not None and r["turn"] <= 4]
        v_later = [r for r in pool if r["turn"] is not None and r["turn"] > 4]
        rng = random.Random(f"{split_seed}:r2_val:t{tier}")
        rng.shuffle(v_open)
        rng.shuffle(v_later)
        n_open = min(len(v_open), max(1, round(vq * 0.25)))
        val_rows.extend(v_open[:n_open])
        val_rows.extend(v_later[: vq - n_open])

    # 3. Pre-stage CPU Noise-Injected Teacher Settling Tails (~2,200 rows across T1-T6, emphasizing T2/3/4/5/6).
    noise_tier_weights = (0.06, 0.14, 0.24, 0.14, 0.24, 0.18)
    noise_tier_quotas = _distribute_int(cpu_noise_target, noise_tier_weights)
    train_flights_sorted = sorted(train_flights)
    n_workers = max(1, workers)
    flight_shards: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
    for i, fl in enumerate(train_flights_sorted):
        flight_shards[i % n_workers].append(fl)

    # Split each tier's quota across workers cleanly.
    worker_quotas: list[dict[int, int]] = [{} for _ in range(n_workers)]
    for tier, tq in zip(TIERS, noise_tier_quotas, strict=True):
        parts = _distribute_int(tq, [1.0] * n_workers)
        for wi, p in enumerate(parts):
            worker_quotas[wi][tier] = p

    noise_tasks = [
        {
            "worker_id": wi,
            "lib_path": lib_path,
            "flights": flight_shards[wi],
            "quota_by_tier": worker_quotas[wi],
            "tail_len": cpu_noise_tail_len,
            "history_turns": DEFAULT_HISTORY_TURNS,
            "split_seed": split_seed,
            "encoding_name": "ladder16",
        }
        for wi in range(n_workers)
    ]
    cpu_noise_rows: list[dict[str, Any]] = []
    cpu_noise_stats: Counter[str] = Counter()
    if cpu_noise_target > 0:
        if n_workers == 1:
            res = _cpu_noise_settling_worker(noise_tasks[0])
            cpu_noise_rows.extend(res["rows"])
            cpu_noise_stats.update(res["stats"])
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                for res in pool.map(_cpu_noise_settling_worker, noise_tasks):
                    cpu_noise_rows.extend(res["rows"])
                    cpu_noise_stats.update(res["stats"])

    # 4. Pre-stage ~4,000 anti-chatter retained Round 1 recovery rows (ZERO >=1,500 N*s in 35-245m!).
    r1_by_tier_prio: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    r1_dropped_chatter = 0
    r1_total_scanned = 0
    with open(r1_train_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") != "spacebench_dagger_r1":
                continue
            r1_total_scanned += 1
            msgs = r["messages"]
            act = str(msgs[-1]["content"])
            if not is_valid_ladder16_action(act):
                continue
            phys = parse_ladder16_physics(act)
            rng_m = r.get("range_m")
            if rng_m is None:
                rng_m = parse_range_m(str(msgs[-2]["content"]))
            cls_v = r.get("closing_m_s")
            if cls_v is None:
                cls_v = parse_closing_m_s(str(msgs[-2]["content"]))
            in_midband = (rng_m is not None) and (
                DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M
            )
            # Hard filter: strip ALL >=1,500 N*s mid-band chatter from retained R1 rows!
            if in_midband and phys.impulse_ns >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                r1_dropped_chatter += 1
                continue
            # Also drop extreme coast-0 large burns in midband (>=900 N*s with coast 0).
            if in_midband and phys.coast_ticks == 0 and phys.impulse_ns >= 900.0:
                r1_dropped_chatter += 1
                continue

            tier = int(r["tier"])
            seed = int(r["seed"])
            require_non_eval_seeds([seed])
            tag = str(r.get("priority_tag") or "")
            # Prefer opening, terminal slow/fast, and anti-creeping back-out fixes to preserve T1 10/10 & T2 7/10.
            if tag.startswith(("p0_", "p1_", "p2_")):
                p_rank = 0
            else:
                p_rank = 1
            r1_by_tier_prio[(tier, p_rank)].append(
                _uniform_r2_row(
                    messages=msgs,
                    source="spacebench_r1_retained",
                    tier=tier,
                    seed=seed,
                    turn=int(r["turn"]) if r.get("turn") is not None else None,
                    priority_tag=f"r1_keep_{tag}",
                    range_m=float(rng_m) if rng_m is not None else None,
                    closing_m_s=float(cls_v) if cls_v is not None else None,
                    action_impulse_ns=phys.impulse_ns,
                    action_coast_ticks=phys.coast_ticks,
                )
            )

    # Preserve T1 (10/10) & T2 (7/10) anti-creeping while maintaining T3-T6 coverage.
    r1_tier_weights = (0.275, 0.225, 0.15, 0.10, 0.15, 0.10)
    r1_tier_quotas = _distribute_int(retained_r1_target, r1_tier_weights)
    retained_r1_rows: list[dict[str, Any]] = []
    for tier, tq in zip(TIERS, r1_tier_quotas, strict=True):
        p0 = r1_by_tier_prio[(tier, 0)]
        p1 = r1_by_tier_prio[(tier, 1)]
        rng0 = random.Random(f"{split_seed}:r1_keep:t{tier}:p0")
        rng1 = random.Random(f"{split_seed}:r1_keep:t{tier}:p1")
        rng0.shuffle(p0)
        rng1.shuffle(p1)
        picked = p0[:tq]
        if len(picked) < tq:
            picked.extend(p1[: tq - len(picked)])
        retained_r1_rows.extend(picked[:tq])

    # 5. Exact Qwen3 last-assistant tokenization of every static pool.
    anchor_tok = tokenize_last_assistant_parallel(anchor_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    noise_tok = tokenize_last_assistant_parallel(cpu_noise_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    r1_tok = tokenize_last_assistant_parallel(retained_r1_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    val_tok = tokenize_last_assistant_parallel(val_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)

    def _filter_and_annotate(
        items: list[dict[str, Any]], stats: list[tuple[int, int, int, int]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        seq_lens, incls, excls = [], [], []
        for r, (sl, inc, exc, sp) in zip(items, stats, strict=True):
            if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
                kept.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
                seq_lens.append(sl)
                incls.append(inc)
                excls.append(exc)
        n = max(1, len(kept))
        mid = [
            r
            for r in kept
            if r["range_m"] is not None
            and DEFAULT_MIDBAND_RANGE_MIN_M <= r["range_m"] <= DEFAULT_MIDBAND_RANGE_MAX_M
        ]
        mid_big = sum(1 for r in mid if (r["action_impulse_ns"] or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS)
        return kept, {
            "rows": len(kept),
            "dropped_over_max_seq_or_span": len(items) - len(kept),
            "seq_len_mean": round(sum(seq_lens) / n, 2),
            "seq_len_max": max(seq_lens) if seq_lens else 0,
            "last_incl_mean": round(sum(incls) / n, 2),
            "last_incl_total": sum(incls),
            "last_excl_mean": round(sum(excls) / n, 2),
            "last_excl_total": sum(excls),
            "midband_rows": len(mid),
            "midband_large_burn_rows": mid_big,
            "midband_large_burn_share": round(mid_big / max(1, len(mid)), 4),
        }

    anchor_kept, anchor_summary = _filter_and_annotate(anchor_rows, anchor_tok)
    noise_kept, noise_summary = _filter_and_annotate(cpu_noise_rows, noise_tok)
    r1_kept, r1_summary = _filter_and_annotate(retained_r1_rows, r1_tok)
    val_kept, val_summary = _filter_and_annotate(val_rows, val_tok)

    _verify_spacebench_single_label(anchor_kept, label="static_anchor")
    _verify_spacebench_single_label(noise_kept, label="static_cpu_noise")
    _verify_spacebench_single_label(r1_kept, label="static_r1_retained")
    _verify_spacebench_single_label(val_kept, label="static_val_400")

    def _write_jsonl(path: Path, items: Sequence[dict[str, Any]]) -> int:
        with open(path, "w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=True) + "\n")
        return path.stat().st_size

    files_info = {
        "r2_anchors.jsonl": _write_jsonl(static_dir / "r2_anchors.jsonl", anchor_kept),
        "r2_cpu_noise_tails.jsonl": _write_jsonl(static_dir / "r2_cpu_noise_tails.jsonl", noise_kept),
        "r1_retained_clean.jsonl": _write_jsonl(static_dir / "r1_retained_clean.jsonl", r1_kept),
        "val_400.jsonl": _write_jsonl(static_dir / "val_400.jsonl", val_kept),
    }

    meta = {
        "model_tokenizer": model_id,
        "ffi_library_sha256": ffi_sha256,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "train_flights_count": len(train_flights),
        "val_flights_count": len(val_flights),
        "val_flights": sorted([list(fl) for fl in val_flights]),
        "r1_scanned_rows": r1_total_scanned,
        "r1_dropped_chatter_rows": r1_dropped_chatter,
        "cpu_noise_stats": dict(sorted(cpu_noise_stats.items())),
        "anchor_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in anchor_kept).items())),
        "anchor_tag_counts": dict(sorted(Counter(r["priority_tag"] for r in anchor_kept).items())),
        "cpu_noise_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in noise_kept).items())),
        "cpu_noise_tag_counts": dict(sorted(Counter(r["priority_tag"] for r in noise_kept).items())),
        "r1_retained_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in r1_kept).items())),
        "summaries": {
            "r2_anchors": anchor_summary,
            "r2_cpu_noise_tails": noise_summary,
            "r1_retained_clean": r1_summary,
            "val_400": val_summary,
        },
        "files_bytes": files_info,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (static_dir / "static_pools_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _classify_r2_trigger(
    *,
    tier: int,
    range_m: float | None,
    closing_m_s: float | None,
    corridor_m: float | None,
    prev_stu: ActionPhysics | None,
    curr_stu: ActionPhysics,
    tea: ActionPhysics,
    status: str,
) -> tuple[int, str] | None:
    """Classify an on-policy state by impulse waste, thrust reversal, or terminal overspeed."""
    if status != "ok":
        return (0, "p0_invalid_recovery")
    # Priority 0: Terminal <15m overspeed (>0.08 m/s) or <5m underspeed (<0.05 m/s).
    if range_m is not None and range_m < 15.0 and closing_m_s is not None:
        if closing_m_s > 0.08:
            return (0, "p0_terminal_overspeed")
        if range_m < 5.0 and closing_m_s < 0.05:
            return (0, "p0_terminal_slow")
    # Priority 0: Thrust/torque reversal chatter (especially coast-0 bang-bang limit cycle).
    if is_thrust_reversal(prev_stu, curr_stu) and (
        curr_stu.coast_ticks == 0
        or (prev_stu is not None and prev_stu.coast_ticks == 0)
        or curr_stu.impulse_ns >= 400.0
    ):
        return (0, "p0_reversal_chatter")
    # Priority 1: Direct impulse waste vs teacher.
    waste = curr_stu.impulse_ns - tea.impulse_ns
    if waste >= 400.0 or (curr_stu.impulse_ns >= 800.0 and tea.impulse_ns <= 200.0):
        return (1, "p1_fuel_waste")
    if curr_stu.coast_ticks == 0 and tea.coast_ticks >= 23 and curr_stu.impulse_ns >= 250.0:
        return (1, "p1_coast0_chatter")
    # Priority 1: Pre-250m excessive burn waste (where R1 burned 104k-237k vs teacher 27k-64k).
    if range_m is not None and range_m >= 245.0 and (
        (curr_stu.coast_ticks == 0 and curr_stu.impulse_ns >= 200.0)
        or curr_stu.impulse_ns >= 2.0 * max(100.0, tea.impulse_ns)
    ):
        return (1, "p1_pre250_waste")
    # Priority 2: Back-out, low corridor margin, or substantial impulse/coast mismatch.
    if closing_m_s is not None and closing_m_s < -0.05:
        return (2, "p2_backout")
    if corridor_m is not None and corridor_m < 2.0:
        return (2, "p2_corridor_tight")
    if abs(waste) >= 250.0 or (abs(curr_stu.coast_ticks - tea.coast_ticks) >= 30 and tier in (2, 3, 4, 5, 6)):
        return (2, "p2_damping_mismatch")
    return None


def _replay_r2_takeovers_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Replay dagger_r1_100 episodes, trigger on chatter/waste/overspeed, emit 10-15-turn rule:4 tails."""
    worker_id: int = task["worker_id"]
    lib_path: str = task["lib_path"]
    episodes: list[dict[str, Any]] = task["episodes"]
    encoding_name: str = task["encoding_name"]
    history_turns: int = task["history_turns"]
    tail_len: int = task["tail_len"]
    min_trigger_gap: int = task["min_trigger_gap"]
    max_takeovers_per_episode: int = task["max_takeovers_per_episode"]
    dead_tail_streak: int = task["dead_tail_streak"]

    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding_name)
    spec = teacher_code("rule4")
    assert spec is not None
    t_kind, t_param = spec

    verified_tails: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for ep_i, row in enumerate(episodes):
        tier, seed = _extract_tier_seed(row)
        info = row.get("info") or {}
        turn_log = list(info.get("turn_log") or [])
        if not turn_log:
            turn_log = [{"status": "ok", "raw_text": a} for a in (info.get("executed_actions") or [])]
        if not turn_log:
            stats["empty_episodes"] += 1
            continue

        flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
        try:
            brief = flight.brief(enc)
            system_text = format_system_prompt(brief, DEFAULT_SYSTEM_INSTRUCTION)
            history: list[dict[str, str]] = [{"role": "system", "content": system_text}]
            prev_stu_phys: ActionPhysics | None = None
            sim_turn = 0
            pending_error_msg: str | None = None
            last_takeover_turn = -min_trigger_gap
            ep_takeovers = 0
            consec_unrec = 0
            dead_tail = False

            for turn_entry in turn_log:
                status = str(turn_entry.get("status") or "ok")
                raw = str(turn_entry.get("raw_text") or "").strip()
                if status in ("length_cutoff", "empty"):
                    stats["skipped_cutoff_empty"] += 1
                    continue

                disp = flight.display()
                user_text = format_invalid_action_feedback(pending_error_msg, disp) if pending_error_msg else disp
                pending_error_msg = None

                teacher_act: str | None = None
                try:
                    cand_t = flight.teacher_action(t_kind, t_param, enc)
                    if is_valid_ladder16_action(cand_t):
                        teacher_act = cand_t
                except ffi.SpaceBenchError as exc:
                    if exc.status not in (ffi.SB_ERR_NO_REFERENCE, ffi.SB_ERR_EPISODE_ENDED):
                        raise

                rng_m = parse_range_m(disp)
                cls_v = parse_closing_m_s(disp)
                corr_m = parse_corridor_margin_m(disp)
                curr_stu_phys = parse_ladder16_physics(raw) if status == "ok" else parse_ladder16_physics("coast 0")
                stats["states_visited"] += 1

                if teacher_act is not None and not dead_tail and ep_takeovers < max_takeovers_per_episode:
                    tea_phys = parse_ladder16_physics(teacher_act)
                    trig = _classify_r2_trigger(
                        tier=tier,
                        range_m=rng_m,
                        closing_m_s=cls_v,
                        corridor_m=corr_m,
                        prev_stu=prev_stu_phys,
                        curr_stu=curr_stu_phys,
                        tea=tea_phys,
                        status=status,
                    )
                    if trig is not None:
                        prio_rank, prio_tag = trig
                        # Allow tighter trigger spacing inside terminal <15m to catch overspeeds reliably.
                        gap_req = 4 if prio_tag.startswith("p0_terminal") else min_trigger_gap
                        if (sim_turn - last_takeover_turn) >= gap_req:
                            stats["triggers_checked"] += 1
                            twin = flight.clone()
                            try:
                                tail_items = _rollout_verified_tail(
                                    twin,
                                    base_history=history,
                                    t_kind=t_kind,
                                    t_param=t_param,
                                    enc=enc,
                                    tail_len=tail_len,
                                    history_turns=history_turns,
                                )
                            finally:
                                twin.close()

                            if tail_items is not None:
                                stats["triggers_strict_dockable"] += 1
                                stats[f"tag_{prio_tag}"] += 1
                                consec_unrec = 0
                                ep_takeovers += 1
                                last_takeover_turn = sim_turn
                                tail_rows: list[dict[str, Any]] = []
                                for item in tail_items:
                                    tail_rows.append(
                                        _uniform_r2_row(
                                            messages=item["messages"],
                                            source="spacebench_dagger_r2_tail",
                                            tier=tier,
                                            seed=seed,
                                            turn=sim_turn + item["tail_offset"],
                                            priority_tag=prio_tag,
                                            tail_offset=item["tail_offset"],
                                            range_m=item["range_m"],
                                            closing_m_s=item["closing_m_s"],
                                            action_impulse_ns=item["action_impulse_ns"],
                                            action_coast_ticks=item["action_coast_ticks"],
                                        )
                                    )
                                mid_n = sum(
                                    1
                                    for tr in tail_rows
                                    if tr["range_m"] is not None
                                    and DEFAULT_MIDBAND_RANGE_MIN_M <= tr["range_m"] <= DEFAULT_MIDBAND_RANGE_MAX_M
                                )
                                mid_big = sum(
                                    1
                                    for tr in tail_rows
                                    if tr["range_m"] is not None
                                    and DEFAULT_MIDBAND_RANGE_MIN_M <= tr["range_m"] <= DEFAULT_MIDBAND_RANGE_MAX_M
                                    and (tr["action_impulse_ns"] or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS
                                )
                                verified_tails.append(
                                    {
                                        "tier": tier,
                                        "seed": seed,
                                        "trigger_turn": sim_turn,
                                        "prio_rank": prio_rank,
                                        "prio_tag": prio_tag,
                                        "mid_n": mid_n,
                                        "mid_big": mid_big,
                                        "rows": tail_rows,
                                    }
                                )
                            else:
                                stats["triggers_unrec_filtered"] += 1
                                if sim_turn >= 15 and prio_rank >= 1:
                                    consec_unrec += 1
                                    if consec_unrec >= dead_tail_streak:
                                        dead_tail = True

                # Advance live flight by the student's actual action.
                history.append({"role": "user", "content": user_text})
                if status == "ok":
                    history.append({"role": "assistant", "content": raw})
                    prev_stu_phys = curr_stu_phys
                    try:
                        step = flight.step(raw, encoding=enc)
                    except ffi.SpaceBenchError:
                        stats["replay_step_errors"] += 1
                        break
                    sim_turn += 1
                    if step.outcome != 0:
                        break
                elif status in ("parse_error", "command_error"):
                    history.append({"role": "assistant", "content": raw})
                    pending_error_msg = str(turn_entry.get("error_message") or "invalid action")
                    stats["rejected_student_turns"] += 1
                if len(history) > 2 * history_turns + 6:
                    history = [history[0], *history[-(2 * history_turns + 4) :]]
        finally:
            flight.close()

        stats["episodes_replayed"] += 1
        if (ep_i + 1) % 20 == 0:
            print(
                f"[dagger-r2 w{worker_id}] episodes={ep_i + 1}/{len(episodes)} "
                f"checked={stats['triggers_checked']} strict_tails={stats['triggers_strict_dockable']} "
                f"unrec={stats['triggers_unrec_filtered']}",
                flush=True,
            )

    return {"tails": verified_tails, "stats": dict(stats)}


def select_antichatter_r2_tails(
    verified_tails: list[dict[str, Any]],
    *,
    target_rows: int,
    split_seed: int,
    tier_weights: Sequence[float] = (0.06, 0.12, 0.24, 0.14, 0.24, 0.20),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select full damped takeover tails stratified by tier & priority while minimizing mid-band chatter."""
    rng = random.Random(f"{split_seed}:r2_tail_select")
    tier_quotas = dict(zip(TIERS, _distribute_int(target_rows, tier_weights), strict=True))

    by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for t in verified_tails:
        by_tier[int(t["tier"])].append(t)

    # Sort each tier by (prio_rank, large_burn_fraction_in_tail, random tiebreak) so damped tails come first!
    for tier, items in by_tier.items():
        rng.shuffle(items)
        items.sort(key=lambda x: (int(x["prio_rank"]), x["mid_big"] / max(1, x["mid_n"])))

    selected_rows: list[dict[str, Any]] = []
    used_tail_ids: set[int] = set()
    tail_count_by_tier: Counter[str] = Counter()

    for tier in TIERS:
        quota = tier_quotas[tier]
        got = 0
        for tail in by_tier.get(tier, []):
            if got >= quota:
                break
            rows = tail["rows"]
            take = rows[: max(1, quota - got)]
            selected_rows.extend(take)
            got += len(take)
            used_tail_ids.add(id(tail))
            tail_count_by_tier[f"tier{tier}"] += 1

    # Top up from remaining tails across tiers if any tier fell short of its quota.
    if len(selected_rows) < target_rows:
        leftovers = [t for t in verified_tails if id(t) not in used_tail_ids]
        rng.shuffle(leftovers)
        leftovers.sort(key=lambda x: (int(x["prio_rank"]), x["mid_big"] / max(1, x["mid_n"])))
        for tail in leftovers:
            if len(selected_rows) >= target_rows:
                break
            need = target_rows - len(selected_rows)
            selected_rows.extend(tail["rows"][:need])
            tail_count_by_tier[f"tier{tail['tier']}"] += 1

    tag_counts = Counter(str(r["priority_tag"]) for r in selected_rows)
    tier_counts = Counter(f"tier{r['tier']}" for r in selected_rows)
    offset_counts = Counter(int(r["tail_offset"]) for r in selected_rows if r["tail_offset"] is not None)
    return selected_rows, {
        "verified_tails_total": len(verified_tails),
        "verified_tail_rows_total": sum(len(t["rows"]) for t in verified_tails),
        "selected_rows": len(selected_rows),
        "selected_tails_by_tier": dict(sorted(tail_count_by_tier.items())),
        "selected_rows_by_tier": dict(sorted(tier_counts.items())),
        "selected_rows_by_tag": dict(sorted(tag_counts.items())),
        "tail_offset_distribution": dict(sorted(offset_counts.items())),
    }


def _extract_user_assistant(row: dict[str, Any]) -> tuple[str, str] | None:
    """Extract (user_text, assistant_text) from flexible self-distill JSONL row schemas."""
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        # Take clean last (user, assistant) or 1-turn conversation.
        if msgs[-2].get("role") == "user" and msgs[-1].get("role") == "assistant":
            return str(msgs[-2].get("content") or "").strip(), str(msgs[-1].get("content") or "").strip()
    user = (
        row.get("prompt")
        or row.get("user")
        or row.get("user_prompt")
        or row.get("question")
        or row.get("input")
    )
    asst = (
        row.get("response")
        or row.get("assistant")
        or row.get("completion")
        or row.get("output")
        or row.get("answer")
    )
    if user is not None and asst is not None:
        return str(user).strip(), str(asst).strip()
    return None


def _is_exact_eval_gsm8k_prompt(user_text: str) -> bool:
    norm = _normalize_text(user_text)
    return norm.startswith(_EVAL_GSM8K_PREFIX_NORM)


def _load_eval_holdout_texts() -> dict[str, set[str]]:
    """Load normalized holdout texts for GSM8K test (1,319), MMLU test, and UltraChat test_sft."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    # 1. GSM8K test (1,319) + train question->gold map.
    gsm_test_p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    gsm_test_raw = pq.read_table(gsm_test_p).to_pylist()
    gsm_test_norm = {_normalize_text(str(r["question"])) for r in gsm_test_raw}

    # 2. MMLU all/test (~14,042 questions).
    mmlu_test_norm: set[str] = set()
    try:
        mmlu_p = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
        mmlu_raw = pq.read_table(mmlu_p, columns=["question"]).to_pylist()
        mmlu_test_norm = {_normalize_text(str(r["question"])) for r in mmlu_raw if r.get("question")}
    except Exception as exc:
        raise RuntimeError(f"failed to load cais/mmlu all/test for contamination audit: {exc}") from exc

    # 3. UltraChat test_sft first user prompts (contains all eval_general_cap plain_chat prompts).
    uc_test_norm: set[str] = set()
    try:
        api = HfApi()
        test_files = [
            f for f in api.list_repo_files("HuggingFaceH4/ultrachat_200k", repo_type="dataset")
            if "test_sft" in f and f.endswith(".parquet")
        ]
        if not test_files:
            raise FileNotFoundError("no test_sft parquet in HuggingFaceH4/ultrachat_200k")
        for tf in sorted(test_files):
            p = hf_hub_download("HuggingFaceH4/ultrachat_200k", tf, repo_type="dataset")
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
                for msgs in batch.column("messages").to_pylist():
                    if msgs and msgs[0].get("role") == "user":
                        u = str(msgs[0].get("content") or "").strip()
                        if u:
                            uc_test_norm.add(_normalize_text(u))
    except Exception as exc:
        raise RuntimeError(f"failed to load ultrachat_200k test_sft for contamination audit: {exc}") from exc

    return {
        "gsm8k_test": gsm_test_norm,
        "mmlu_test": mmlu_test_norm,
        "ultrachat_test_sft": uc_test_norm,
    }


def _load_gsm8k_train_gold_map() -> dict[str, str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    gsm_train_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    out: dict[str, str] = {}
    for r in pq.read_table(gsm_train_p).to_pylist():
        q_norm = _normalize_text(str(r["question"]))
        gold = parse_gsm8k_answer(str(r["answer"]))
        if gold is not None:
            out[q_norm] = gold
    return out


def _extract_bare_question(user_text: str, *, strip_choices: bool = False) -> str:
    """Strip common prompt wrappers so contamination checks compare canonical bare problem text."""
    s = user_text.strip()
    if "Problem:" in s:
        s = s.split("Problem:", 1)[1].strip()
    elif "Question:" in s:
        s = s.split("Question:", 1)[1].strip()
    elif s.startswith("Here is a math problem:\n"):
        s = s.split("\n", 1)[1].strip()
    elif "\n\n" in s:
        s = s.split("\n\n", 1)[1].strip()
    if strip_choices and "\nA." in s:
        s = s.split("\nA.", 1)[0].strip()
    return s


def load_and_audit_self_distilled_replay(
    *,
    self_distill_dir: Path,
    gsm8k_files: Sequence[Path] | None = None,
    chat_files: Sequence[Path] | None = None,
    mmlu_files: Sequence[Path] | None = None,
    holdouts: dict[str, set[str]],
    gsm_train_gold: dict[str, str],
    tok_path: str,
    cfg_path: str,
    max_seq_len: int,
    workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load, verify 100% correctness, check 0 holdout overlap, and tokenize Base self-distilled replay."""
    g_paths: list[Path] = list(gsm8k_files or [])
    c_paths: list[Path] = list(chat_files or [])
    m_paths: list[Path] = list(mmlu_files or [])
    ambiguous_paths: list[Path] = []

    if not g_paths and not c_paths and not m_paths:
        if not self_distill_dir.exists():
            raise FileNotFoundError(f"self_distill_dir not found: {self_distill_dir}")
        for fp in sorted(self_distill_dir.rglob("*.jsonl")):
            name = fp.name.lower()
            if "gsm" in name or "math" in name:
                g_paths.append(fp)
            elif "mmlu" in name:
                m_paths.append(fp)
            elif "chat" in name or "ultra" in name or "general" in name:
                c_paths.append(fp)
            else:
                ambiguous_paths.append(fp)

    raw_gsm: list[dict[str, Any]] = []
    raw_chat: list[dict[str, Any]] = []
    raw_mmlu: list[dict[str, Any]] = []

    def _read_jsonl(fp: Path) -> list[dict[str, Any]]:
        out = []
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    for fp in g_paths:
        raw_gsm.extend(_read_jsonl(fp))
    for fp in c_paths:
        raw_chat.extend(_read_jsonl(fp))
    for fp in m_paths:
        raw_mmlu.extend(_read_jsonl(fp))
    for fp in ambiguous_paths:
        for r in _read_jsonl(fp):
            tag = str(r.get("source") or r.get("task") or r.get("benchmark") or "").lower()
            if "gsm" in tag or "math" in tag:
                raw_gsm.append(r)
            elif "mmlu" in tag:
                raw_mmlu.append(r)
            elif "chat" in tag or "ultra" in tag or "general" in tag:
                raw_chat.append(r)

    if not raw_gsm:
        raise RuntimeError(f"No Base self-distilled GSM8K rows found under {self_distill_dir}")
    if not raw_chat:
        raise RuntimeError(f"No Base self-distilled Chat rows found under {self_distill_dir}")

    gsm_test_norm = holdouts["gsm8k_test"]
    mmlu_test_norm = holdouts["mmlu_test"]
    uc_test_norm = holdouts["ultrachat_test_sft"]

    gsm_clean: list[dict[str, Any]] = []
    seen_gsm_q: set[str] = set()
    audit_counts: Counter[str] = Counter()

    for idx, r in enumerate(raw_gsm):
        audit_counts["gsm_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["gsm_drop_truncated"] += 1
            continue
        if r.get("correct") is False:
            audit_counts["gsm_drop_marked_incorrect"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["gsm_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if "<|im_start|>" in u_txt or "<|im_end|>" in u_txt or "<|im_start|>" in a_txt or "<|im_end|>" in a_txt:
            audit_counts["gsm_drop_special_tok"] += 1
            continue
        if len(a_txt) < 40 or has_dock_leak(a_txt):
            audit_counts["gsm_drop_short_or_leak"] += 1
            continue

        q_raw = str(r.get("question") or "").strip() or _extract_bare_question(u_txt)
        q_norm = _normalize_text(q_raw)
        u_norm = _normalize_text(u_txt)

        if q_norm in gsm_test_norm or u_norm in gsm_test_norm:
            audit_counts["gsm_contam_gsm_test"] += 1
            continue
        if q_norm in mmlu_test_norm or u_norm in mmlu_test_norm:
            audit_counts["gsm_contam_mmlu_test"] += 1
            continue
        if q_norm in uc_test_norm or u_norm in uc_test_norm:
            audit_counts["gsm_contam_uc_test"] += 1
            continue
        if q_norm in seen_gsm_q:
            audit_counts["gsm_drop_dup"] += 1
            continue

        # Verify 100% numeric answer correctness against gold.
        gold = r.get("gold")
        if gold is not None:
            gold_norm = parse_gsm8k_answer(str(gold)) or str(gold).strip().replace(",", "")
        else:
            gold_norm = gsm_train_gold.get(q_norm)
        pred_norm = parse_gsm8k_answer(a_txt)
        if gold_norm is None or pred_norm is None or pred_norm != gold_norm:
            audit_counts["gsm_drop_wrong_or_unverified_answer"] += 1
            continue

        seen_gsm_q.add(q_norm)
        is_exact_eval_p = _is_exact_eval_gsm8k_prompt(u_txt)
        gsm_clean.append(
            {
                **_uniform_r2_row(
                    messages=[{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                    source="replay_gsm8k_self_distill",
                    priority_tag=f"gsm_sd_{'exact_eval' if is_exact_eval_p else 'varied'}_{idx}",
                ),
                "_exact_eval_prompt": is_exact_eval_p,
                "_q_norm": q_norm,
            }
        )

    chat_clean: list[dict[str, Any]] = []
    seen_chat: set[str] = set()
    for idx, r in enumerate(raw_chat):
        audit_counts["chat_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["chat_drop_truncated"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["chat_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if "<|im_start|>" in u_txt or "<|im_end|>" in u_txt or "<|im_start|>" in a_txt or "<|im_end|>" in a_txt:
            audit_counts["chat_drop_special_tok"] += 1
            continue
        if len(u_txt) < 10 or len(a_txt) < 40 or has_dock_leak(a_txt):
            audit_counts["chat_drop_short_or_leak"] += 1
            continue
        u_norm = _normalize_text(u_txt)
        if u_norm in uc_test_norm:
            audit_counts["chat_contam_uc_test"] += 1
            continue
        if u_norm in gsm_test_norm:
            audit_counts["chat_contam_gsm_test"] += 1
            continue
        if u_norm in mmlu_test_norm:
            audit_counts["chat_contam_mmlu_test"] += 1
            continue
        if u_norm in seen_chat:
            audit_counts["chat_drop_dup"] += 1
            continue
        seen_chat.add(u_norm)
        msgs = r.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 2 and all(
            isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") for m in msgs
        ) and msgs[-1].get("role") == "assistant" and not any(
            has_dock_leak(str(m.get("content") or "")) for m in msgs if m.get("role") == "assistant"
        ):
            clean_msgs = [{"role": str(m["role"]), "content": str(m["content"]).strip()} for m in msgs]
        else:
            clean_msgs = [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]
        chat_clean.append(
            _uniform_r2_row(
                messages=clean_msgs,
                source="replay_chat_self_distill",
                priority_tag=f"chat_sd_{idx}",
            )
        )

    mmlu_clean: list[dict[str, Any]] = []
    seen_mmlu: set[str] = set()
    for idx, r in enumerate(raw_mmlu):
        audit_counts["mmlu_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["mmlu_drop_truncated"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["mmlu_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if "<|im_start|>" in u_txt or "<|im_end|>" in u_txt or "<|im_start|>" in a_txt or "<|im_end|>" in a_txt:
            audit_counts["mmlu_drop_special_tok"] += 1
            continue
        if len(u_txt) < 10 or len(a_txt) < 1 or has_dock_leak(a_txt):
            audit_counts["mmlu_drop_short_or_leak"] += 1
            continue
        q_raw = str(r.get("question") or "").strip() or _extract_bare_question(u_txt, strip_choices=True)
        q_norm = _normalize_text(q_raw)
        u_norm = _normalize_text(u_txt)
        if q_norm in mmlu_test_norm or u_norm in mmlu_test_norm:
            audit_counts["mmlu_contam_mmlu_test"] += 1
            continue
        if q_norm in gsm_test_norm or u_norm in gsm_test_norm:
            audit_counts["mmlu_contam_gsm_test"] += 1
            continue
        if u_norm in uc_test_norm:
            audit_counts["mmlu_contam_uc_test"] += 1
            continue
        if q_norm in seen_mmlu:
            audit_counts["mmlu_drop_dup"] += 1
            continue
        gold = r.get("gold")
        if gold is not None:
            pred_letter = parse_mmlu_answer(a_txt)
            if pred_letter != str(gold).strip().upper():
                audit_counts["mmlu_drop_wrong_answer"] += 1
                continue
        seen_mmlu.add(q_norm)
        mmlu_clean.append(
            _uniform_r2_row(
                messages=[{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                source="replay_mmlu_self_distill",
                priority_tag=f"mmlu_sd_{r.get('prompt_variant', 'v')}_{idx}",
            )
        )

    gsm_tok = tokenize_last_assistant_parallel(gsm_clean, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    chat_tok = tokenize_last_assistant_parallel(chat_clean, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    mmlu_tok = tokenize_last_assistant_parallel(mmlu_clean, tok_path=tok_path, cfg_path=cfg_path, workers=workers)

    gsm_kept: list[dict[str, Any]] = []
    for r, (sl, inc, exc, sp) in zip(gsm_clean, gsm_tok, strict=True):
        if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
            gsm_kept.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
        else:
            audit_counts["gsm_drop_max_seq"] += 1

    chat_kept: list[dict[str, Any]] = []
    for r, (sl, inc, exc, sp) in zip(chat_clean, chat_tok, strict=True):
        if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
            chat_kept.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
        else:
            audit_counts["chat_drop_max_seq"] += 1

    mmlu_kept: list[dict[str, Any]] = []
    for r, (sl, inc, exc, sp) in zip(mmlu_clean, mmlu_tok, strict=True):
        if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
            mmlu_kept.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
        else:
            audit_counts["mmlu_drop_max_seq"] += 1

    return gsm_kept, chat_kept, mmlu_kept, {
        "gsm_files": [str(p) for p in g_paths],
        "chat_files": [str(p) for p in c_paths],
        "mmlu_files": [str(p) for p in m_paths],
        "counts": dict(sorted(audit_counts.items())),
        "gsm_kept": len(gsm_kept),
        "chat_kept": len(chat_kept),
        "mmlu_kept": len(mmlu_kept),
        "gsm_exact_eval_prompt_raw_count": sum(1 for r in gsm_kept if r.get("_exact_eval_prompt")),
    }


def calibrate_self_distilled_replay(
    *,
    gsm_pool: list[dict[str, Any]],
    chat_pool: list[dict[str, Any]],
    mmlu_pool: list[dict[str, Any]] | None = None,
    spacebench_incl_total: int,
    spacebench_excl_total: int,
    target_replay_share: float,
    min_replay_share: float,
    max_replay_share: float,
    gsm_token_fraction: float,
    mmlu_token_fraction: float = DEFAULT_MMLU_TOKEN_FRACTION,
    max_exact_eval_prompt_frac: float,
    min_gsm_median_tokens: float,
    min_gsm_mean_tokens: float,
    split_seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]], dict[str, Any]]:
    """Select Base self-distilled GSM8K + Chat (+ optional MMLU-aux) hitting 30-40% loss share & <=15% eval prompt."""
    target_replay_incl = int(round(spacebench_incl_total * target_replay_share / (1.0 - target_replay_share)))
    eff_mmlu_frac = mmlu_token_fraction if mmlu_pool else 0.0
    target_mmlu_incl = int(round(target_replay_incl * eff_mmlu_frac))
    target_gsm_incl = int(round(target_replay_incl * gsm_token_fraction))
    target_chat_incl = max(0, target_replay_incl - target_gsm_incl - target_mmlu_incl)

    rng_g = random.Random(f"{split_seed}:r2_cal_gsm")
    rng_c = random.Random(f"{split_seed}:r2_cal_chat")
    rng_m = random.Random(f"{split_seed}:r2_cal_mmlu")

    # 1. Select Base self-distilled MMLU-aux rows (if available).
    sel_mmlu: list[dict[str, Any]] = []
    mmlu_incl = mmlu_excl = 0
    if mmlu_pool and target_mmlu_incl > 0:
        mmlu_order = list(mmlu_pool)
        rng_m.shuffle(mmlu_order)
        for r in mmlu_order:
            if mmlu_incl >= target_mmlu_incl:
                break
            sel_mmlu.append(r)
            mmlu_incl += int(r["_tok_incl"])
            mmlu_excl += int(r["_tok_excl"])

    # 2. Pick varied-prompt GSM8K rows first, capping exact eval-prompt rows at <= max_exact_eval_prompt_frac.
    varied_gsm = [r for r in gsm_pool if not r.get("_exact_eval_prompt")]
    exact_gsm = [r for r in gsm_pool if r.get("_exact_eval_prompt")]
    rng_g.shuffle(varied_gsm)
    rng_g.shuffle(exact_gsm)

    sel_gsm: list[dict[str, Any]] = []
    gsm_incl = gsm_excl = 0
    # Reserve up to ~12% of GSM8K budget for exact-eval prompt rows so prompt diversity includes all 7 variants.
    varied_goal = int(round(target_gsm_incl * (1.0 - min(0.12, max_exact_eval_prompt_frac)))) if exact_gsm else target_gsm_incl
    for r in varied_gsm:
        if gsm_incl >= varied_goal:
            break
        sel_gsm.append(r)
        gsm_incl += int(r["_tok_incl"])
        gsm_excl += int(r["_tok_excl"])

    n_varied = len(sel_gsm)
    if max_exact_eval_prompt_frac >= 1.0:
        max_exact_allowed = len(exact_gsm)
    else:
        max_exact_allowed = int(
            math.floor((max_exact_eval_prompt_frac * n_varied) / max(1e-9, 1.0 - max_exact_eval_prompt_frac))
        )
    exact_added = 0
    for r in exact_gsm:
        if gsm_incl >= target_gsm_incl or exact_added >= max_exact_allowed:
            break
        sel_gsm.append(r)
        gsm_incl += int(r["_tok_incl"])
        gsm_excl += int(r["_tok_excl"])
        exact_added += 1

    # Top up GSM8K with remaining varied rows if still under target_gsm_incl.
    if gsm_incl < target_gsm_incl:
        for r in varied_gsm[n_varied:]:
            if gsm_incl >= target_gsm_incl:
                break
            sel_gsm.append(r)
            gsm_incl += int(r["_tok_incl"])
            gsm_excl += int(r["_tok_excl"])

    # 3. Select Base self-distilled Chat rows to hit exact target_replay_incl.
    chat_order = list(chat_pool)
    rng_c.shuffle(chat_order)
    sel_chat: list[dict[str, Any]] = []
    chat_incl = chat_excl = 0
    chat_goal = max(target_chat_incl, target_replay_incl - gsm_incl - mmlu_incl)
    for r in chat_order:
        if chat_incl >= chat_goal:
            break
        sel_chat.append(r)
        chat_incl += int(r["_tok_incl"])
        chat_excl += int(r["_tok_excl"])

    if not sel_gsm:
        raise RuntimeError("Zero Base self-distilled GSM8K rows selected!")
    if not sel_chat:
        raise RuntimeError("Zero Base self-distilled Chat rows selected!")

    # Hard Gate 4: GSM8K CoT native length & <=15% exact eval-prompt wording.
    gsm_incl_lens = [int(r["_tok_incl"]) for r in sel_gsm]
    gsm_med = float(statistics.median(gsm_incl_lens))
    gsm_mean = float(sum(gsm_incl_lens) / len(gsm_incl_lens))
    exact_frac = exact_added / len(sel_gsm)
    if exact_frac > max_exact_eval_prompt_frac + 1e-9:
        raise AssertionError(
            f"GSM8K exact eval-prompt fraction {exact_frac:.4f} > {max_exact_eval_prompt_frac:.4f}"
        )
    if gsm_med < min_gsm_median_tokens or gsm_mean < min_gsm_mean_tokens:
        raise AssertionError(
            f"GSM8K replay CoT too short for Base Qwen3 self-distillation: "
            f"median={gsm_med:.1f} (min {min_gsm_median_tokens}), mean={gsm_mean:.1f} (min {min_gsm_mean_tokens})"
        )

    # Hard Gate 2: 60-70% SpaceBench / 30-40% Replay on BOTH include_marker=True and content+eos.
    total_rp_incl = gsm_incl + chat_incl + mmlu_incl
    total_rp_excl = gsm_excl + chat_excl + mmlu_excl
    share_incl = total_rp_incl / max(1, spacebench_incl_total + total_rp_incl)
    share_excl = total_rp_excl / max(1, spacebench_excl_total + total_rp_excl)
    if not (min_replay_share <= share_incl <= max_replay_share):
        raise AssertionError(
            f"calibrated replay share (include_marker=True) {share_incl:.4f} outside "
            f"[{min_replay_share}, {max_replay_share}]"
        )
    if not (min_replay_share <= share_excl <= max_replay_share):
        raise AssertionError(
            f"calibrated replay share (content+eos) {share_excl:.4f} outside "
            f"[{min_replay_share}, {max_replay_share}]"
        )

    out_rows: list[dict[str, Any]] = []
    out_stats: list[tuple[int, int, int, int]] = []
    for r in sel_gsm + sel_chat + sel_mmlu:
        out_stats.append((int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1))
        out_rows.append({k: v for k, v in r.items() if not k.startswith("_")})

    denom = max(1, spacebench_incl_total + total_rp_incl)
    return out_rows, out_stats, {
        "target_replay_share": target_replay_share,
        "target_replay_incl_tokens": target_replay_incl,
        "gsm8k_rows": len(sel_gsm),
        "gsm8k_exact_eval_prompt_rows": exact_added,
        "gsm8k_exact_eval_prompt_fraction": round(exact_frac, 4),
        "gsm8k_tok_incl_median": round(gsm_med, 1),
        "gsm8k_tok_incl_mean": round(gsm_mean, 2),
        "gsm8k_incl_tokens": gsm_incl,
        "gsm8k_excl_tokens": gsm_excl,
        "gsm8k_share_of_total_incl": round(gsm_incl / denom, 5),
        "chat_rows": len(sel_chat),
        "chat_tok_incl_mean": round(chat_incl / len(sel_chat), 2),
        "chat_incl_tokens": chat_incl,
        "chat_excl_tokens": chat_excl,
        "chat_share_of_total_incl": round(chat_incl / denom, 5),
        "mmlu_rows": len(sel_mmlu),
        "mmlu_tok_incl_mean": round(mmlu_incl / len(sel_mmlu), 2) if sel_mmlu else 0.0,
        "mmlu_incl_tokens": mmlu_incl,
        "mmlu_excl_tokens": mmlu_excl,
        "mmlu_share_of_total_incl": round(mmlu_incl / denom, 5),
        "total_replay_rows": len(out_rows),
        "replay_share_incl_marker": round(share_incl, 5),
        "replay_share_content_eos": round(share_excl, 5),
        "spacebench_share_incl_marker": round(1.0 - share_incl, 5),
        "spacebench_share_content_eos": round(1.0 - share_excl, 5),
    }


def audit_antichatter_distribution(
    sb_rows: Sequence[dict[str, Any]],
    *,
    max_large_burn_share: float = DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE,
    large_burn_threshold_ns: float = DEFAULT_LARGE_BURN_THRESHOLD_NS,
) -> dict[str, Any]:
    """Audit 35-245m large-burn share, coast-0 share, and <15m terminal braking; assert <= max_large_burn_share."""
    by_src_mid_tot: Counter[str] = Counter()
    by_src_mid_big: Counter[str] = Counter()
    by_src_mid_c0: Counter[str] = Counter()
    by_tier_imp: dict[int, list[float]] = defaultdict(list)
    term_lt15_tot = 0
    term_lt15_overspeed = 0
    term_lt15_brake = 0

    for r in sb_rows:
        src = str(r["source"])
        act = str(r["messages"][-1]["content"])
        phys = parse_ladder16_physics(act)
        rng_m = r.get("range_m")
        cls_v = r.get("closing_m_s")
        tier = r.get("tier")
        if tier is not None:
            by_tier_imp[int(tier)].append(phys.impulse_ns)
        if rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M:
            by_src_mid_tot[src] += 1
            if phys.impulse_ns >= large_burn_threshold_ns:
                by_src_mid_big[src] += 1
            if phys.coast_ticks == 0 and not phys.is_coast_only:
                by_src_mid_c0[src] += 1
        if rng_m is not None and float(rng_m) < 15.0:
            term_lt15_tot += 1
            if cls_v is not None and float(cls_v) > 0.08:
                term_lt15_overspeed += 1
            if phys.fx_ns < 0.0:
                term_lt15_brake += 1

    tot_mid = sum(by_src_mid_tot.values())
    big_mid = sum(by_src_mid_big.values())
    c0_mid = sum(by_src_mid_c0.values())
    overall_share = big_mid / max(1, tot_mid)

    by_src_summary = {
        src: {
            "midband_rows": by_src_mid_tot[src],
            "large_burn_rows": by_src_mid_big[src],
            "large_burn_share": round(by_src_mid_big[src] / max(1, by_src_mid_tot[src]), 4),
            "coast0_burn_share": round(by_src_mid_c0[src] / max(1, by_src_mid_tot[src]), 4),
        }
        for src in sorted(by_src_mid_tot)
    }

    report = {
        "midband_range_m": [DEFAULT_MIDBAND_RANGE_MIN_M, DEFAULT_MIDBAND_RANGE_MAX_M],
        "large_burn_threshold_ns": large_burn_threshold_ns,
        "max_allowed_large_burn_share": max_large_burn_share,
        "midband_total_rows": tot_mid,
        "midband_large_burn_rows": big_mid,
        "midband_large_burn_share": round(overall_share, 5),
        "midband_coast0_burn_share": round(c0_mid / max(1, tot_mid), 5),
        "by_source": by_src_summary,
        "mean_impulse_ns_by_tier": {
            f"tier{t}": round(sum(v) / max(1, len(v)), 1) for t, v in sorted(by_tier_imp.items())
        },
        "terminal_lt15m_rows": term_lt15_tot,
        "terminal_lt15m_overspeed_rows": term_lt15_overspeed,
        "terminal_lt15m_retro_brake_rows": term_lt15_brake,
        "passed": overall_share <= max_large_burn_share,
    }
    if overall_share > max_large_burn_share:
        raise AssertionError(
            f"ANTI-CHATTER GATE FAILED: 35-245m >=1500 N*s share {overall_share:.4f} > {max_large_burn_share:.4f}"
        )
    return report


def enforce_midband_chatter_cap(
    dagger_rows: list[dict[str, Any]],
    static_sb_rows: Sequence[dict[str, Any]],
    *,
    max_share: float = 0.125,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[list[dict[str, Any]], int]:
    """If combined mid-band large-burn share exceeds ``max_share``, prune large-burn mid-band DAgger rows."""
    static_mid_tot = 0
    static_mid_big = 0
    for r in static_sb_rows:
        rng_m = r.get("range_m")
        if rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M:
            static_mid_tot += 1
            if (r.get("action_impulse_ns") or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                static_mid_big += 1

    dag_mid_big_idx: list[int] = []
    dag_mid_tot = 0
    for idx, r in enumerate(dagger_rows):
        rng_m = r.get("range_m")
        if rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M:
            dag_mid_tot += 1
            if (r.get("action_impulse_ns") or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                dag_mid_big_idx.append(idx)

    tot_mid = static_mid_tot + dag_mid_tot
    tot_big = static_mid_big + len(dag_mid_big_idx)
    if tot_mid == 0 or (tot_big / tot_mid) <= max_share:
        return dagger_rows, 0

    # Solve (tot_big - drop) / (tot_mid - drop) <= max_share -> drop >= (tot_big - max_share * tot_mid) / (1 - max_share).
    drop_n = int(math.ceil((tot_big - max_share * tot_mid) / max(1e-6, 1.0 - max_share)))
    drop_n = min(drop_n, len(dag_mid_big_idx))
    rng = random.Random(f"{split_seed}:prune_chatter")
    rng.shuffle(dag_mid_big_idx)
    drop_set = set(dag_mid_big_idx[:drop_n])
    kept = [r for i, r in enumerate(dagger_rows) if i not in drop_set]
    return kept, drop_n


def upload_private_r2_dataset(local_dir: Path, *, repo_id: str, path_in_repo: str) -> dict[str, Any]:
    """Upload train.jsonl, test.jsonl, dataset_meta.json to a verified PRIVATE HF dataset repo and byte-check."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not info.private:
        raise RuntimeError(f"REFUSING upload: {repo_id} is not private!")
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=f"Upload {path_in_repo} (Anti-Chatter DAgger R2 + Base Self-Distilled CoT Replay)",
    )
    expected = {f"{path_in_repo}/{f.name}": f.stat().st_size for f in sorted(local_dir.iterdir()) if f.is_file()}
    remote: dict[str, int] = {}
    for entry in api.list_repo_tree(repo_id=repo_id, path_in_repo=path_in_repo, repo_type="dataset", recursive=True):
        if getattr(entry, "size", None) is not None:
            remote[entry.path] = int(entry.size)
    mismatches = {k: (v, remote.get(k)) for k, v in expected.items() if remote.get(k) != v}
    if mismatches:
        raise RuntimeError(f"HF upload byte-size mismatch: {mismatches}")
    return {
        "repo_id": repo_id,
        "path_in_repo": path_in_repo,
        "private": bool(info.private),
        "commit_oid": getattr(commit, "oid", None),
        "files": expected,
    }


def build_dagger_r2_dataset(
    *,
    rollout_paths: Sequence[str | Path],
    static_dir: Path,
    self_distill_dir: Path,
    output_dir: Path,
    gsm8k_self_distill: Sequence[Path] | None = None,
    chat_self_distill: Sequence[Path] | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    dagger_target: int = DEFAULT_DAGGER_R2_TARGET,
    tail_len: int = DEFAULT_TAIL_LEN,
    min_trigger_gap: int = 10,
    max_takeovers_per_episode: int = 14,
    dead_tail_streak: int = 8,
    target_replay_share: float = DEFAULT_TARGET_REPLAY_SHARE,
    min_replay_share: float = DEFAULT_MIN_REPLAY_SHARE,
    max_replay_share: float = DEFAULT_MAX_REPLAY_SHARE,
    gsm_token_fraction: float = DEFAULT_GSM8K_TOKEN_FRACTION,
    max_large_burn_share: float = DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE,
    max_exact_eval_prompt_frac: float = DEFAULT_MAX_EXACT_EVAL_PROMPT_FRAC,
    min_gsm_median_tokens: float = DEFAULT_MIN_GSM_COT_MEDIAN_TOKENS,
    min_gsm_mean_tokens: float = DEFAULT_MIN_GSM_COT_MEAN_TOKENS,
    max_total_train_rows: int = DEFAULT_MAX_TOTAL_TRAIN_ROWS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 4,
    upload_repo: str | None = None,
    upload_subdir: str = "dagger_r2_v1",
) -> dict[str, Any]:
    """Assemble, hard-gate audit, write, and optionally upload the complete ``dagger_r2_v1`` dataset."""
    t0 = time.monotonic()
    lib_path = resolve_library_path()
    ffi_sha256 = verify_library_sha256(lib_path)
    tok_path, cfg_path = resolve_qwen3_tokenizer_files(model_id)

    # 1. Load pre-staged CPU static pools.
    static_meta = json.loads((static_dir / "static_pools_meta.json").read_text(encoding="utf-8"))
    anchor_pool = _load_static_jsonl(static_dir / "r2_anchors.jsonl")
    cpu_noise_pool = _load_static_jsonl(static_dir / "r2_cpu_noise_tails.jsonl")
    r1_retained_pool = _load_static_jsonl(static_dir / "r1_retained_clean.jsonl")
    val_pool = _load_static_jsonl(static_dir / "val_400.jsonl")

    # 2. Load & strictly validate on-policy dagger_r1_100 rollouts (0 eval seeds!).
    episodes = load_rollout_episodes(rollout_paths)
    ep_flights = [_extract_tier_seed(ep) for ep in episodes]
    require_non_eval_seeds([s for _, s in ep_flights])
    print(
        f"[dagger-r2] FFI sha256={ffi_sha256[:16]}... | loaded {len(episodes)} rollouts "
        f"({len(set(ep_flights))} unique flights, 0 eval seeds)",
        flush=True,
    )

    # 3. Replay on-policy rollouts & extract verified strict-dockable 10-15-turn rule:4 takeover tails.
    t_rep = time.monotonic()
    n_workers = max(1, workers)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, ep in enumerate(episodes):
        shards[i % n_workers].append(ep)
    tasks = [
        {
            "worker_id": wi,
            "lib_path": lib_path,
            "episodes": shards[wi],
            "encoding_name": "ladder16",
            "history_turns": DEFAULT_HISTORY_TURNS,
            "tail_len": tail_len,
            "min_trigger_gap": min_trigger_gap,
            "max_takeovers_per_episode": max_takeovers_per_episode,
            "dead_tail_streak": dead_tail_streak,
        }
        for wi in range(n_workers)
        if shards[wi]
    ]
    verified_tails: list[dict[str, Any]] = []
    replay_stats: Counter[str] = Counter()
    if len(tasks) == 1:
        res = _replay_r2_takeovers_worker(tasks[0])
        verified_tails.extend(res["tails"])
        replay_stats.update(res["stats"])
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for res in pool.map(_replay_r2_takeovers_worker, tasks):
                verified_tails.extend(res["tails"])
                replay_stats.update(res["stats"])

    dagger_rows, dagger_select_stats = select_antichatter_r2_tails(
        verified_tails, target_rows=dagger_target, split_seed=split_seed
    )
    print(
        f"[dagger-r2] replayed {replay_stats['episodes_replayed']} episodes in {time.monotonic() - t_rep:.1f}s: "
        f"visited={replay_stats['states_visited']} triggers_checked={replay_stats['triggers_checked']} "
        f"strict_tails={replay_stats['triggers_strict_dockable']} unrec={replay_stats['triggers_unrec_filtered']} "
        f"-> selected={len(dagger_rows)} rows",
        flush=True,
    )

    # 4. Enforce mid-band anti-chatter safety margin (<= 12.5% pre-prune, hard-assert <= 15.0%).
    static_sb_raw = anchor_pool + cpu_noise_pool + r1_retained_pool
    dagger_rows, pruned_chatter_n = enforce_midband_chatter_cap(
        dagger_rows, static_sb_raw, max_share=min(0.125, max_large_burn_share - 0.01), split_seed=split_seed
    )

    # 5. Tokenize DAgger R2 rows and drop any exceeding max_seq_len.
    dagger_tok = tokenize_last_assistant_parallel(dagger_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    dagger_clean: list[dict[str, Any]] = []
    dagger_stats: list[tuple[int, int, int, int]] = []
    for r, st in zip(dagger_rows, dagger_tok, strict=True):
        if st[0] <= max_seq_len and st[3] == 1 and st[1] > 0:
            dagger_clean.append(r)
            dagger_stats.append(st)

    static_sb_clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in static_sb_raw]
    static_sb_stats = [(int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1) for r in static_sb_raw]

    sb_train_rows = static_sb_clean + dagger_clean
    sb_train_stats = static_sb_stats + dagger_stats
    sb_incl_total = sum(st[1] for st in sb_train_stats)
    sb_excl_total = sum(st[2] for st in sb_train_stats)

    # 6. Hard Gate 1: Anti-Chatter Audit (35-245m >= 1,500 N*s share <= 15.0%).
    antichatter_audit = audit_antichatter_distribution(
        sb_train_rows, max_large_burn_share=max_large_burn_share
    )
    print(
        f"[dagger-r2] anti-chatter audit PASSED: 35-245m >=1500 N*s = "
        f"{antichatter_audit['midband_large_burn_rows']}/{antichatter_audit['midband_total_rows']} "
        f"({antichatter_audit['midband_large_burn_share'] * 100:.2f}% <= {max_large_burn_share * 100:.1f}%)",
        flush=True,
    )

    # 7. Hard Gates 2, 3, 4: Load, contamination-audit, and calibrate Base self-distilled GSM8K + Chat + MMLU replay.
    holdouts = _load_eval_holdout_texts()
    gsm_train_gold = _load_gsm8k_train_gold_map()
    gsm_pool, chat_pool, mmlu_pool, sd_load_audit = load_and_audit_self_distilled_replay(
        self_distill_dir=self_distill_dir,
        gsm8k_files=gsm8k_self_distill,
        chat_files=chat_self_distill,
        holdouts=holdouts,
        gsm_train_gold=gsm_train_gold,
        tok_path=tok_path,
        cfg_path=cfg_path,
        max_seq_len=max_seq_len,
        workers=workers,
    )

    replay_rows, replay_stats_tok, replay_cal = calibrate_self_distilled_replay(
        gsm_pool=gsm_pool,
        chat_pool=chat_pool,
        mmlu_pool=mmlu_pool,
        spacebench_incl_total=sb_incl_total,
        spacebench_excl_total=sb_excl_total,
        target_replay_share=target_replay_share,
        min_replay_share=min_replay_share,
        max_replay_share=max_replay_share,
        gsm_token_fraction=gsm_token_fraction,
        max_exact_eval_prompt_frac=max_exact_eval_prompt_frac,
        min_gsm_median_tokens=min_gsm_median_tokens,
        min_gsm_mean_tokens=min_gsm_mean_tokens,
        split_seed=split_seed,
    )
    print(
        f"[dagger-r2] calibrated self-distilled replay: GSM8K={replay_cal['gsm8k_rows']} "
        f"(med={replay_cal['gsm8k_tok_incl_median']} tok, exact_eval_p={replay_cal['gsm8k_exact_eval_prompt_fraction']*100:.1f}%) "
        f"+ Chat={replay_cal['chat_rows']} + MMLU={replay_cal['mmlu_rows']} | "
        f"SB={replay_cal['spacebench_share_incl_marker']*100:.2f}% / Replay={replay_cal['replay_share_incl_marker']*100:.2f}% (incl_marker), "
        f"SB={replay_cal['spacebench_share_content_eos']*100:.2f}% / Replay={replay_cal['replay_share_content_eos']*100:.2f}% (content+eos)",
        flush=True,
    )

    # 8. Merge, shuffle deterministically, and assert row budget cap.
    all_train_paired = list(zip(sb_train_rows + replay_rows, sb_train_stats + replay_stats_tok, strict=True))
    if len(all_train_paired) > max_total_train_rows:
        raise AssertionError(
            f"total_train_rows {len(all_train_paired)} exceeds budget cap {max_total_train_rows}"
        )
    rng_shuf = random.Random(f"{split_seed}:r2_train_shuffle")
    rng_shuf.shuffle(all_train_paired)
    final_train_rows = [r for r, _ in all_train_paired]
    final_train_stats = [st for _, st in all_train_paired]

    val_clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in val_pool]
    val_stats = [(int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1) for r in val_pool]

    # 9. Final verification: grammar, system prompt, exact Qwen3 token audit, & full contamination audit.
    sb_train_verify = _verify_spacebench_single_label(sb_train_rows, label="r2_spacebench_train")
    sb_val_verify = _verify_spacebench_single_label(val_clean, label="r2_spacebench_val")
    train_tok_audit = summarize_last_token_audit(final_train_rows, final_train_stats, max_seq_len=max_seq_len)
    val_tok_audit = summarize_last_token_audit(val_clean, val_stats, max_seq_len=max_seq_len)

    # Final double-check of SpaceBench & replay contamination across ALL 6 holdouts.
    sb_train_flights = {
        (int(r["tier"]), int(r["seed"]))
        for r in sb_train_rows
        if r.get("tier") is not None and r.get("seed") is not None
    }
    sb_val_flights = {
        (int(r["tier"]), int(r["seed"]))
        for r in val_clean
        if r.get("tier") is not None and r.get("seed") is not None
    }
    require_non_eval_seeds([s for _, s in (sb_train_flights | sb_val_flights)])
    sb_contam = audit_contamination(
        train_flights=sb_train_flights,
        val_flights=sb_val_flights,
        train_rows=[{**r, "source": "spacebench"} for r in sb_train_rows],
        val_rows=val_clean,
        check_eval_displays=True,
        encoding_name="ladder16",
    )
    if not sb_contam["passed"]:
        raise AssertionError(f"SpaceBench contamination audit FAILED: {sb_contam}")

    # Re-verify zero string overlap of final replay rows against GSM8K test, MMLU test, UltraChat test_sft.
    replay_contam = {"gsm8k_test": 0, "mmlu_test": 0, "ultrachat_test_sft": 0, "chat_dock_leaks": 0}
    for r in replay_rows:
        u_txt = str(r["messages"][0]["content"])
        a_txt = str(r["messages"][-1]["content"])
        u_norm = _normalize_text(u_txt)
        is_mmlu_src = str(r.get("source", "")).startswith("replay_mmlu")
        q_part = _extract_bare_question(u_txt, strip_choices=is_mmlu_src)
        q_norm = _normalize_text(q_part)
        if u_norm in holdouts["gsm8k_test"] or q_norm in holdouts["gsm8k_test"]:
            replay_contam["gsm8k_test"] += 1
        if u_norm in holdouts["mmlu_test"] or q_norm in holdouts["mmlu_test"]:
            replay_contam["mmlu_test"] += 1
        if u_norm in holdouts["ultrachat_test_sft"] or q_norm in holdouts["ultrachat_test_sft"]:
            replay_contam["ultrachat_test_sft"] += 1
        if has_dock_leak(a_txt):
            replay_contam["chat_dock_leaks"] += 1
    if any(v > 0 for v in replay_contam.values()):
        raise AssertionError(f"Replay contamination/leak check FAILED: {replay_contam}")

    # 10. Write train.jsonl, test.jsonl, dataset_meta.json.
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    test_path = output_dir / "test.jsonl"
    with open(train_path, "w", encoding="utf-8") as fh:
        for r in final_train_rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    with open(test_path, "w", encoding="utf-8") as fh:
        for r in val_clean:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")

    meta: dict[str, Any] = {
        "dataset_name": "dagger_r2_v1",
        "model_tokenizer": model_id,
        "ffi_library_sha256": ffi_sha256,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "encoding": "ladder16",
        "teacher": "rule4",
        "history_turns": DEFAULT_HISTORY_TURNS,
        "train_on_last_assistant_only_target": True,
        "split_seed": split_seed,
        "train_rows": len(final_train_rows),
        "val_rows": len(val_clean),
        "train_r2_anchor_rows": len(anchor_pool),
        "train_cpu_noise_tail_rows": len(cpu_noise_pool),
        "train_r1_retained_rows": len(r1_retained_pool),
        "train_dagger_r2_tail_rows": len(dagger_clean),
        "train_dagger_r2_pruned_chatter_rows": pruned_chatter_n,
        "train_replay_rows": len(replay_rows),
        "dagger_r2_replay_stats": dict(sorted(replay_stats.items())),
        "dagger_r2_selection_stats": dagger_select_stats,
        "antichatter_audit": antichatter_audit,
        "self_distill_load_audit": sd_load_audit,
        "replay_calibration": replay_cal,
        "spacebench_train_verification": sb_train_verify,
        "spacebench_val_verification": sb_val_verify,
        "train_token_audit": train_tok_audit,
        "val_token_audit": val_tok_audit,
        "spacebench_contamination_audit": sb_contam,
        "replay_contamination_audit": replay_contam,
        "holdout_sizes_checked": {k: len(v) for k, v in holdouts.items()},
        "static_pools_val_flights_count": static_meta["val_flights_count"],
        "files": {
            "train.jsonl": {"bytes": train_path.stat().st_size, "rows": len(final_train_rows)},
            "test.jsonl": {"bytes": test_path.stat().st_size, "rows": len(val_clean)},
        },
        "total_build_elapsed_s": round(time.monotonic() - t0, 2),
    }
    (output_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if upload_repo:
        receipt = upload_private_r2_dataset(output_dir, repo_id=upload_repo, path_in_repo=upload_subdir)
        meta["upload_receipt"] = receipt
        (output_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_self_test(*, static_dir: Path, workers: int = 2) -> dict[str, Any]:
    """End-to-end synthetic self-test verifying anti-chatter triggers, 12-turn tails, self-distill gates & refusal."""
    import tempfile

    lib_path = resolve_library_path()
    lib = ffi.load_library(lib_path)
    enc = encoding_code("ladder16")
    spec = teacher_code("rule4")
    assert spec is not None
    t_kind, t_param = spec

    with tempfile.TemporaryDirectory(prefix="dagger_r2_selftest_") as tmp:
        tmp_p = Path(tmp)
        rollout_file = tmp_p / "mock_r2_rollouts.jsonl"
        sd_dir = tmp_p / "mock_self_distill"
        sd_dir.mkdir(parents=True, exist_ok=True)
        out_dir = tmp_p / "out"

        # 1. Synthesize 6 mock dagger_r1_100 rollouts on fresh DAGGER_R2_SEEDS (50000..50005)
        #    with deliberate coast-0 thrust reversals, fuel waste, and terminal overspeed!
        with open(rollout_file, "w", encoding="utf-8") as fh:
            for tier_idx, tier in enumerate(TIERS):
                seed = 50000 + tier_idx
                fl = ffi.Flight(tier, seed, teacher=True, lib=lib)
                try:
                    turn_log: list[dict[str, Any]] = []
                    for step_i in range(45):
                        t_act = fl.teacher_action(t_kind, t_param, enc)
                        if step_i == 4:
                            act = "fire 0:50 4:50 8:50 12:50 coast 0"
                        elif step_i == 5:
                            # Direct opposite-axis coast-0 reversal chatter!
                            act = "fire 1:50 5:50 9:50 13:50 coast 0"
                        elif step_i == 16:
                            act = "fire 10:67 14:67 coast 0"
                        elif step_i == 17:
                            act = "fire 11:67 15:67 coast 0"
                        elif step_i == 22:
                            # Inject a parse_error to verify invalid-action handling.
                            turn_log.append(
                                {"turn": len(turn_log), "status": "parse_error", "raw_text": "bad", "error_message": "bad"}
                            )
                            act = t_act
                        else:
                            act = t_act
                        turn_log.append({"turn": len(turn_log), "status": "ok", "raw_text": act})
                        if fl.step(act, enc).outcome != 0:
                            break
                    ep = {
                        "type": "episode",
                        "id": f"t{tier}_s{seed}",
                        "sample_index": 0,
                        "info": {"tier": tier, "seed": seed, "turn_log": turn_log},
                    }
                    fh.write(json.dumps(ep) + "\n")
                finally:
                    fl.close()

        # 2. Create mock Base self-distilled GSM8K-train CoT (>=200 tokens, varied prompts, 100% correct)
        #    and mock Base self-distilled Chat rows (0 test overlap, 0 dock leaks).
        gsm_gold_map = _load_gsm8k_train_gold_map()
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        gsm_train_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
        gsm_train_raw = pq.read_table(gsm_train_p).to_pylist()
        prompt_templates = [
            "Please work through this arithmetic word problem carefully and show every step.\n\n{q}",
            "Let's solve the math question below step by step, explaining our reasoning clearly.\n\n{q}",
            "Calculate the answer to the following word problem with clear step-by-step reasoning.\n\n{q}",
            "Solve the following math problem step by step. Put your final numeric answer at the end as '#### <number>'.\n\nProblem: {q}",
        ]
        # Construct realistic ~220-token CoT responses verified against exact gold answers.
        with open(sd_dir / "gsm8k_self_distill.jsonl", "w", encoding="utf-8") as fh:
            for idx, item in enumerate(gsm_train_raw[:2500]):
                q = str(item["question"]).strip()
                gold = gsm_gold_map.get(_normalize_text(q))
                if not gold:
                    continue
                tmpl = prompt_templates[3] if (idx % 10 == 0) else prompt_templates[idx % 3]
                u_txt = tmpl.format(q=q)
                raw_ans = re.sub(r"<<[^<>]*>>", "", str(item["answer"])).strip()
                expanded = (
                    "To solve this problem, let's carefully identify each quantity given in the statement "
                    "and work through the arithmetic step by step without skipping any intermediate values.\n\n"
                    f"First, let's break down the steps:\n{raw_ans}\n\n"
                    "Let's double-check each intermediate calculation to make sure the units, totals, and "
                    "differences are consistent with every condition in the problem statement. Everything checks "
                    f"out cleanly, so the final numeric result is {gold}.\n\n#### {gold}"
                )
                fh.write(
                    json.dumps(
                        {
                            "question": q,
                            "gold": gold,
                            "correct": True,
                            "finish_reason": "stop",
                            "messages": [{"role": "user", "content": u_txt}, {"role": "assistant", "content": expanded}],
                        }
                    )
                    + "\n"
                )

        # Mock Base self-distilled Chat rows (distinct synthetic prompts, 0 test_sft overlap).
        with open(sd_dir / "chat_self_distill.jsonl", "w", encoding="utf-8") as fh:
            for idx in range(1500):
                u_txt = f"Explain concept #{idx} in software engineering reliability and give two practical examples."
                a_txt = (
                    f"In software engineering reliability (topic #{idx}), designing predictable systems starts with "
                    "clear boundaries, idempotent state transitions, and explicit observability. First, isolate "
                    "side effects behind deterministic interfaces so retries never corrupt state. Second, measure "
                    "tail latency and error budgets continuously rather than relying on averages alone. For example, "
                    "a payment worker using an idempotency key safely replays network timeouts, and a circuit breaker "
                    "sheds load gracefully before queues exhaust memory. Combining automated health checks with "
                    "gradual rollouts keeps regressions contained and straightforward to diagnose."
                )
                fh.write(
                    json.dumps(
                        {
                            "finish_reason": "stop",
                            "messages": [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                        }
                    )
                    + "\n"
                )

        # 3. Verify DEV_SEEDS refusal works.
        refused_dev = False
        try:
            require_non_eval_seeds([2000])
        except ValueError:
            refused_dev = True
        assert refused_dev, "require_non_eval_seeds failed to reject DEV seed 2000!"

        # 4. Run full R2 assembly & all 4 hard pre-GPU gates on the synthetic inputs.
        meta = build_dagger_r2_dataset(
            rollout_paths=[rollout_file],
            static_dir=static_dir,
            self_distill_dir=sd_dir,
            output_dir=out_dir,
            dagger_target=200,
            tail_len=12,
            min_trigger_gap=6,
            workers=workers,
        )
        assert meta["antichatter_audit"]["passed"] is True
        assert meta["spacebench_contamination_audit"]["passed"] is True
        assert all(v == 0 for v in meta["replay_contamination_audit"].values())
        assert meta["train_token_audit"]["truncated_rows"] == 0
        assert meta["train_token_audit"]["zero_span_rows"] == 0
        assert meta["replay_calibration"]["gsm8k_exact_eval_prompt_fraction"] <= 0.15
        assert 0.60 <= meta["train_token_audit"]["spacebench_share_incl_marker"] <= 0.70
        assert 0.30 <= meta["train_token_audit"]["replay_share_incl_marker"] <= 0.40
        assert 0.60 <= meta["train_token_audit"]["spacebench_share_content_eos"] <= 0.70
        assert 0.30 <= meta["train_token_audit"]["replay_share_content_eos"] <= 0.40
        assert meta["dagger_r2_replay_stats"]["triggers_strict_dockable"] >= 6
        return {
            "self_test_passed": True,
            "refused_dev_seed": refused_dev,
            "mock_train_rows": meta["train_rows"],
            "mock_dagger_r2_rows": meta["train_dagger_r2_tail_rows"],
            "mock_triggers_strict": meta["dagger_r2_replay_stats"]["triggers_strict_dockable"],
            "mock_midband_large_burn_share": meta["antichatter_audit"]["midband_large_burn_share"],
            "mock_sb_share_incl": meta["train_token_audit"]["spacebench_share_incl_marker"],
            "mock_replay_share_incl": meta["train_token_audit"]["replay_share_incl_marker"],
            "mock_gsm_med_tok": meta["replay_calibration"]["gsm8k_tok_incl_median"],
            "mock_gsm_exact_eval_frac": meta["replay_calibration"]["gsm8k_exact_eval_prompt_fraction"],
            "holdout_sizes_checked": meta["holdout_sizes_checked"],
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build & audit Anti-Chatter DAgger Round 2 dataset (dagger_r2_v1).")
    p.add_argument("--prepare_static_only", action="store_true", help="Pre-stage CPU anchors, noise tails, R1 clean & val.")
    p.add_argument("--self_test", action="store_true", help="Run end-to-end synthetic self-test.")
    p.add_argument("--expert_jsonl", default=DEFAULT_EXPERT_JSONL)
    p.add_argument("--r1_train_jsonl", default=DEFAULT_R1_TRAIN_JSONL)
    p.add_argument("--static_dir", default=DEFAULT_STATIC_DIR)
    p.add_argument("--rollout_paths", nargs="+", default=[DEFAULT_ROLLOUTS_DIR])
    p.add_argument("--self_distill_dir", default=DEFAULT_SELF_DISTILL_DIR)
    p.add_argument("--gsm8k_self_distill", nargs="*", default=None)
    p.add_argument("--chat_self_distill", nargs="*", default=None)
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    p.add_argument("--anchor_target", type=int, default=DEFAULT_ANCHOR_TARGET)
    p.add_argument("--cpu_noise_target", type=int, default=DEFAULT_CPU_NOISE_TARGET)
    p.add_argument("--retained_r1_target", type=int, default=DEFAULT_RETAINED_R1_TARGET)
    p.add_argument("--dagger_target", type=int, default=DEFAULT_DAGGER_R2_TARGET)
    p.add_argument("--val_target", type=int, default=DEFAULT_VAL_TARGET)
    p.add_argument("--tail_len", type=int, default=DEFAULT_TAIL_LEN)
    p.add_argument("--cpu_noise_tail_len", type=int, default=DEFAULT_CPU_NOISE_TAIL_LEN)
    p.add_argument("--min_trigger_gap", type=int, default=10)
    p.add_argument("--max_takeovers_per_episode", type=int, default=14)
    p.add_argument("--dead_tail_streak", type=int, default=8)
    p.add_argument("--target_replay_share", type=float, default=DEFAULT_TARGET_REPLAY_SHARE)
    p.add_argument("--min_replay_share", type=float, default=DEFAULT_MIN_REPLAY_SHARE)
    p.add_argument("--max_replay_share", type=float, default=DEFAULT_MAX_REPLAY_SHARE)
    p.add_argument("--gsm_token_fraction", type=float, default=DEFAULT_GSM8K_TOKEN_FRACTION)
    p.add_argument("--max_large_burn_share", type=float, default=DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE)
    p.add_argument("--max_exact_eval_prompt_frac", type=float, default=DEFAULT_MAX_EXACT_EVAL_PROMPT_FRAC)
    p.add_argument("--min_gsm_median_tokens", type=float, default=DEFAULT_MIN_GSM_COT_MEDIAN_TOKENS)
    p.add_argument("--min_gsm_mean_tokens", type=float, default=DEFAULT_MIN_GSM_COT_MEAN_TOKENS)
    p.add_argument("--max_total_train_rows", type=int, default=DEFAULT_MAX_TOTAL_TRAIN_ROWS)
    p.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--upload_repo", default=None)
    p.add_argument("--upload_subdir", default="dagger_r2_v1")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    static_dir = Path(args.static_dir)

    if args.prepare_static_only:
        meta = build_static_r2_pools(
            expert_jsonl=Path(args.expert_jsonl),
            r1_train_jsonl=Path(args.r1_train_jsonl),
            static_dir=static_dir,
            model_id=args.model_id,
            anchor_target=args.anchor_target,
            cpu_noise_target=args.cpu_noise_target,
            retained_r1_target=args.retained_r1_target,
            val_target=args.val_target,
            cpu_noise_tail_len=args.cpu_noise_tail_len,
            max_seq_len=args.max_seq_len,
            split_seed=args.split_seed,
            workers=args.workers,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.self_test:
        res = run_self_test(static_dir=static_dir, workers=args.workers)
        print(json.dumps(res, indent=2))
        return 0

    meta = build_dagger_r2_dataset(
        rollout_paths=args.rollout_paths,
        static_dir=static_dir,
        self_distill_dir=Path(args.self_distill_dir),
        output_dir=Path(args.output_dir),
        gsm8k_self_distill=[Path(p) for p in args.gsm8k_self_distill] if args.gsm8k_self_distill else None,
        chat_self_distill=[Path(p) for p in args.chat_self_distill] if args.chat_self_distill else None,
        model_id=args.model_id,
        dagger_target=args.dagger_target,
        tail_len=args.tail_len,
        min_trigger_gap=args.min_trigger_gap,
        max_takeovers_per_episode=args.max_takeovers_per_episode,
        dead_tail_streak=args.dead_tail_streak,
        target_replay_share=args.target_replay_share,
        min_replay_share=args.min_replay_share,
        max_replay_share=args.max_replay_share,
        gsm_token_fraction=args.gsm_token_fraction,
        max_large_burn_share=args.max_large_burn_share,
        max_exact_eval_prompt_frac=args.max_exact_eval_prompt_frac,
        min_gsm_median_tokens=args.min_gsm_median_tokens,
        min_gsm_mean_tokens=args.min_gsm_mean_tokens,
        max_total_train_rows=args.max_total_train_rows,
        max_seq_len=args.max_seq_len,
        split_seed=args.split_seed,
        workers=args.workers,
        upload_repo=args.upload_repo,
        upload_subdir=args.upload_subdir,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
