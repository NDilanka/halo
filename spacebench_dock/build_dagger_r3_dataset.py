#!/usr/bin/env python3
"""Build, audit, and upload the DAgger Round 3 dataset (dagger_r3_v1).

Addresses all three bottlenecks identified in the locked DAgger R2 audit:
  1. Tier 4 mid-band cap exemption: exempts Tier 4 (thruster fault counterburns) from the
     global 35-245 m >=1,500 N*s pruning cap while keeping <=15.0% anti-chatter enforcement
     on Tiers 1, 2, 3, 5, and 6.
  2. 0-15 m terminal precision & soft-capture oversampling: boosts <15 m anchors (>=40%),
     adds a dedicated 0-10 m soft-capture lateral/attitude CPU noise regime alongside
     terminal overspeed, and adds priority P0 on-policy triggers for <10 m precision and
     Tier 4 fault under-burning.
  3. Disjoint 4-domain GenCap protection: adds disjoint instruction-following (short-format
     and single-letter compliance) and structured tool-use replay slots alongside Base
     self-distilled GSM8K CoT, MMLU-aux, and Chat, verified for 0 overlap against GSM8K test,
     MMLU test, UltraChat test_sft, google/IFEval, and BFCL holdouts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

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
from spacebench_dock.build_dagger_r2_dataset import (  # noqa: E402
    DEFAULT_CPU_NOISE_TAIL_LEN,
    DEFAULT_LARGE_BURN_THRESHOLD_NS,
    DEFAULT_MAX_EXACT_EVAL_PROMPT_FRAC,
    DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE,
    DEFAULT_MAX_REPLAY_SHARE,
    DEFAULT_MIDBAND_RANGE_MAX_M,
    DEFAULT_MIDBAND_RANGE_MIN_M,
    DEFAULT_MIN_GSM_COT_MEAN_TOKENS,
    DEFAULT_MIN_GSM_COT_MEDIAN_TOKENS,
    DEFAULT_MIN_REPLAY_SHARE,
    DEFAULT_R1_TRAIN_JSONL,
    DEFAULT_TAIL_LEN,
    DEFAULT_VAL_TARGET,
    ActionPhysics,
    _apply_chatter_or_overspeed_perturbation,
    _extract_bare_question,
    _extract_user_assistant,
    _is_exact_eval_gsm8k_prompt,
    _load_eval_holdout_texts,
    _load_gsm8k_train_gold_map,
    _rollout_verified_tail,
    _uniform_r2_row,
    is_thrust_reversal,
    parse_corridor_margin_m,
    parse_ladder16_physics,
)
from spacebench_dock.build_sft_v2_dataset import (  # noqa: E402
    DEFAULT_EXPERT_JSONL,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MODEL_ID,
    MAX_RECOVERY_ROLLOUT_TURNS,
    _distribute_int,
    is_valid_ladder16_action,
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
    teacher_code,
    verify_library_sha256,
)

DEFAULT_R3_STATIC_DIR = "/tmp/dagger_r3/static_pools"
DEFAULT_R3_ROLLOUTS_DIR = "/tmp/dagger_r3/rollouts_360"
DEFAULT_R3_SELF_DISTILL_DIR = "/tmp/dagger_r3/self_distill"
DEFAULT_R3_OUTPUT_DIR = "/tmp/dagger_r3/dagger_r3_v1"

DEFAULT_R3_ANCHOR_TARGET = 6000
DEFAULT_R3_CPU_NOISE_TARGET = 3000
DEFAULT_R3_RETAINED_R1_TARGET = 3000
DEFAULT_R3_DAGGER_TARGET = 11000
DEFAULT_R3_MAX_TOTAL_TRAIN_ROWS = 28500

DEFAULT_R3_TARGET_REPLAY_SHARE = 0.36
DEFAULT_R3_GSM8K_TOKEN_FRACTION = 0.58
DEFAULT_R3_CHAT_TOKEN_FRACTION = 0.18
DEFAULT_R3_MMLU_TOKEN_FRACTION = 0.06
DEFAULT_R3_IFEVAL_TOKEN_FRACTION = 0.09
DEFAULT_R3_TOOLUSE_TOKEN_FRACTION = 0.09

T4_EXEMPT_TIERS: frozenset[int] = frozenset({4})
# Lateral & attitude impulse pairs used for 0-10 m soft-capture perturbation synthesis.
_LATERAL_PAIRS: tuple[tuple[int, ...], ...] = ((10, 14), (11, 15), (2, 6), (3, 7))
_TORQUE_PAIRS: tuple[tuple[int, ...], ...] = ((0, 5), (1, 4), (2, 7), (3, 6))


def _apply_r3_perturbation(
    twin: ffi.Flight,
    *,
    disp: str,
    curr_act: str,
    regime: str,
    enc: int,
    rng: random.Random,
) -> tuple[bool, list[tuple[str, str]]]:
    """Inject an R3 perturbation, adding 0-10 m soft-capture lateral/attitude disturbance."""
    if regime != "terminal_soft_capture":
        return _apply_chatter_or_overspeed_perturbation(
            twin, disp=disp, curr_act=curr_act, regime=regime, enc=enc, rng=rng
        )

    steps_taken: list[tuple[str, str]] = []
    cur_disp = disp
    # Mild off-axis lateral or attitude nudge inside 1.5..10.5 m so rule:4 demonstrates precision capture.
    if rng.random() < 0.65:
        jets = rng.choice(_LATERAL_PAIRS)
        pulse = rng.choice((12, 16, 22, 29))
    else:
        jets = rng.choice(_TORQUE_PAIRS)
        pulse = rng.choice((12, 16, 22))
    coast = rng.choice((0, 8, 14))
    act1 = "fire " + " ".join(f"{j}:{pulse}" for j in sorted(jets)) + f" coast {coast}"
    if not is_valid_ladder16_action(act1):
        return False, steps_taken
    steps_taken.append((cur_disp, act1))
    if twin.step(act1, enc).outcome != 0:
        return False, steps_taken
    return True, steps_taken


def _cpu_noise_settling_worker_r3(task: dict[str, Any]) -> dict[str, Any]:
    """Generate R3 CPU noise-injected teacher settling tails with heavy 0-15 m & T4 coverage."""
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

    rng = random.Random(f"{split_seed}:r3_cpu_noise:{worker_id}")
    flights_by_tier: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for fl in flights:
        flights_by_tier[fl[0]].append(fl)
    for fls in flights_by_tier.values():
        rng.shuffle(fls)

    rows: list[dict[str, Any]] = []
    got_by_tier: dict[int, int] = defaultdict(int)
    stats: Counter[str] = Counter()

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
                picked_regimes: set[str] = set()
                last_branch_turn = -20
                for sim_turn in range(MAX_RECOVERY_ROLLOUT_TURNS):
                    if got_by_tier[tier] >= target_t or len(picked_regimes) >= 5:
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
                        # Prioritize 0-15 m terminal precision regimes on every flight.
                        if 1.8 <= rng_m <= 10.5 and "terminal_soft_capture" not in picked_regimes and rng.random() < 0.65:
                            cand_regime = "terminal_soft_capture"
                        elif 4.0 <= rng_m <= 15.5 and "terminal_overspeed" not in picked_regimes and rng.random() < 0.60:
                            cand_regime = "terminal_overspeed"
                        elif (sim_turn - last_branch_turn) >= 20:
                            if rng_m >= 252.0 and "pre250_overburn" not in picked_regimes and rng.random() < 0.14:
                                cand_regime = "pre250_overburn"
                            elif 45.0 <= rng_m <= 235.0 and "midband_chatter" not in picked_regimes and rng.random() < 0.12:
                                cand_regime = "midband_chatter"
                            elif (
                                (243.0 <= rng_m <= 257.0 or 26.0 <= rng_m <= 35.0 or 7.5 <= rng_m <= 13.5)
                                and "noisy_hold_jitter" not in picked_regimes
                                and rng.random() < 0.14
                            ):
                                cand_regime = "noisy_hold_jitter"

                    if cand_regime is not None:
                        stats["attempts"] += 1
                        twin = flight.clone()
                        try:
                            ok_p, pert_steps = _apply_r3_perturbation(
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
                                    stats[f"strict_{cand_regime}"] += 1
                                    picked_regimes.add(cand_regime)
                                    last_branch_turn = sim_turn
                                    need = target_t - got_by_tier[tier]
                                    for item in tail_items[:need]:
                                        rows.append(
                                            _uniform_r2_row(
                                                messages=item["messages"],
                                                source="spacebench_r3_cpu_noise_tail",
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


def build_static_r3_pools(
    *,
    expert_jsonl: Path,
    r1_train_jsonl: Path,
    static_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    anchor_target: int = DEFAULT_R3_ANCHOR_TARGET,
    cpu_noise_target: int = DEFAULT_R3_CPU_NOISE_TARGET,
    retained_r1_target: int = DEFAULT_R3_RETAINED_R1_TARGET,
    val_target: int = DEFAULT_VAL_TARGET,
    cpu_noise_tail_len: int = DEFAULT_CPU_NOISE_TAIL_LEN,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 4,
) -> dict[str, Any]:
    """Pre-stage R3 CPU pools with T4 counterburn exemption and >=40% <15 m terminal anchors."""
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

    # 2. Stream-sample R3 anchors via bounded reservoir sampling (O(target) RAM even on 5+ GB JSONLs)
    #    with heavy <15 m terminal precision (>=40% target share) + stratified val_400.
    anchor_tier_weights = (0.06, 0.11, 0.18, 0.26, 0.22, 0.17)
    anchor_tier_quotas = dict(zip(TIERS, _distribute_int(anchor_target, anchor_tier_weights), strict=True))
    val_tier_quotas = dict(zip(TIERS, _distribute_int(val_target, [1.0] * len(TIERS)), strict=True))
    b_names = (
        "terminal_lt10m_capture",
        "terminal_10_15m_braking",
        "noisy_hold_zone",
        "cruise_35_245m",
        "opening_0_8",
    )
    bucket_quotas: dict[tuple[int, str], int] = {}
    for tier in TIERS:
        tq = anchor_tier_quotas[tier]
        b_weights = (0.22, 0.18, 0.20, 0.30, 0.10) if tier in T4_EXEMPT_TIERS else (0.25, 0.20, 0.25, 0.20, 0.10)
        for bname, bq in zip(b_names, _distribute_int(tq, b_weights), strict=True):
            bucket_quotas[(tier, bname)] = bq

    anchor_buckets: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    anchor_seen: Counter[tuple[int, str]] = Counter()
    val_open_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    val_later_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    val_seen: Counter[tuple[int, str]] = Counter()
    res_rng = random.Random(f"{split_seed}:r3_anchor_reservoir")

    def _reservoir_put(buf: list[dict[str, Any]], cap: int, seen_n: int, item_fn: Any) -> None:
        if len(buf) < cap:
            buf.append(item_fn())
        else:
            j = res_rng.randrange(seen_n)
            if j < cap:
                buf[j] = item_fn()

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
            key = (tier, seed)

            if key in val_flights:
                if turn <= 4:
                    val_seen[(tier, "open")] += 1
                    cap_o = max(32, round(val_tier_quotas[tier] * 0.5))
                    _reservoir_put(
                        val_open_buckets[tier],
                        cap_o,
                        val_seen[(tier, "open")],
                        lambda: _uniform_r2_row(
                            messages=msgs,
                            source="spacebench_val",
                            tier=tier,
                            seed=seed,
                            turn=turn,
                            priority_tag="val_opening",
                            range_m=rng_m,
                            closing_m_s=parse_closing_m_s(disp),
                            action_impulse_ns=parse_ladder16_physics(act).impulse_ns,
                            action_coast_ticks=parse_ladder16_physics(act).coast_ticks,
                        ),
                    )
                elif turn % 5 == 0:
                    val_seen[(tier, "later")] += 1
                    cap_l = max(64, val_tier_quotas[tier] * 2)
                    _reservoir_put(
                        val_later_buckets[tier],
                        cap_l,
                        val_seen[(tier, "later")],
                        lambda: _uniform_r2_row(
                            messages=msgs,
                            source="spacebench_val",
                            tier=tier,
                            seed=seed,
                            turn=turn,
                            priority_tag="val_mid_late",
                            range_m=rng_m,
                            closing_m_s=parse_closing_m_s(disp),
                            action_impulse_ns=parse_ladder16_physics(act).impulse_ns,
                            action_coast_ticks=parse_ladder16_physics(act).coast_ticks,
                        ),
                    )
                continue

            if turn <= 8:
                bname = "opening_0_8"
            elif rng_m is not None and rng_m < 10.0:
                bname = "terminal_lt10m_capture"
            elif rng_m is not None and rng_m < 15.0:
                bname = "terminal_10_15m_braking"
            elif rng_m is not None and (242.0 <= rng_m <= 258.0 or 25.0 <= rng_m <= 36.0):
                bname = "noisy_hold_zone"
            elif rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= rng_m <= DEFAULT_MIDBAND_RANGE_MAX_M:
                bname = "cruise_35_245m"
            else:
                continue

            bkey = (tier, bname)
            anchor_seen[bkey] += 1
            cap = max(64, int(math.ceil(bucket_quotas[bkey] * 1.5)))
            _reservoir_put(
                anchor_buckets[bkey],
                cap,
                anchor_seen[bkey],
                lambda _b=bname, _rm=rng_m, _d=disp, _a=act, _m=msgs, _t=tier, _s=seed, _tr=turn: _uniform_r2_row(
                    messages=_m,
                    source="spacebench_r3_anchor",
                    tier=_t,
                    seed=_s,
                    turn=_tr,
                    priority_tag=f"anchor_{_b}",
                    range_m=_rm,
                    closing_m_s=parse_closing_m_s(_d),
                    action_impulse_ns=parse_ladder16_physics(_a).impulse_ns,
                    action_coast_ticks=parse_ladder16_physics(_a).coast_ticks,
                ),
            )

    anchor_rows: list[dict[str, Any]] = []
    for tier in TIERS:
        tq = anchor_tier_quotas[tier]
        picked_tier: list[dict[str, Any]] = []
        leftover: list[dict[str, Any]] = []
        for bname in b_names:
            bq = bucket_quotas[(tier, bname)]
            pool = anchor_buckets.pop((tier, bname), [])
            rng = random.Random(f"{split_seed}:r3_anchor:t{tier}:{bname}")
            rng.shuffle(pool)
            picked_tier.extend(pool[:bq])
            leftover.extend(pool[bq:])
        if len(picked_tier) < tq:
            rng = random.Random(f"{split_seed}:r3_anchor_fill:t{tier}")
            rng.shuffle(leftover)
            picked_tier.extend(leftover[: tq - len(picked_tier)])
        anchor_rows.extend(picked_tier[:tq])
    anchor_buckets.clear()

    val_rows: list[dict[str, Any]] = []
    for tier in TIERS:
        vq = val_tier_quotas[tier]
        v_open = val_open_buckets.pop(tier, [])
        v_later = val_later_buckets.pop(tier, [])
        rng = random.Random(f"{split_seed}:r3_val:t{tier}")
        rng.shuffle(v_open)
        rng.shuffle(v_later)
        n_open = min(len(v_open), max(1, round(vq * 0.25)))
        val_rows.extend(v_open[:n_open])
        val_rows.extend(v_later[: vq - n_open])

    # 3. Pre-stage CPU Noise-Injected Settling Tails (emphasizing T4, T5, and 0-15 m terminal precision).
    noise_tier_weights = (0.05, 0.11, 0.18, 0.26, 0.23, 0.17)
    noise_tier_quotas = _distribute_int(cpu_noise_target, noise_tier_weights)
    train_flights_sorted = sorted(train_flights)
    n_workers = max(1, workers)
    flight_shards: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
    for i, fl in enumerate(train_flights_sorted):
        flight_shards[i % n_workers].append(fl)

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
            res = _cpu_noise_settling_worker_r3(noise_tasks[0])
            cpu_noise_rows.extend(res["rows"])
            cpu_noise_stats.update(res["stats"])
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                for res in pool.map(_cpu_noise_settling_worker_r3, noise_tasks):
                    cpu_noise_rows.extend(res["rows"])
                    cpu_noise_stats.update(res["stats"])

    # 4. Pre-stage retained R1 rows: strip mid-band chatter on T1/2/3/5/6 ONLY; EXEMPT Tier 4 counterburns!
    r1_by_tier_prio: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    r1_dropped_chatter_non_t4 = 0
    r1_preserved_t4_large_burns = 0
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
            tier = int(r["tier"])
            seed = int(r["seed"])
            require_non_eval_seeds([seed])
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

            if tier in T4_EXEMPT_TIERS:
                if in_midband and phys.impulse_ns >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                    r1_preserved_t4_large_burns += 1
            else:
                if in_midband and phys.impulse_ns >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                    r1_dropped_chatter_non_t4 += 1
                    continue
                if in_midband and phys.coast_ticks == 0 and phys.impulse_ns >= 900.0:
                    r1_dropped_chatter_non_t4 += 1
                    continue

            tag = str(r.get("priority_tag") or "")
            is_terminal = rng_m is not None and float(rng_m) < 15.0
            if is_terminal or tag.startswith(("p0_", "p1_", "p2_")):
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

    r1_tier_weights = (0.18, 0.16, 0.14, 0.22, 0.18, 0.12)
    r1_tier_quotas = _distribute_int(retained_r1_target, r1_tier_weights)
    retained_r1_rows: list[dict[str, Any]] = []
    for tier, tq in zip(TIERS, r1_tier_quotas, strict=True):
        p0 = r1_by_tier_prio[(tier, 0)]
        p1 = r1_by_tier_prio[(tier, 1)]
        rng0 = random.Random(f"{split_seed}:r3_r1_keep:t{tier}:p0")
        rng1 = random.Random(f"{split_seed}:r3_r1_keep:t{tier}:p1")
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
        items: list[dict[str, Any]], stats_tok: list[tuple[int, int, int, int]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        seq_lens, incls, excls = [], [], []
        for r, (sl, inc, exc, sp) in zip(items, stats_tok, strict=True):
            if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
                kept.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
                seq_lens.append(sl)
                incls.append(inc)
                excls.append(exc)
        n = max(1, len(kept))
        mid_non_t4 = [
            r
            for r in kept
            if r["tier"] not in T4_EXEMPT_TIERS
            and r["range_m"] is not None
            and DEFAULT_MIDBAND_RANGE_MIN_M <= r["range_m"] <= DEFAULT_MIDBAND_RANGE_MAX_M
        ]
        mid_non_t4_big = sum(
            1 for r in mid_non_t4 if (r["action_impulse_ns"] or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS
        )
        mid_t4 = [
            r
            for r in kept
            if r["tier"] in T4_EXEMPT_TIERS
            and r["range_m"] is not None
            and DEFAULT_MIDBAND_RANGE_MIN_M <= r["range_m"] <= DEFAULT_MIDBAND_RANGE_MAX_M
        ]
        mid_t4_big = sum(1 for r in mid_t4 if (r["action_impulse_ns"] or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS)
        lt15 = sum(1 for r in kept if r["range_m"] is not None and r["range_m"] < 15.0)
        lt10 = sum(1 for r in kept if r["range_m"] is not None and r["range_m"] < 10.0)
        return kept, {
            "rows": len(kept),
            "dropped_over_max_seq_or_span": len(items) - len(kept),
            "seq_len_mean": round(sum(seq_lens) / n, 2),
            "seq_len_max": max(seq_lens) if seq_lens else 0,
            "last_incl_mean": round(sum(incls) / n, 2),
            "last_incl_total": sum(incls),
            "last_excl_mean": round(sum(excls) / n, 2),
            "last_excl_total": sum(excls),
            "non_t4_midband_rows": len(mid_non_t4),
            "non_t4_midband_large_burn_rows": mid_non_t4_big,
            "non_t4_midband_large_burn_share": round(mid_non_t4_big / max(1, len(mid_non_t4)), 4),
            "t4_midband_rows": len(mid_t4),
            "t4_midband_large_burn_rows": mid_t4_big,
            "t4_midband_large_burn_share": round(mid_t4_big / max(1, len(mid_t4)), 4),
            "terminal_lt15m_rows": lt15,
            "terminal_lt15m_share": round(lt15 / n, 4),
            "terminal_lt10m_rows": lt10,
            "terminal_lt10m_share": round(lt10 / n, 4),
        }

    anchor_kept, anchor_summary = _filter_and_annotate(anchor_rows, anchor_tok)
    noise_kept, noise_summary = _filter_and_annotate(cpu_noise_rows, noise_tok)
    r1_kept, r1_summary = _filter_and_annotate(retained_r1_rows, r1_tok)
    val_kept, val_summary = _filter_and_annotate(val_rows, val_tok)

    _verify_spacebench_single_label(anchor_kept, label="static_r3_anchor")
    _verify_spacebench_single_label(noise_kept, label="static_r3_cpu_noise")
    _verify_spacebench_single_label(r1_kept, label="static_r3_r1_retained")
    _verify_spacebench_single_label(val_kept, label="static_r3_val_400")

    def _write_jsonl(path: Path, items: Sequence[dict[str, Any]]) -> int:
        with open(path, "w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=True) + "\n")
        return path.stat().st_size

    files_info = {
        "r3_anchors.jsonl": _write_jsonl(static_dir / "r3_anchors.jsonl", anchor_kept),
        "r3_cpu_noise_tails.jsonl": _write_jsonl(static_dir / "r3_cpu_noise_tails.jsonl", noise_kept),
        "r1_retained_t4exempt.jsonl": _write_jsonl(static_dir / "r1_retained_t4exempt.jsonl", r1_kept),
        "val_400.jsonl": _write_jsonl(static_dir / "val_400.jsonl", val_kept),
    }

    meta = {
        "dataset_stage": "dagger_r3_static_pools",
        "model_tokenizer": model_id,
        "ffi_library_sha256": ffi_sha256,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "t4_exempt_tiers": sorted(T4_EXEMPT_TIERS),
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "train_flights_count": len(train_flights),
        "val_flights_count": len(val_flights),
        "val_flights": sorted([list(fl) for fl in val_flights]),
        "r1_scanned_rows": r1_total_scanned,
        "r1_dropped_chatter_non_t4_rows": r1_dropped_chatter_non_t4,
        "r1_preserved_t4_large_burn_rows": r1_preserved_t4_large_burns,
        "cpu_noise_stats": dict(sorted(cpu_noise_stats.items())),
        "anchor_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in anchor_kept).items())),
        "anchor_tag_counts": dict(sorted(Counter(r["priority_tag"] for r in anchor_kept).items())),
        "cpu_noise_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in noise_kept).items())),
        "cpu_noise_tag_counts": dict(sorted(Counter(r["priority_tag"] for r in noise_kept).items())),
        "r1_retained_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in r1_kept).items())),
        "summaries": {
            "r3_anchors": anchor_summary,
            "r3_cpu_noise_tails": noise_summary,
            "r1_retained_t4exempt": r1_summary,
            "val_400": val_summary,
        },
        "files_bytes": files_info,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (static_dir / "static_pools_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _classify_r3_trigger(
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
    """Classify an on-policy state for R3: 0-10 m precision, T4 fault under-burn, and anti-chatter."""
    if status != "ok":
        return (0, "p0_invalid_recovery")
    # Priority 0: 0-10 m terminal soft-capture precision (targeting sim_contact_out_of_limits).
    if range_m is not None and range_m < 10.0:
        if closing_m_s is not None and closing_m_s > 0.075:
            return (0, "p0_terminal_lt10m_overspeed")
        if closing_m_s is not None and closing_m_s < 0.03:
            return (0, "p0_terminal_lt10m_slow")
        if corridor_m is not None and corridor_m < 1.5:
            return (0, "p0_terminal_lt10m_corridor")
        if abs(curr_stu.impulse_ns - tea.impulse_ns) >= 120.0:
            return (0, "p0_terminal_lt10m_precision")
    # Priority 0: 10-15 m terminal braking window.
    if range_m is not None and range_m < 15.0 and closing_m_s is not None and closing_m_s > 0.085:
        return (0, "p0_terminal_lt15m_overspeed")
    # Priority 0: Tier 4 thruster-fault counterburn under-burn (where R2's T4 cap starved counterburns).
    if tier in T4_EXEMPT_TIERS and tea.impulse_ns >= 800.0 and curr_stu.impulse_ns <= 0.5 * tea.impulse_ns:
        return (0, "p0_t4_fault_underburn")
    # Priority 0: Thrust/torque reversal chatter on non-T4 tiers (or severe reversal on T4).
    if is_thrust_reversal(prev_stu, curr_stu) and (
        curr_stu.coast_ticks == 0
        or (prev_stu is not None and prev_stu.coast_ticks == 0)
        or curr_stu.impulse_ns >= 400.0
    ):
        return (0, "p0_reversal_chatter")
    # Priority 1: Direct impulse waste vs teacher (skip false positives on T4 large counterburns).
    waste = curr_stu.impulse_ns - tea.impulse_ns
    if tier not in T4_EXEMPT_TIERS:
        if waste >= 400.0 or (curr_stu.impulse_ns >= 800.0 and tea.impulse_ns <= 200.0):
            return (1, "p1_fuel_waste")
        if curr_stu.coast_ticks == 0 and tea.coast_ticks >= 23 and curr_stu.impulse_ns >= 250.0:
            return (1, "p1_coast0_chatter")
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


def _replay_r3_takeovers_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Replay on-policy rollouts and emit verified strict-dockable R3 rule:4 takeover tails."""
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
                    trig = _classify_r3_trigger(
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
                        if prio_tag.startswith("p0_terminal_lt10m"):
                            gap_req = 3
                        elif prio_tag.startswith("p0_terminal") or prio_tag == "p0_t4_fault_underburn":
                            gap_req = 4
                        else:
                            gap_req = min_trigger_gap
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
                                            source="spacebench_dagger_r3_tail",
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
                f"[dagger-r3 w{worker_id}] episodes={ep_i + 1}/{len(episodes)} "
                f"checked={stats['triggers_checked']} strict_tails={stats['triggers_strict_dockable']} "
                f"unrec={stats['triggers_unrec_filtered']}",
                flush=True,
            )

    return {"tails": verified_tails, "stats": dict(stats)}


def select_antichatter_r3_tails(
    verified_tails: list[dict[str, Any]],
    *,
    target_rows: int,
    split_seed: int,
    tier_weights: Sequence[float] = (0.05, 0.10, 0.17, 0.28, 0.23, 0.17),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select verified R3 tails; exempt Tier 4 from large-burn sorting penalties."""
    rng = random.Random(f"{split_seed}:r3_tail_select")
    tier_quotas = dict(zip(TIERS, _distribute_int(target_rows, tier_weights), strict=True))

    by_tier: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for t in verified_tails:
        by_tier[int(t["tier"])].append(t)

    def _sort_key(x: dict[str, Any]) -> tuple[int, float]:
        # Tier 4 counterburns are essential; never penalize them by mid_big ratio.
        if int(x["tier"]) in T4_EXEMPT_TIERS:
            return (int(x["prio_rank"]), 0.0)
        return (int(x["prio_rank"]), x["mid_big"] / max(1, x["mid_n"]))

    for items in by_tier.values():
        rng.shuffle(items)
        items.sort(key=_sort_key)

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

    if len(selected_rows) < target_rows:
        leftovers = [t for t in verified_tails if id(t) not in used_tail_ids]
        rng.shuffle(leftovers)
        leftovers.sort(key=_sort_key)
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


def enforce_midband_chatter_cap_r3(
    dagger_rows: list[dict[str, Any]],
    static_sb_rows: Sequence[dict[str, Any]],
    *,
    max_share: float = 0.125,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[list[dict[str, Any]], int]:
    """Prune mid-band >=1,500 N*s DAgger rows ONLY across non-T4 tiers (Tier 4 is exempt)."""
    static_mid_tot = 0
    static_mid_big = 0
    for r in static_sb_rows:
        if r.get("tier") in T4_EXEMPT_TIERS:
            continue
        rng_m = r.get("range_m")
        if rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M:
            static_mid_tot += 1
            if (r.get("action_impulse_ns") or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                static_mid_big += 1

    dag_mid_big_idx: list[int] = []
    dag_mid_tot = 0
    for idx, r in enumerate(dagger_rows):
        if r.get("tier") in T4_EXEMPT_TIERS:
            continue
        rng_m = r.get("range_m")
        if rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M:
            dag_mid_tot += 1
            if (r.get("action_impulse_ns") or 0.0) >= DEFAULT_LARGE_BURN_THRESHOLD_NS:
                dag_mid_big_idx.append(idx)

    tot_mid = static_mid_tot + dag_mid_tot
    tot_big = static_mid_big + len(dag_mid_big_idx)
    if tot_mid == 0 or (tot_big / tot_mid) <= max_share:
        return dagger_rows, 0

    drop_n = int(math.ceil((tot_big - max_share * tot_mid) / max(1e-6, 1.0 - max_share)))
    drop_n = min(drop_n, len(dag_mid_big_idx))
    rng = random.Random(f"{split_seed}:r3_prune_chatter")
    rng.shuffle(dag_mid_big_idx)
    drop_set = set(dag_mid_big_idx[:drop_n])
    kept = [r for i, r in enumerate(dagger_rows) if i not in drop_set]
    return kept, drop_n


def audit_antichatter_distribution_r3(
    sb_rows: Sequence[dict[str, Any]],
    *,
    max_large_burn_share: float = DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE,
    large_burn_threshold_ns: float = DEFAULT_LARGE_BURN_THRESHOLD_NS,
) -> dict[str, Any]:
    """Audit anti-chatter <=15% on non-T4 tiers while tracking T4 counterburn preservation and <15 m coverage."""
    non_t4_mid_tot = 0
    non_t4_mid_big = 0
    non_t4_mid_c0 = 0
    t4_mid_tot = 0
    t4_mid_big = 0
    t4_mid_c0 = 0
    by_src_non_t4_tot: Counter[str] = Counter()
    by_src_non_t4_big: Counter[str] = Counter()
    by_tier_imp: dict[int, list[float]] = defaultdict(list)
    term_lt15_tot = 0
    term_lt10_tot = 0
    term_lt15_overspeed = 0
    term_lt15_brake = 0

    for r in sb_rows:
        src = str(r["source"])
        act = str(r["messages"][-1]["content"])
        phys = parse_ladder16_physics(act)
        rng_m = r.get("range_m")
        cls_v = r.get("closing_m_s")
        tier = r.get("tier")
        is_t4 = tier in T4_EXEMPT_TIERS
        if tier is not None:
            by_tier_imp[int(tier)].append(phys.impulse_ns)
        if rng_m is not None and DEFAULT_MIDBAND_RANGE_MIN_M <= float(rng_m) <= DEFAULT_MIDBAND_RANGE_MAX_M:
            is_big = phys.impulse_ns >= large_burn_threshold_ns
            is_c0 = phys.coast_ticks == 0 and not phys.is_coast_only
            if is_t4:
                t4_mid_tot += 1
                if is_big:
                    t4_mid_big += 1
                if is_c0:
                    t4_mid_c0 += 1
            else:
                non_t4_mid_tot += 1
                by_src_non_t4_tot[src] += 1
                if is_big:
                    non_t4_mid_big += 1
                    by_src_non_t4_big[src] += 1
                if is_c0:
                    non_t4_mid_c0 += 1
        if rng_m is not None and float(rng_m) < 15.0:
            term_lt15_tot += 1
            if float(rng_m) < 10.0:
                term_lt10_tot += 1
            if cls_v is not None and float(cls_v) > 0.08:
                term_lt15_overspeed += 1
            if phys.fx_ns < 0.0:
                term_lt15_brake += 1

    non_t4_share = non_t4_mid_big / max(1, non_t4_mid_tot)
    t4_share = t4_mid_big / max(1, t4_mid_tot)
    n_rows = max(1, len(sb_rows))

    report = {
        "midband_range_m": [DEFAULT_MIDBAND_RANGE_MIN_M, DEFAULT_MIDBAND_RANGE_MAX_M],
        "large_burn_threshold_ns": large_burn_threshold_ns,
        "t4_exempt_tiers": sorted(T4_EXEMPT_TIERS),
        "max_allowed_non_t4_large_burn_share": max_large_burn_share,
        "non_t4_midband_total_rows": non_t4_mid_tot,
        "non_t4_midband_large_burn_rows": non_t4_mid_big,
        "non_t4_midband_large_burn_share": round(non_t4_share, 5),
        "non_t4_midband_coast0_burn_share": round(non_t4_mid_c0 / max(1, non_t4_mid_tot), 5),
        "t4_midband_total_rows": t4_mid_tot,
        "t4_midband_large_burn_rows": t4_mid_big,
        "t4_midband_large_burn_share": round(t4_share, 5),
        "t4_midband_coast0_burn_share": round(t4_mid_c0 / max(1, t4_mid_tot), 5),
        "t4_counterburns_preserved": t4_mid_big > 0,
        "non_t4_by_source": {
            src: {
                "midband_rows": by_src_non_t4_tot[src],
                "large_burn_rows": by_src_non_t4_big[src],
                "large_burn_share": round(by_src_non_t4_big[src] / max(1, by_src_non_t4_tot[src]), 4),
            }
            for src in sorted(by_src_non_t4_tot)
        },
        "mean_impulse_ns_by_tier": {
            f"tier{t}": round(sum(v) / max(1, len(v)), 1) for t, v in sorted(by_tier_imp.items())
        },
        "terminal_lt15m_rows": term_lt15_tot,
        "terminal_lt15m_share": round(term_lt15_tot / n_rows, 5),
        "terminal_lt10m_rows": term_lt10_tot,
        "terminal_lt10m_share": round(term_lt10_tot / n_rows, 5),
        "terminal_lt15m_overspeed_rows": term_lt15_overspeed,
        "terminal_lt15m_retro_brake_rows": term_lt15_brake,
        "passed": non_t4_share <= max_large_burn_share,
    }
    if non_t4_share > max_large_burn_share:
        raise AssertionError(
            f"ANTI-CHATTER GATE FAILED (non-T4): 35-245m >=1500 N*s share {non_t4_share:.4f} > {max_large_burn_share:.4f}"
        )
    return report


def _load_eval_holdout_texts_r3() -> dict[str, set[str]]:
    """Load all 5 eval holdouts: GSM8K test, MMLU test, UltraChat test_sft, google/IFEval, and BFCL."""
    holdouts = _load_eval_holdout_texts()

    # 4. google/IFEval (541 prompts).
    ifeval_norm: set[str] = set()
    p_if = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    with open(p_if, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            prompt = str(item.get("prompt") or "").strip()
            if prompt:
                ifeval_norm.add(_normalize_text(prompt))
    holdouts["ifeval_test"] = ifeval_norm

    # 5. BFCL v3 user prompts across all non-answer benchmark JSON files.
    bfcl_norm: set[str] = set()
    api = HfApi()
    bfcl_repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    bfcl_files = [
        f
        for f in api.list_repo_files(bfcl_repo, repo_type="dataset")
        if f.startswith("BFCL_v3_") and f.endswith(".json") and "possible_answer" not in f
    ]
    for bf in sorted(bfcl_files):
        p_bf = hf_hub_download(bfcl_repo, bf, repo_type="dataset")
        with open(p_bf, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                q = item.get("question")
                if isinstance(q, list):
                    for turn_group in q:
                        if isinstance(turn_group, list):
                            for msg in turn_group:
                                if isinstance(msg, dict) and msg.get("role") == "user":
                                    txt = str(msg.get("content") or "").strip()
                                    if txt:
                                        bfcl_norm.add(_normalize_text(txt))
                        elif isinstance(turn_group, dict) and turn_group.get("role") == "user":
                            txt = str(turn_group.get("content") or "").strip()
                            if txt:
                                bfcl_norm.add(_normalize_text(txt))
    holdouts["bfcl_test"] = bfcl_norm
    return holdouts


def _check_all_holdouts(u_norm: str, q_norm: str, holdouts: dict[str, set[str]]) -> str | None:
    """Return the first matching holdout name if u_norm or q_norm overlaps any eval holdout, else None."""
    for hname, hset in holdouts.items():
        if u_norm in hset or (q_norm and q_norm in hset):
            return hname
    return None


def load_and_audit_self_distilled_replay_r3(
    *,
    self_distill_dir: Path,
    gsm8k_files: Sequence[Path] | None = None,
    chat_files: Sequence[Path] | None = None,
    mmlu_files: Sequence[Path] | None = None,
    ifeval_files: Sequence[Path] | None = None,
    tooluse_files: Sequence[Path] | None = None,
    holdouts: dict[str, set[str]],
    gsm_train_gold: dict[str, str],
    tok_path: str,
    cfg_path: str,
    max_seq_len: int,
    workers: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load, verify correctness & 0 overlap across all 5 holdouts, and tokenize 5 replay pools."""
    file_map: dict[str, list[Path]] = {
        "gsm8k": list(gsm8k_files or []),
        "chat": list(chat_files or []),
        "mmlu": list(mmlu_files or []),
        "ifeval": list(ifeval_files or []),
        "tooluse": list(tooluse_files or []),
    }
    ambiguous_paths: list[Path] = []
    if not any(file_map.values()):
        if not self_distill_dir.exists():
            raise FileNotFoundError(f"self_distill_dir not found: {self_distill_dir}")
        for fp in sorted(self_distill_dir.rglob("*.jsonl")):
            name = fp.name.lower()
            if "gsm" in name or "math" in name:
                file_map["gsm8k"].append(fp)
            elif "mmlu" in name:
                file_map["mmlu"].append(fp)
            elif "ifeval" in name or "instr" in name or "format" in name:
                file_map["ifeval"].append(fp)
            elif "tool" in name or "func" in name or "bfcl" in name:
                file_map["tooluse"].append(fp)
            elif "chat" in name or "ultra" in name or "general" in name:
                file_map["chat"].append(fp)
            else:
                ambiguous_paths.append(fp)

    def _read_jsonl(fp: Path) -> list[dict[str, Any]]:
        out = []
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    raw: dict[str, list[dict[str, Any]]] = {k: [] for k in file_map}
    for k, fps in file_map.items():
        for fp in fps:
            raw[k].extend(_read_jsonl(fp))
    for fp in ambiguous_paths:
        for r in _read_jsonl(fp):
            tag = str(r.get("source") or r.get("task") or r.get("benchmark") or "").lower()
            if "gsm" in tag or "math" in tag:
                raw["gsm8k"].append(r)
            elif "mmlu" in tag:
                raw["mmlu"].append(r)
            elif "ifeval" in tag or "instr" in tag or "format" in tag:
                raw["ifeval"].append(r)
            elif "tool" in tag or "func" in tag or "bfcl" in tag:
                raw["tooluse"].append(r)
            elif "chat" in tag or "ultra" in tag or "general" in tag:
                raw["chat"].append(r)

    if not raw["gsm8k"]:
        raise RuntimeError(f"No Base self-distilled GSM8K rows found under {self_distill_dir}")
    if not raw["chat"]:
        raise RuntimeError(f"No Base self-distilled Chat rows found under {self_distill_dir}")

    audit_counts: Counter[str] = Counter()
    cleaned: dict[str, list[dict[str, Any]]] = {k: [] for k in file_map}
    seen_per_domain: dict[str, set[str]] = {k: set() for k in file_map}

    # 1. GSM8K self-distilled CoT.
    for idx, r in enumerate(raw["gsm8k"]):
        audit_counts["gsm8k_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["gsm8k_drop_truncated"] += 1
            continue
        if r.get("correct") is False:
            audit_counts["gsm8k_drop_marked_incorrect"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["gsm8k_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if any(tok in u_txt or tok in a_txt for tok in ("<|im_start|>", "<|im_end|>")):
            audit_counts["gsm8k_drop_special_tok"] += 1
            continue
        if len(a_txt) < 40 or has_dock_leak(a_txt):
            audit_counts["gsm8k_drop_short_or_leak"] += 1
            continue
        q_raw = str(r.get("question") or "").strip() or _extract_bare_question(u_txt)
        q_norm = _normalize_text(q_raw)
        u_norm = _normalize_text(u_txt)
        hit = _check_all_holdouts(u_norm, q_norm, holdouts)
        if hit is not None:
            audit_counts[f"gsm8k_contam_{hit}"] += 1
            continue
        if q_norm in seen_per_domain["gsm8k"]:
            audit_counts["gsm8k_drop_dup"] += 1
            continue
        gold = r.get("gold")
        if gold is not None:
            gold_norm = parse_gsm8k_answer(str(gold)) or str(gold).strip().replace(",", "")
        else:
            gold_norm = gsm_train_gold.get(q_norm)
        pred_norm = parse_gsm8k_answer(a_txt)
        if gold_norm is None or pred_norm is None or pred_norm != gold_norm:
            audit_counts["gsm8k_drop_wrong_answer"] += 1
            continue
        seen_per_domain["gsm8k"].add(q_norm)
        is_exact_eval_p = _is_exact_eval_gsm8k_prompt(u_txt)
        cleaned["gsm8k"].append(
            {
                **_uniform_r2_row(
                    messages=[{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                    source="replay_gsm8k_self_distill",
                    priority_tag=f"gsm_sd_{'exact_eval' if is_exact_eval_p else 'varied'}_{idx}",
                ),
                "_exact_eval_prompt": is_exact_eval_p,
            }
        )

    # 2. General Chat self-distilled.
    for idx, r in enumerate(raw["chat"]):
        audit_counts["chat_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["chat_drop_truncated"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["chat_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if any(tok in u_txt or tok in a_txt for tok in ("<|im_start|>", "<|im_end|>")):
            audit_counts["chat_drop_special_tok"] += 1
            continue
        if len(u_txt) < 10 or len(a_txt) < 40 or has_dock_leak(a_txt):
            audit_counts["chat_drop_short_or_leak"] += 1
            continue
        u_norm = _normalize_text(u_txt)
        hit = _check_all_holdouts(u_norm, "", holdouts)
        if hit is not None:
            audit_counts[f"chat_contam_{hit}"] += 1
            continue
        if u_norm in seen_per_domain["chat"]:
            audit_counts["chat_drop_dup"] += 1
            continue
        seen_per_domain["chat"].add(u_norm)
        cleaned["chat"].append(
            _uniform_r2_row(
                messages=[{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                source="replay_chat_self_distill",
                priority_tag=f"chat_sd_{idx}",
            )
        )

    # 3. MMLU-aux self-distilled (optional).
    for idx, r in enumerate(raw["mmlu"]):
        audit_counts["mmlu_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["mmlu_drop_truncated"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["mmlu_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if any(tok in u_txt or tok in a_txt for tok in ("<|im_start|>", "<|im_end|>")):
            audit_counts["mmlu_drop_special_tok"] += 1
            continue
        if len(u_txt) < 10 or len(a_txt) < 1 or has_dock_leak(a_txt):
            audit_counts["mmlu_drop_short_or_leak"] += 1
            continue
        q_raw = str(r.get("question") or "").strip() or _extract_bare_question(u_txt, strip_choices=True)
        q_norm = _normalize_text(q_raw)
        u_norm = _normalize_text(u_txt)
        hit = _check_all_holdouts(u_norm, q_norm, holdouts)
        if hit is not None:
            audit_counts[f"mmlu_contam_{hit}"] += 1
            continue
        if q_norm in seen_per_domain["mmlu"]:
            audit_counts["mmlu_drop_dup"] += 1
            continue
        gold = r.get("gold")
        if gold is not None and parse_mmlu_answer(a_txt) != str(gold).strip().upper():
            audit_counts["mmlu_drop_wrong_answer"] += 1
            continue
        seen_per_domain["mmlu"].add(q_norm)
        cleaned["mmlu"].append(
            _uniform_r2_row(
                messages=[{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                source="replay_mmlu_self_distill",
                priority_tag=f"mmlu_sd_{idx}",
            )
        )

    # 4. Disjoint Instruction-Following (short-format / single-letter / constraint compliance).
    for idx, r in enumerate(raw["ifeval"]):
        audit_counts["ifeval_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["ifeval_drop_truncated"] += 1
            continue
        if r.get("correct") is False:
            audit_counts["ifeval_drop_marked_incorrect"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["ifeval_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if any(tok in u_txt or tok in a_txt for tok in ("<|im_start|>", "<|im_end|>")):
            audit_counts["ifeval_drop_special_tok"] += 1
            continue
        if len(u_txt) < 10 or len(a_txt) < 1 or has_dock_leak(a_txt):
            audit_counts["ifeval_drop_short_or_leak"] += 1
            continue
        u_norm = _normalize_text(u_txt)
        q_norm = _normalize_text(_extract_bare_question(u_txt))
        hit = _check_all_holdouts(u_norm, q_norm, holdouts)
        if hit is not None:
            audit_counts[f"ifeval_contam_{hit}"] += 1
            continue
        if u_norm in seen_per_domain["ifeval"]:
            audit_counts["ifeval_drop_dup"] += 1
            continue
        seen_per_domain["ifeval"].add(u_norm)
        cleaned["ifeval"].append(
            _uniform_r2_row(
                messages=[{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
                source="replay_ifeval_disjoint",
                priority_tag=f"ifeval_disjoint_{idx}",
            )
        )

    # 5. Disjoint Structured Tool-Use (JSON function calling).
    for idx, r in enumerate(raw["tooluse"]):
        audit_counts["tooluse_raw"] += 1
        if r.get("truncated") is True or str(r.get("finish_reason") or "").lower() == "length":
            audit_counts["tooluse_drop_truncated"] += 1
            continue
        if r.get("correct") is False:
            audit_counts["tooluse_drop_marked_incorrect"] += 1
            continue
        pair = _extract_user_assistant(r)
        if pair is None:
            audit_counts["tooluse_drop_schema"] += 1
            continue
        u_txt, a_txt = pair
        if any(tok in u_txt or tok in a_txt for tok in ("<|im_start|>", "<|im_end|>")):
            audit_counts["tooluse_drop_special_tok"] += 1
            continue
        if len(u_txt) < 10 or len(a_txt) < 5 or has_dock_leak(a_txt):
            audit_counts["tooluse_drop_short_or_leak"] += 1
            continue
        u_norm = _normalize_text(u_txt)
        q_norm = _normalize_text(_extract_bare_question(u_txt))
        hit = _check_all_holdouts(u_norm, q_norm, holdouts)
        if hit is not None:
            audit_counts[f"tooluse_contam_{hit}"] += 1
            continue
        if u_norm in seen_per_domain["tooluse"]:
            audit_counts["tooluse_drop_dup"] += 1
            continue
        seen_per_domain["tooluse"].add(u_norm)
        msgs = r.get("messages")
        if (
            isinstance(msgs, list)
            and len(msgs) >= 2
            and all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") for m in msgs)
            and msgs[-1].get("role") == "assistant"
            and not any(has_dock_leak(str(m.get("content") or "")) for m in msgs if m.get("role") == "assistant")
        ):
            clean_msgs = [{"role": str(m["role"]), "content": str(m["content"]).strip()} for m in msgs]
        else:
            clean_msgs = [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]
        cleaned["tooluse"].append(
            _uniform_r2_row(
                messages=clean_msgs,
                source="replay_tooluse_disjoint",
                priority_tag=f"tooluse_disjoint_{idx}",
            )
        )

    kept_pools: dict[str, list[dict[str, Any]]] = {}
    for domain, items in cleaned.items():
        if not items:
            kept_pools[domain] = []
            continue
        toks = tokenize_last_assistant_parallel(items, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
        kept_list: list[dict[str, Any]] = []
        for r, (sl, inc, exc, sp) in zip(items, toks, strict=True):
            if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
                kept_list.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
            else:
                audit_counts[f"{domain}_drop_max_seq"] += 1
        kept_pools[domain] = kept_list

    return kept_pools, {
        "files": {k: [str(p) for p in v] for k, v in file_map.items()},
        "counts": dict(sorted(audit_counts.items())),
        "kept_by_domain": {k: len(v) for k, v in kept_pools.items()},
        "gsm_exact_eval_prompt_raw_count": sum(1 for r in kept_pools["gsm8k"] if r.get("_exact_eval_prompt")),
    }


def calibrate_self_distilled_replay_r3(
    *,
    pools: dict[str, list[dict[str, Any]]],
    spacebench_incl_total: int,
    spacebench_excl_total: int,
    target_replay_share: float,
    min_replay_share: float,
    max_replay_share: float,
    domain_token_fractions: dict[str, float],
    max_exact_eval_prompt_frac: float,
    min_gsm_median_tokens: float,
    min_gsm_mean_tokens: float,
    require_4domain_replay: bool,
    split_seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]], dict[str, Any]]:
    """Calibrate 4-domain replay (GSM8K, Chat, MMLU-aux, disjoint IFEval, disjoint Tool-Use) to 30-40% tokens."""
    if require_4domain_replay:
        for req_dom in ("gsm8k", "chat", "ifeval", "tooluse"):
            if not pools.get(req_dom):
                raise RuntimeError(f"4-domain replay required, but domain '{req_dom}' pool is empty!")

    active_fracs = {k: max(0.0, float(v)) for k, v in domain_token_fractions.items() if pools.get(k)}
    frac_sum = sum(active_fracs.values())
    if frac_sum <= 0.0:
        raise RuntimeError("No active replay domains with positive token fractions!")
    norm_fracs = {k: v / frac_sum for k, v in active_fracs.items()}

    target_replay_incl = int(round(spacebench_incl_total * target_replay_share / (1.0 - target_replay_share)))
    selected_by_dom: dict[str, list[dict[str, Any]]] = {k: [] for k in pools}
    incl_by_dom: dict[str, int] = {k: 0 for k in pools}
    excl_by_dom: dict[str, int] = {k: 0 for k in pools}

    # 1. Select optional non-GSM8K/non-Chat domains first (MMLU, disjoint IFEval, disjoint Tool-Use).
    for dom in ("mmlu", "ifeval", "tooluse"):
        pool = pools.get(dom) or []
        goal = int(round(target_replay_incl * norm_fracs.get(dom, 0.0)))
        if not pool or goal <= 0:
            continue
        order = list(pool)
        random.Random(f"{split_seed}:r3_cal_{dom}").shuffle(order)
        for r in order:
            if incl_by_dom[dom] >= goal:
                break
            selected_by_dom[dom].append(r)
            incl_by_dom[dom] += int(r["_tok_incl"])
            excl_by_dom[dom] += int(r["_tok_excl"])

    # 2. Select GSM8K CoT with <= max_exact_eval_prompt_frac exact eval prompt wording.
    gsm_pool = pools["gsm8k"]
    target_gsm_incl = int(round(target_replay_incl * norm_fracs.get("gsm8k", 0.58)))
    varied_gsm = [r for r in gsm_pool if not r.get("_exact_eval_prompt")]
    exact_gsm = [r for r in gsm_pool if r.get("_exact_eval_prompt")]
    rng_g = random.Random(f"{split_seed}:r3_cal_gsm")
    rng_g.shuffle(varied_gsm)
    rng_g.shuffle(exact_gsm)

    varied_goal = (
        int(round(target_gsm_incl * (1.0 - min(0.12, max_exact_eval_prompt_frac)))) if exact_gsm else target_gsm_incl
    )
    for r in varied_gsm:
        if incl_by_dom["gsm8k"] >= varied_goal:
            break
        selected_by_dom["gsm8k"].append(r)
        incl_by_dom["gsm8k"] += int(r["_tok_incl"])
        excl_by_dom["gsm8k"] += int(r["_tok_excl"])

    n_varied = len(selected_by_dom["gsm8k"])
    max_exact_allowed = (
        len(exact_gsm)
        if max_exact_eval_prompt_frac >= 1.0
        else int(math.floor((max_exact_eval_prompt_frac * n_varied) / max(1e-9, 1.0 - max_exact_eval_prompt_frac)))
    )
    exact_added = 0
    for r in exact_gsm:
        if incl_by_dom["gsm8k"] >= target_gsm_incl or exact_added >= max_exact_allowed:
            break
        selected_by_dom["gsm8k"].append(r)
        incl_by_dom["gsm8k"] += int(r["_tok_incl"])
        excl_by_dom["gsm8k"] += int(r["_tok_excl"])
        exact_added += 1

    if incl_by_dom["gsm8k"] < target_gsm_incl:
        for r in varied_gsm[n_varied:]:
            if incl_by_dom["gsm8k"] >= target_gsm_incl:
                break
            selected_by_dom["gsm8k"].append(r)
            incl_by_dom["gsm8k"] += int(r["_tok_incl"])
            excl_by_dom["gsm8k"] += int(r["_tok_excl"])

    # 3. Fill remaining replay token target with Base self-distilled Chat.
    chat_order = list(pools["chat"])
    random.Random(f"{split_seed}:r3_cal_chat").shuffle(chat_order)
    used_other = sum(incl_by_dom[d] for d in ("gsm8k", "mmlu", "ifeval", "tooluse"))
    chat_goal = max(int(round(target_replay_incl * norm_fracs.get("chat", 0.18))), target_replay_incl - used_other)
    for r in chat_order:
        if incl_by_dom["chat"] >= chat_goal:
            break
        selected_by_dom["chat"].append(r)
        incl_by_dom["chat"] += int(r["_tok_incl"])
        excl_by_dom["chat"] += int(r["_tok_excl"])

    sel_gsm = selected_by_dom["gsm8k"]
    sel_chat = selected_by_dom["chat"]
    if not sel_gsm:
        raise RuntimeError("Zero Base self-distilled GSM8K rows selected!")
    if not sel_chat:
        raise RuntimeError("Zero Base self-distilled Chat rows selected!")

    # Hard Gate: GSM8K CoT native length & <=15% exact eval-prompt wording.
    gsm_lens = [int(r["_tok_incl"]) for r in sel_gsm]
    gsm_med = float(statistics.median(gsm_lens))
    gsm_mean = float(sum(gsm_lens) / len(gsm_lens))
    exact_frac = exact_added / len(sel_gsm)
    if exact_frac > max_exact_eval_prompt_frac + 1e-9:
        raise AssertionError(
            f"GSM8K exact eval-prompt fraction {exact_frac:.4f} > {max_exact_eval_prompt_frac:.4f}"
        )
    if gsm_med < min_gsm_median_tokens or gsm_mean < min_gsm_mean_tokens:
        raise AssertionError(
            f"GSM8K replay CoT too short: median={gsm_med:.1f} (min {min_gsm_median_tokens}), "
            f"mean={gsm_mean:.1f} (min {min_gsm_mean_tokens})"
        )

    # Hard Gate: 60-70% SpaceBench / 30-40% Replay on BOTH include_marker=True and content+eos.
    total_rp_incl = sum(incl_by_dom.values())
    total_rp_excl = sum(excl_by_dom.values())
    share_incl = total_rp_incl / max(1, spacebench_incl_total + total_rp_incl)
    share_excl = total_rp_excl / max(1, spacebench_excl_total + total_rp_excl)
    if not (min_replay_share <= share_incl <= max_replay_share):
        raise AssertionError(
            f"calibrated replay share (include_marker=True) {share_incl:.4f} outside [{min_replay_share}, {max_replay_share}]"
        )
    if not (min_replay_share <= share_excl <= max_replay_share):
        raise AssertionError(
            f"calibrated replay share (content+eos) {share_excl:.4f} outside [{min_replay_share}, {max_replay_share}]"
        )

    out_rows: list[dict[str, Any]] = []
    out_stats: list[tuple[int, int, int, int]] = []
    for dom in ("gsm8k", "chat", "mmlu", "ifeval", "tooluse"):
        for r in selected_by_dom[dom]:
            out_stats.append((int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1))
            out_rows.append({k: v for k, v in r.items() if not k.startswith("_")})

    denom = max(1, spacebench_incl_total + total_rp_incl)
    return out_rows, out_stats, {
        "target_replay_share": target_replay_share,
        "target_replay_incl_tokens": target_replay_incl,
        "rows_by_domain": {d: len(selected_by_dom[d]) for d in ("gsm8k", "chat", "mmlu", "ifeval", "tooluse")},
        "incl_tokens_by_domain": {d: incl_by_dom[d] for d in ("gsm8k", "chat", "mmlu", "ifeval", "tooluse")},
        "share_of_total_incl_by_domain": {
            d: round(incl_by_dom[d] / denom, 5) for d in ("gsm8k", "chat", "mmlu", "ifeval", "tooluse")
        },
        "gsm8k_exact_eval_prompt_rows": exact_added,
        "gsm8k_exact_eval_prompt_fraction": round(exact_frac, 4),
        "gsm8k_tok_incl_median": round(gsm_med, 1),
        "gsm8k_tok_incl_mean": round(gsm_mean, 2),
        "total_replay_rows": len(out_rows),
        "replay_share_incl_marker": round(share_incl, 5),
        "replay_share_content_eos": round(share_excl, 5),
        "spacebench_share_incl_marker": round(1.0 - share_incl, 5),
        "spacebench_share_content_eos": round(1.0 - share_excl, 5),
    }


def upload_private_r3_dataset(local_dir: Path, *, repo_id: str, path_in_repo: str) -> dict[str, Any]:
    """Upload train.jsonl, test.jsonl, dataset_meta.json to a verified PRIVATE HF dataset repo and byte-check."""
    api = HfApi()
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not info.private:
        raise RuntimeError(f"REFUSING upload: {repo_id} is not private!")
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=f"Upload {path_in_repo} (DAgger R3: T4 Exempt + 0-15m Precision + 4-Domain GenCap)",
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


def build_dagger_r3_dataset(
    *,
    rollout_paths: Sequence[str | Path],
    static_dir: Path,
    self_distill_dir: Path,
    output_dir: Path,
    gsm8k_self_distill: Sequence[Path] | None = None,
    chat_self_distill: Sequence[Path] | None = None,
    mmlu_self_distill: Sequence[Path] | None = None,
    ifeval_disjoint: Sequence[Path] | None = None,
    tooluse_disjoint: Sequence[Path] | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    dagger_target: int = DEFAULT_R3_DAGGER_TARGET,
    tail_len: int = DEFAULT_TAIL_LEN,
    min_trigger_gap: int = 8,
    max_takeovers_per_episode: int = 16,
    dead_tail_streak: int = 8,
    target_replay_share: float = DEFAULT_R3_TARGET_REPLAY_SHARE,
    min_replay_share: float = DEFAULT_MIN_REPLAY_SHARE,
    max_replay_share: float = DEFAULT_MAX_REPLAY_SHARE,
    gsm_token_fraction: float = DEFAULT_R3_GSM8K_TOKEN_FRACTION,
    chat_token_fraction: float = DEFAULT_R3_CHAT_TOKEN_FRACTION,
    mmlu_token_fraction: float = DEFAULT_R3_MMLU_TOKEN_FRACTION,
    ifeval_token_fraction: float = DEFAULT_R3_IFEVAL_TOKEN_FRACTION,
    tooluse_token_fraction: float = DEFAULT_R3_TOOLUSE_TOKEN_FRACTION,
    require_4domain_replay: bool = False,
    max_large_burn_share: float = DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE,
    max_exact_eval_prompt_frac: float = DEFAULT_MAX_EXACT_EVAL_PROMPT_FRAC,
    min_gsm_median_tokens: float = DEFAULT_MIN_GSM_COT_MEDIAN_TOKENS,
    min_gsm_mean_tokens: float = DEFAULT_MIN_GSM_COT_MEAN_TOKENS,
    max_total_train_rows: int = DEFAULT_R3_MAX_TOTAL_TRAIN_ROWS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 4,
    upload_repo: str | None = None,
    upload_subdir: str = "dagger_r3_v1",
) -> dict[str, Any]:
    """Assemble, hard-gate audit, write, and optionally upload the complete ``dagger_r3_v1`` dataset."""
    t0 = time.monotonic()
    lib_path = resolve_library_path()
    ffi_sha256 = verify_library_sha256(lib_path)
    tok_path, cfg_path = resolve_qwen3_tokenizer_files(model_id)

    # 1. Load pre-staged R3 CPU static pools.
    static_meta = json.loads((static_dir / "static_pools_meta.json").read_text(encoding="utf-8"))
    anchor_pool = _load_static_jsonl(static_dir / "r3_anchors.jsonl")
    cpu_noise_pool = _load_static_jsonl(static_dir / "r3_cpu_noise_tails.jsonl")
    r1_retained_pool = _load_static_jsonl(static_dir / "r1_retained_t4exempt.jsonl")
    val_pool = _load_static_jsonl(static_dir / "val_400.jsonl")

    # 2. Load & strictly validate on-policy rollouts (0 eval seeds!).
    episodes = load_rollout_episodes(rollout_paths)
    ep_flights = [_extract_tier_seed(ep) for ep in episodes]
    require_non_eval_seeds([s for _, s in ep_flights])
    print(
        f"[dagger-r3] FFI sha256={ffi_sha256[:16]}... | loaded {len(episodes)} rollouts "
        f"({len(set(ep_flights))} unique flights, 0 eval seeds)",
        flush=True,
    )

    # 3. Replay on-policy rollouts & extract verified strict-dockable R3 rule:4 takeover tails.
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
        res = _replay_r3_takeovers_worker(tasks[0])
        verified_tails.extend(res["tails"])
        replay_stats.update(res["stats"])
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for res in pool.map(_replay_r3_takeovers_worker, tasks):
                verified_tails.extend(res["tails"])
                replay_stats.update(res["stats"])

    dagger_rows, dagger_select_stats = select_antichatter_r3_tails(
        verified_tails, target_rows=dagger_target, split_seed=split_seed
    )
    print(
        f"[dagger-r3] replayed {replay_stats['episodes_replayed']} episodes in {time.monotonic() - t_rep:.1f}s: "
        f"visited={replay_stats['states_visited']} triggers_checked={replay_stats['triggers_checked']} "
        f"strict_tails={replay_stats['triggers_strict_dockable']} unrec={replay_stats['triggers_unrec_filtered']} "
        f"-> selected={len(dagger_rows)} rows",
        flush=True,
    )

    # 4. Enforce mid-band anti-chatter cap ONLY across non-T4 tiers (Tier 4 is exempt).
    static_sb_raw = anchor_pool + cpu_noise_pool + r1_retained_pool
    dagger_rows, pruned_chatter_non_t4_n = enforce_midband_chatter_cap_r3(
        dagger_rows, static_sb_raw, max_share=min(0.125, max_large_burn_share - 0.01), split_seed=split_seed
    )

    # 5. Tokenize DAgger R3 rows and drop any exceeding max_seq_len.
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

    # 6. Hard Gate 1: Non-T4 Anti-Chatter <= 15.0% + T4 counterburn preservation report.
    antichatter_audit = audit_antichatter_distribution_r3(sb_train_rows, max_large_burn_share=max_large_burn_share)
    print(
        f"[dagger-r3] anti-chatter audit PASSED: non-T4 35-245m >=1500 N*s = "
        f"{antichatter_audit['non_t4_midband_large_burn_rows']}/{antichatter_audit['non_t4_midband_total_rows']} "
        f"({antichatter_audit['non_t4_midband_large_burn_share'] * 100:.2f}% <= {max_large_burn_share * 100:.1f}%) | "
        f"T4 preserved={antichatter_audit['t4_midband_large_burn_rows']}/{antichatter_audit['t4_midband_total_rows']} "
        f"({antichatter_audit['t4_midband_large_burn_share'] * 100:.2f}%) | "
        f"<15m={antichatter_audit['terminal_lt15m_rows']} ({antichatter_audit['terminal_lt15m_share'] * 100:.1f}%)",
        flush=True,
    )

    # 7. Hard Gates 2, 3, 4: Load, 5-holdout audit, and calibrate 4-domain replay.
    holdouts = _load_eval_holdout_texts_r3()
    gsm_train_gold = _load_gsm8k_train_gold_map()
    replay_pools, sd_load_audit = load_and_audit_self_distilled_replay_r3(
        self_distill_dir=self_distill_dir,
        gsm8k_files=gsm8k_self_distill,
        chat_files=chat_self_distill,
        mmlu_files=mmlu_self_distill,
        ifeval_files=ifeval_disjoint,
        tooluse_files=tooluse_disjoint,
        holdouts=holdouts,
        gsm_train_gold=gsm_train_gold,
        tok_path=tok_path,
        cfg_path=cfg_path,
        max_seq_len=max_seq_len,
        workers=workers,
    )

    replay_rows, replay_stats_tok, replay_cal = calibrate_self_distilled_replay_r3(
        pools=replay_pools,
        spacebench_incl_total=sb_incl_total,
        spacebench_excl_total=sb_excl_total,
        target_replay_share=target_replay_share,
        min_replay_share=min_replay_share,
        max_replay_share=max_replay_share,
        domain_token_fractions={
            "gsm8k": gsm_token_fraction,
            "chat": chat_token_fraction,
            "mmlu": mmlu_token_fraction,
            "ifeval": ifeval_token_fraction,
            "tooluse": tooluse_token_fraction,
        },
        max_exact_eval_prompt_frac=max_exact_eval_prompt_frac,
        min_gsm_median_tokens=min_gsm_median_tokens,
        min_gsm_mean_tokens=min_gsm_mean_tokens,
        require_4domain_replay=require_4domain_replay,
        split_seed=split_seed,
    )

    # 8. Merge, shuffle deterministically, and assert row budget cap.
    all_train_paired = list(zip(sb_train_rows + replay_rows, sb_train_stats + replay_stats_tok, strict=True))
    if len(all_train_paired) > max_total_train_rows:
        raise AssertionError(f"total_train_rows {len(all_train_paired)} exceeds budget cap {max_total_train_rows}")
    random.Random(f"{split_seed}:r3_train_shuffle").shuffle(all_train_paired)
    final_train_rows = [r for r, _ in all_train_paired]
    final_train_stats = [st for _, st in all_train_paired]

    val_clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in val_pool]
    val_stats = [(int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1) for r in val_pool]

    # 9. Final verification: grammar, system prompt, exact Qwen3 token audit, & full 5-holdout contamination audit.
    sb_train_verify = _verify_spacebench_single_label(sb_train_rows, label="r3_spacebench_train")
    sb_val_verify = _verify_spacebench_single_label(val_clean, label="r3_spacebench_val")
    train_tok_audit = summarize_last_token_audit(final_train_rows, final_train_stats, max_seq_len=max_seq_len)
    val_tok_audit = summarize_last_token_audit(val_clean, val_stats, max_seq_len=max_seq_len)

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

    replay_contam: dict[str, int] = {k: 0 for k in holdouts}
    replay_contam["chat_dock_leaks"] = 0
    for r in replay_rows:
        u_txt = str(r["messages"][0]["content"])
        a_txt = str(r["messages"][-1]["content"])
        u_norm = _normalize_text(u_txt)
        is_mmlu_src = str(r.get("source", "")).startswith("replay_mmlu")
        q_norm = _normalize_text(_extract_bare_question(u_txt, strip_choices=is_mmlu_src))
        for hname, hset in holdouts.items():
            if u_norm in hset or (q_norm and q_norm in hset):
                replay_contam[hname] += 1
        if has_dock_leak(a_txt):
            replay_contam["chat_dock_leaks"] += 1
    if any(v > 0 for v in replay_contam.values()):
        raise AssertionError(f"Replay 5-holdout contamination/leak check FAILED: {replay_contam}")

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
        "dataset_name": "dagger_r3_v1",
        "model_tokenizer": model_id,
        "ffi_library_sha256": ffi_sha256,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "encoding": "ladder16",
        "teacher": "rule4",
        "t4_exempt_tiers": sorted(T4_EXEMPT_TIERS),
        "history_turns": DEFAULT_HISTORY_TURNS,
        "train_on_last_assistant_only_target": True,
        "split_seed": split_seed,
        "train_rows": len(final_train_rows),
        "val_rows": len(val_clean),
        "train_r3_anchor_rows": len(anchor_pool),
        "train_cpu_noise_tail_rows": len(cpu_noise_pool),
        "train_r1_retained_rows": len(r1_retained_pool),
        "train_dagger_r3_tail_rows": len(dagger_clean),
        "train_dagger_r3_pruned_non_t4_chatter_rows": pruned_chatter_non_t4_n,
        "train_replay_rows": len(replay_rows),
        "dagger_r3_replay_stats": dict(sorted(replay_stats.items())),
        "dagger_r3_selection_stats": dagger_select_stats,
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
        receipt = upload_private_r3_dataset(output_dir, repo_id=upload_repo, path_in_repo=upload_subdir)
        meta["upload_receipt"] = receipt
        (output_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_self_test(*, static_dir: Path, workers: int = 2) -> dict[str, Any]:
    """Verify T4 exemption, <15 m precision triggers, 4-domain replay calibration, and 5-holdout rejection."""
    lib_path = resolve_library_path()
    lib = ffi.load_library(lib_path)
    enc = encoding_code("ladder16")
    spec = teacher_code("rule4")
    assert spec is not None
    t_kind, t_param = spec

    with tempfile.TemporaryDirectory(prefix="dagger_r3_selftest_") as tmp:
        tmp_p = Path(tmp)
        rollout_file = tmp_p / "mock_r3_rollouts.jsonl"
        sd_dir = tmp_p / "mock_self_distill"
        sd_dir.mkdir(parents=True, exist_ok=True)
        out_dir = tmp_p / "out"

        # 1. Verify T4 exemption unit behavior directly: T4 large mid-band rows are NEVER pruned.
        synthetic_static = [
            {"tier": 3, "range_m": 100.0, "action_impulse_ns": 100.0},
            {"tier": 4, "range_m": 100.0, "action_impulse_ns": 1800.0},
        ]
        synthetic_dagger = [
            {"tier": 4, "range_m": 110.0, "action_impulse_ns": 2000.0},
            {"tier": 4, "range_m": 120.0, "action_impulse_ns": 1900.0},
            {"tier": 3, "range_m": 115.0, "action_impulse_ns": 1800.0},
            {"tier": 3, "range_m": 125.0, "action_impulse_ns": 1800.0},
        ]
        kept_cap, dropped_cap = enforce_midband_chatter_cap_r3(
            synthetic_dagger, synthetic_static, max_share=0.125, split_seed=42
        )
        t4_kept_after_cap = sum(1 for r in kept_cap if r["tier"] == 4)
        assert t4_kept_after_cap == 2, f"Tier 4 rows were erroneously pruned! kept={t4_kept_after_cap}"
        assert dropped_cap == 2, f"Expected 2 non-T4 chatter rows pruned, got {dropped_cap}"

        # 2. Synthesize 6 mock rollouts on fresh DAGGER_R3_SEEDS (60000..60005), including T4 under-burn.
        with open(rollout_file, "w", encoding="utf-8") as fh:
            for tier_idx, tier in enumerate(TIERS):
                seed = 60000 + tier_idx
                fl = ffi.Flight(tier, seed, teacher=True, lib=lib)
                try:
                    turn_log: list[dict[str, Any]] = []
                    for step_i in range(55):
                        t_act = fl.teacher_action(t_kind, t_param, enc)
                        if tier == 4 and step_i in (6, 12, 18):
                            # Deliberate T4 fault under-burn (coast 23 instead of counterburn).
                            act = "coast 23"
                        elif step_i == 4:
                            act = "fire 0:50 4:50 8:50 12:50 coast 0"
                        elif step_i == 5:
                            act = "fire 1:50 5:50 9:50 13:50 coast 0"
                        elif step_i == 22:
                            turn_log.append(
                                {"turn": len(turn_log), "status": "parse_error", "raw_text": "bad", "error_message": "bad"}
                            )
                            act = t_act
                        else:
                            act = t_act
                        turn_log.append({"turn": len(turn_log), "status": "ok", "raw_text": act})
                        if fl.step(act, enc).outcome != 0:
                            break
                    fh.write(
                        json.dumps(
                            {
                                "type": "episode",
                                "id": f"t{tier}_s{seed}",
                                "sample_index": 0,
                                "info": {"tier": tier, "seed": seed, "turn_log": turn_log},
                            }
                        )
                        + "\n"
                    )
                finally:
                    fl.close()

        # 3. Synthesize 4-domain replay pools + 1 deliberately contaminated IFEval row + 1 contaminated BFCL row
        #    to prove the contamination filter catches and strips both!
        holdouts_preview = _load_eval_holdout_texts_r3()
        gsm_gold_map = _load_gsm8k_train_gold_map()
        gsm_train_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
        gsm_train_raw = pq.read_table(gsm_train_p).to_pylist()
        prompt_templates = [
            "Please work through this arithmetic word problem carefully and show every step.\n\n{q}",
            "Let's solve the math question below step by step, explaining our reasoning clearly.\n\n{q}",
            "Calculate the answer to the following word problem with clear step-by-step reasoning.\n\n{q}",
            "Solve the following math problem step by step. Put your final numeric answer at the end as '#### <number>'.\n\nProblem: {q}",
        ]
        with open(sd_dir / "gsm8k_self_distill.jsonl", "w", encoding="utf-8") as fh:
            for idx, item in enumerate(gsm_train_raw[:2500]):
                q = str(item["question"]).strip()
                gold = gsm_gold_map.get(_normalize_text(q))
                if not gold:
                    continue
                tmpl = prompt_templates[3] if (idx % 10 == 0) else prompt_templates[idx % 3]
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
                            "messages": [
                                {"role": "user", "content": tmpl.format(q=q)},
                                {"role": "assistant", "content": expanded},
                            ],
                        }
                    )
                    + "\n"
                )

        with open(sd_dir / "chat_self_distill.jsonl", "w", encoding="utf-8") as fh:
            for idx in range(1200):
                u_txt = f"Explain distributed systems concept #{idx} and provide two engineering trade-offs."
                a_txt = (
                    f"In distributed systems (topic #{idx}), engineers balance consistency, fault isolation, "
                    "and predictable tail latency. First, bounded queues with explicit backpressure prevent "
                    "cascading memory exhaustion when downstream workers slow down. Second, deterministic state "
                    "machines paired with idempotent retries allow safe crash recovery without duplicate side "
                    "effects. Choosing between synchronous replication and asynchronous replication depends on "
                    "whether strict linearizability or lower write latency is more critical to callers."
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

        # Disjoint Instruction-Following pool + 1 intentionally contaminated google/IFEval prompt.
        p_if = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
        with open(p_if, encoding="utf-8") as f_if:
            real_ifeval_prompt = json.loads(f_if.readline())["prompt"]
        with open(sd_dir / "ifeval_disjoint.jsonl", "w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "finish_reason": "stop",
                        "messages": [
                            {"role": "user", "content": real_ifeval_prompt},
                            {"role": "assistant", "content": "Contaminated row that must be stripped."},
                        ],
                    }
                )
                + "\n"
            )
            for idx in range(600):
                letter = ("A", "B", "C", "D")[idx % 4]
                u_txt = (
                    f"Task #{idx}: Reply with exactly two bullet points summarizing database indexing, "
                    f"then end on a new line with ONLY the token 'CHOICE: {letter}'."
                )
                a_txt = (
                    f"- B-tree indexes accelerate ordered range scans and equality lookups for workload #{idx}.\n"
                    f"- Secondary indexes increase write amplification because every insert updates each index.\n"
                    f"CHOICE: {letter}"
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

        # Disjoint Tool-Use pool + 1 intentionally contaminated BFCL prompt.
        p_bf = hf_hub_download(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "BFCL_v3_simple.json", repo_type="dataset"
        )
        with open(p_bf, encoding="utf-8") as f_bf:
            real_bfcl_prompt = json.loads(f_bf.readline())["question"][0][0]["content"]
        with open(sd_dir / "tooluse_disjoint.jsonl", "w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "finish_reason": "stop",
                        "messages": [
                            {"role": "user", "content": real_bfcl_prompt},
                            {"role": "assistant", "content": '{"name": "triangle_area", "arguments": {"base": 10, "height": 5}}'},
                        ],
                    }
                )
                + "\n"
            )
            for idx in range(600):
                u_txt = (
                    f"Available tool: lookup_warehouse_stock(sku: str, region: str). "
                    f"User request #{idx}: Check inventory for SKU 'PART-{idx:04d}' in region 'us-west'."
                )
                a_txt = json.dumps(
                    {
                        "tool_call": {
                            "name": "lookup_warehouse_stock",
                            "arguments": {"sku": f"PART-{idx:04d}", "region": "us-west"},
                        }
                    }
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

        # 4. Verify DEV_SEEDS refusal works.
        refused_dev = False
        try:
            require_non_eval_seeds([2000])
        except ValueError:
            refused_dev = True
        assert refused_dev, "require_non_eval_seeds failed to reject DEV seed 2000!"

        # 5. Run full R3 assembly & hard gates with require_4domain_replay=True.
        meta = build_dagger_r3_dataset(
            rollout_paths=[rollout_file],
            static_dir=static_dir,
            self_distill_dir=sd_dir,
            output_dir=out_dir,
            dagger_target=240,
            tail_len=12,
            min_trigger_gap=6,
            require_4domain_replay=True,
            workers=workers,
        )
        assert meta["antichatter_audit"]["passed"] is True
        assert meta["antichatter_audit"]["t4_counterburns_preserved"] is True
        assert meta["antichatter_audit"]["terminal_lt15m_share"] >= 0.30
        assert meta["spacebench_contamination_audit"]["passed"] is True
        assert all(v == 0 for v in meta["replay_contamination_audit"].values())
        assert meta["self_distill_load_audit"]["counts"].get("ifeval_contam_ifeval_test", 0) == 1
        assert meta["self_distill_load_audit"]["counts"].get("tooluse_contam_bfcl_test", 0) == 1
        assert meta["replay_calibration"]["rows_by_domain"]["ifeval"] > 0
        assert meta["replay_calibration"]["rows_by_domain"]["tooluse"] > 0
        assert meta["train_token_audit"]["truncated_rows"] == 0
        assert meta["train_token_audit"]["zero_span_rows"] == 0
        assert 0.60 <= meta["train_token_audit"]["spacebench_share_incl_marker"] <= 0.70
        assert 0.30 <= meta["train_token_audit"]["replay_share_incl_marker"] <= 0.40
        assert 0.60 <= meta["train_token_audit"]["spacebench_share_content_eos"] <= 0.70
        assert 0.30 <= meta["train_token_audit"]["replay_share_content_eos"] <= 0.40

        return {
            "self_test_passed": True,
            "t4_cap_exemption_unit_passed": True,
            "t4_counterburns_preserved": meta["antichatter_audit"]["t4_counterburns_preserved"],
            "t4_midband_large_burn_rows": meta["antichatter_audit"]["t4_midband_large_burn_rows"],
            "non_t4_midband_large_burn_share": meta["antichatter_audit"]["non_t4_midband_large_burn_share"],
            "terminal_lt15m_share": meta["antichatter_audit"]["terminal_lt15m_share"],
            "terminal_lt10m_share": meta["antichatter_audit"]["terminal_lt10m_share"],
            "ifeval_contam_caught_and_stripped": meta["self_distill_load_audit"]["counts"].get(
                "ifeval_contam_ifeval_test", 0
            ),
            "bfcl_contam_caught_and_stripped": meta["self_distill_load_audit"]["counts"].get(
                "tooluse_contam_bfcl_test", 0
            ),
            "replay_rows_by_domain": meta["replay_calibration"]["rows_by_domain"],
            "replay_share_incl": meta["train_token_audit"]["replay_share_incl_marker"],
            "replay_share_content_eos": meta["train_token_audit"]["replay_share_content_eos"],
            "holdout_sizes_checked": {k: len(v) for k, v in holdouts_preview.items()},
            "refused_dev_seed": refused_dev,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build & audit DAgger Round 3 dataset (T4 exempt, 0-15m precision, 4-domain GenCap)."
    )
    p.add_argument(
        "--prepare_static_only",
        "--prestage_static_only",
        dest="prepare_static_only",
        action="store_true",
        help="Pre-stage R3 CPU anchors, 0-15m noise tails, T4-exempt R1 retained rows & val_400.",
    )
    p.add_argument("--self_test", action="store_true", help="Run end-to-end synthetic self-test.")
    p.add_argument("--expert_jsonl", default=DEFAULT_EXPERT_JSONL)
    p.add_argument("--r1_train_jsonl", default=DEFAULT_R1_TRAIN_JSONL)
    p.add_argument("--static_dir", default=DEFAULT_R3_STATIC_DIR)
    p.add_argument("--rollout_paths", nargs="+", default=[DEFAULT_R3_ROLLOUTS_DIR])
    p.add_argument("--self_distill_dir", default=DEFAULT_R3_SELF_DISTILL_DIR)
    p.add_argument("--gsm8k_self_distill", nargs="*", default=None)
    p.add_argument("--chat_self_distill", nargs="*", default=None)
    p.add_argument("--mmlu_self_distill", nargs="*", default=None)
    p.add_argument("--ifeval_disjoint", nargs="*", default=None)
    p.add_argument("--tooluse_disjoint", nargs="*", default=None)
    p.add_argument("--output_dir", default=DEFAULT_R3_OUTPUT_DIR)
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    p.add_argument("--anchor_target", type=int, default=DEFAULT_R3_ANCHOR_TARGET)
    p.add_argument("--cpu_noise_target", type=int, default=DEFAULT_R3_CPU_NOISE_TARGET)
    p.add_argument("--retained_r1_target", type=int, default=DEFAULT_R3_RETAINED_R1_TARGET)
    p.add_argument("--dagger_target", type=int, default=DEFAULT_R3_DAGGER_TARGET)
    p.add_argument("--val_target", type=int, default=DEFAULT_VAL_TARGET)
    p.add_argument("--tail_len", type=int, default=DEFAULT_TAIL_LEN)
    p.add_argument("--cpu_noise_tail_len", type=int, default=DEFAULT_CPU_NOISE_TAIL_LEN)
    p.add_argument("--min_trigger_gap", type=int, default=8)
    p.add_argument("--max_takeovers_per_episode", type=int, default=16)
    p.add_argument("--dead_tail_streak", type=int, default=8)
    p.add_argument("--target_replay_share", type=float, default=DEFAULT_R3_TARGET_REPLAY_SHARE)
    p.add_argument("--min_replay_share", type=float, default=DEFAULT_MIN_REPLAY_SHARE)
    p.add_argument("--max_replay_share", type=float, default=DEFAULT_MAX_REPLAY_SHARE)
    p.add_argument("--gsm_token_fraction", type=float, default=DEFAULT_R3_GSM8K_TOKEN_FRACTION)
    p.add_argument("--chat_token_fraction", type=float, default=DEFAULT_R3_CHAT_TOKEN_FRACTION)
    p.add_argument("--mmlu_token_fraction", type=float, default=DEFAULT_R3_MMLU_TOKEN_FRACTION)
    p.add_argument("--ifeval_token_fraction", type=float, default=DEFAULT_R3_IFEVAL_TOKEN_FRACTION)
    p.add_argument("--tooluse_token_fraction", type=float, default=DEFAULT_R3_TOOLUSE_TOKEN_FRACTION)
    p.add_argument("--require_4domain_replay", action="store_true")
    p.add_argument("--max_large_burn_share", type=float, default=DEFAULT_MAX_LARGE_BURN_MIDBAND_SHARE)
    p.add_argument("--max_exact_eval_prompt_frac", type=float, default=DEFAULT_MAX_EXACT_EVAL_PROMPT_FRAC)
    p.add_argument("--min_gsm_median_tokens", type=float, default=DEFAULT_MIN_GSM_COT_MEDIAN_TOKENS)
    p.add_argument("--min_gsm_mean_tokens", type=float, default=DEFAULT_MIN_GSM_COT_MEAN_TOKENS)
    p.add_argument("--max_total_train_rows", type=int, default=DEFAULT_R3_MAX_TOTAL_TRAIN_ROWS)
    p.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--upload_repo", default=None)
    p.add_argument("--upload_subdir", default="dagger_r3_v1")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    static_dir = Path(args.static_dir)

    if args.prepare_static_only:
        meta = build_static_r3_pools(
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

    meta = build_dagger_r3_dataset(
        rollout_paths=args.rollout_paths,
        static_dir=static_dir,
        self_distill_dir=Path(args.self_distill_dir),
        output_dir=Path(args.output_dir),
        gsm8k_self_distill=[Path(p) for p in args.gsm8k_self_distill] if args.gsm8k_self_distill else None,
        chat_self_distill=[Path(p) for p in args.chat_self_distill] if args.chat_self_distill else None,
        mmlu_self_distill=[Path(p) for p in args.mmlu_self_distill] if args.mmlu_self_distill else None,
        ifeval_disjoint=[Path(p) for p in args.ifeval_disjoint] if args.ifeval_disjoint else None,
        tooluse_disjoint=[Path(p) for p in args.tooluse_disjoint] if args.tooluse_disjoint else None,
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
        chat_token_fraction=args.chat_token_fraction,
        mmlu_token_fraction=args.mmlu_token_fraction,
        ifeval_token_fraction=args.ifeval_token_fraction,
        tooluse_token_fraction=args.tooluse_token_fraction,
        require_4domain_replay=args.require_4domain_replay,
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
