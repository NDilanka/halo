#!/usr/bin/env python3
"""Build, token-audit, and contamination-audit the Targeted On-Policy DAgger Round 1 dataset.

Constructs ``dagger_r1_v2`` for Halo SFT with ``train_on_last_assistant_only: true`` ($0 GPU spend):
  1. ~15,000 on-policy DAgger rows from ``v2_100`` rollouts on fresh ``DAGGER_SEEDS`` (40000+), replayed
     deterministically through ``libspacebench_dock_ffi.so``, queried with ``rule:4``, and STRICTLY filtered
     to states where ``rule:4`` achieves a verified strict dock from that exact state. Heavily weighted toward
     opening turns 1-8, terminal <5 m states outside [0.05, 0.10] m/s, and high-ROI Tiers 1/2/3/5, keeping
     100% of verified high-priority disagreements plus ~20-25% agreements.
  2. ~2,929 opening expert windows (turns 0-4, heavily turns 1-4) + ~3,000 anchor expert rows (turns >= 5,
     weighted toward terminal <5 m & hold entries) from ``rule4_ladder16_concise_stride1.jsonl`` (train seeds).
  3. Uncapped GSM8K ``train`` CoT (stripped ``<<...>>`` tags, 0 overlap with GSM8K ``test``) + clean
     complete-turn UltraChat ``train_sft`` (<=1,200 chars), dynamically calibrated with the exact
     ``Qwen/Qwen3-4B-Instruct-2507`` tokenizer under ``train_on_last_assistant_only: true`` so SpaceBench =
     60-70% (target 65%) and Math+Chat replay = 30-40% (target 35%, NEVER > 40%) of unmasked loss tokens.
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

DEFAULT_STATIC_POOLS_DIR = "/tmp/dagger_r1/static_pools"
DEFAULT_ROLLOUTS_DIR = "/tmp/dagger_r1/rollouts_240"
DEFAULT_OUTPUT_DIR = "/tmp/dagger_r1/dagger_r1_v2"

DEFAULT_DAGGER_TARGET = 15000
DEFAULT_OPENING_TARGET = 2929
DEFAULT_ANCHOR_TARGET = 3000
DEFAULT_VAL_TARGET = 400
DEFAULT_TARGET_REPLAY_SHARE = 0.35
DEFAULT_MIN_REPLAY_SHARE = 0.30
DEFAULT_MAX_REPLAY_SHARE = 0.40
DEFAULT_GSM8K_TOKEN_FRACTION = 0.62
DEFAULT_ULTRACHAT_MIN_CHARS = 200
DEFAULT_ULTRACHAT_MAX_CHARS = 1200

_EPISODE_ID_RE = re.compile(r"t(\d+)_s(\d+)")
_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_WS_RE = re.compile(r"\s+")
_HIGH_ROI_TIERS: frozenset[int] = frozenset((1, 2, 3, 5))

# Worker-local tokenizer state for fast parallel last-assistant token auditing.
_LAST_TOK_STATE: dict[str, Any] = {}


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _init_last_tok_worker(tok_path: str, cfg_path: str) -> None:
    from jinja2 import Environment
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    tmpl = Environment().from_string(cfg["chat_template"])
    resp_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
    eos_id = tok.encode("<|im_end|>", add_special_tokens=False).ids[0]
    _LAST_TOK_STATE.clear()
    _LAST_TOK_STATE.update({"tok": tok, "tmpl": tmpl, "resp_ids": resp_ids, "eos_id": eos_id})


def _count_last_assistant_single(messages: Sequence[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Return (seq_len, last_unmasked_incl_marker, last_unmasked_content_eos, matched_spans_last)."""
    tok = _LAST_TOK_STATE["tok"]
    tmpl = _LAST_TOK_STATE["tmpl"]
    resp_ids: list[int] = _LAST_TOK_STATE["resp_ids"]
    eos_id: int = _LAST_TOK_STATE["eos_id"]

    rendered = tmpl.render(messages=messages, add_generation_prompt=False, tools=None)
    ids: list[int] = tok.encode(rendered, add_special_tokens=False).ids
    m = len(resp_ids)
    n = len(ids)

    # Match Halo's DataCollatorForCompletionOnlyLM(train_on_last_assistant_only=True, PADDED_SPAN_POLICY).
    last_start = -1
    for i in range(n - m + 1):
        if ids[i] == resp_ids[0] and ids[i : i + m] == resp_ids:
            last_start = i
    if last_start == -1:
        return n, 0, 0, 0
    end = -1
    for k in range(last_start + m, n):
        if ids[k] == eos_id:
            end = k
            break
    if end == -1:
        return n, 0, 0, 0
    return n, (end - last_start + 1), (end - (last_start + m) + 1), 1


def _tokenize_last_chunk(chunk: list[list[dict[str, Any]]]) -> list[tuple[int, int, int, int]]:
    return [_count_last_assistant_single(msgs) for msgs in chunk]


def tokenize_last_assistant_parallel(
    rows: Sequence[dict[str, Any]],
    *,
    tok_path: str,
    cfg_path: str,
    workers: int,
) -> list[tuple[int, int, int, int]]:
    """Compute exact Qwen3 (seq_len, last_incl_marker, last_content_eos, spans) under train_on_last_assistant_only."""
    if not rows:
        return []
    n_workers = max(1, workers)
    msgs_list = [r["messages"] for r in rows]
    if n_workers == 1 or len(rows) < 400:
        _init_last_tok_worker(tok_path, cfg_path)
        return [_count_last_assistant_single(m) for m in msgs_list]
    chunk_size = max(250, math.ceil(len(msgs_list) / (n_workers * 4)))
    chunks = [msgs_list[i : i + chunk_size] for i in range(0, len(msgs_list), chunk_size)]
    out: list[tuple[int, int, int, int]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_last_tok_worker,
        initargs=(tok_path, cfg_path),
    ) as pool:
        for res in pool.map(_tokenize_last_chunk, chunks):
            out.extend(res)
    return out


def _uniform_row(
    *,
    messages: list[dict[str, str]],
    source: str,
    tier: int | None = None,
    seed: int | None = None,
    turn: int | None = None,
    priority_tag: str | None = None,
    agreed: bool | None = None,
    range_m: float | None = None,
    closing_m_s: float | None = None,
) -> dict[str, Any]:
    """Construct a row with a uniform Arrow-safe schema across SpaceBench and replay splits."""
    return {
        "messages": messages,
        "source": source,
        "tier": tier,
        "seed": seed,
        "turn": turn,
        "priority_tag": priority_tag,
        "agreed": agreed,
        "range_m": round(range_m, 4) if range_m is not None else None,
        "closing_m_s": round(closing_m_s, 4) if closing_m_s is not None else None,
    }


def build_static_pools(
    *,
    expert_jsonl: Path,
    static_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    opening_target: int = DEFAULT_OPENING_TARGET,
    anchor_target: int = DEFAULT_ANCHOR_TARGET,
    val_target: int = DEFAULT_VAL_TARGET,
    ultrachat_pool_cap: int = 4000,
    ultrachat_min_chars: int = DEFAULT_ULTRACHAT_MIN_CHARS,
    ultrachat_max_chars: int = DEFAULT_ULTRACHAT_MAX_CHARS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 4,
) -> dict[str, Any]:
    """Pre-stage opening/anchor expert pools, val split, and audited GSM8K-train + UltraChat replay pools."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.monotonic()
    tok_path, cfg_path = resolve_qwen3_tokenizer_files(model_id)
    static_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover expert flights & enforce exact seed isolation and train/val flight split.
    flights: set[tuple[int, int]] = set()
    total_expert_input = 0
    with open(expert_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            total_expert_input += 1
            flights.add((int(row["tier"]), int(row["seed"])))
    require_non_eval_seeds([seed for _, seed in flights])
    train_flights, val_flights = split_flights_by_tier(flights, val_fraction=val_fraction, split_seed=split_seed)

    # 2. Extract Opening Expert Pool (turns 0..4), Anchor Expert Pool (turns >= 5), and Val Pool.
    opening_by_tier_turn: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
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
            key = (tier, seed)

            if key in val_flights:
                # Keep diverse turns across opening (0..4) and stride-5 later turns for held-out val.
                if turn <= 4 or turn % 5 == 0:
                    val_by_tier[tier].append(
                        _uniform_row(
                            messages=msgs,
                            source="spacebench_val",
                            tier=tier,
                            seed=seed,
                            turn=turn,
                            priority_tag="val_opening" if turn <= 4 else "val_mid_late",
                            range_m=rng_m,
                            closing_m_s=cls_v,
                        )
                    )
                continue

            if turn <= 4:
                opening_by_tier_turn[(tier, turn)].append(
                    _uniform_row(
                        messages=msgs,
                        source="spacebench_opening_expert",
                        tier=tier,
                        seed=seed,
                        turn=turn,
                        priority_tag=f"expert_open_t{turn}",
                        range_m=rng_m,
                        closing_m_s=cls_v,
                    )
                )
            else:
                # Bucket later turns into terminal (<5m), hold neighborhoods, and mid-approach.
                if rng_m is not None and rng_m < 5.0:
                    bname = "terminal_lt5m"
                elif rng_m is not None and (
                    242.0 <= rng_m <= 258.0 or 25.0 <= rng_m <= 36.0 or 7.0 <= rng_m <= 14.0
                ):
                    bname = "hold_zone"
                elif turn % 4 == 0:
                    bname = "mid_approach"
                else:
                    continue
                anchor_buckets[(tier, bname)].append(
                    _uniform_row(
                        messages=msgs,
                        source="spacebench_anchor_expert",
                        tier=tier,
                        seed=seed,
                        turn=turn,
                        priority_tag=f"expert_{bname}",
                        range_m=rng_m,
                        closing_m_s=cls_v,
                    )
                )

    # Opening pool: equal across Tiers 1-6, weighted [0: 10%, 1: 30%, 2: 30%, 3: 15%, 4: 15%] to hammer turn 1-2!
    turn_weights = (0.10, 0.30, 0.30, 0.15, 0.15)
    open_tier_quotas = _distribute_int(opening_target, [1.0] * len(TIERS))
    opening_rows: list[dict[str, Any]] = []
    for tier, tq in zip(TIERS, open_tier_quotas, strict=True):
        sub_quotas = _distribute_int(tq, turn_weights)
        for turn_i, sq in enumerate(sub_quotas):
            pool = opening_by_tier_turn[(tier, turn_i)]
            rng = random.Random(f"{split_seed}:open:t{tier}:k{turn_i}")
            rng.shuffle(pool)
            opening_rows.extend(pool[:sq])

    # Anchor pool: equal across Tiers 1-6, weighted 40% terminal <5m, 30% hold zones, 30% mid-approach.
    anchor_tier_quotas = _distribute_int(anchor_target, [1.0] * len(TIERS))
    anchor_rows: list[dict[str, Any]] = []
    for tier, tq in zip(TIERS, anchor_tier_quotas, strict=True):
        b_names = ("terminal_lt5m", "hold_zone", "mid_approach")
        b_quotas = _distribute_int(tq, (0.40, 0.30, 0.30))
        picked_tier: list[dict[str, Any]] = []
        leftover_pool: list[dict[str, Any]] = []
        for bname, bq in zip(b_names, b_quotas, strict=True):
            pool = anchor_buckets[(tier, bname)]
            rng = random.Random(f"{split_seed}:anchor:t{tier}:{bname}")
            rng.shuffle(pool)
            picked_tier.extend(pool[:bq])
            leftover_pool.extend(pool[bq:])
        if len(picked_tier) < tq:
            rng = random.Random(f"{split_seed}:anchor_fill:t{tier}")
            rng.shuffle(leftover_pool)
            picked_tier.extend(leftover_pool[: tq - len(picked_tier)])
        anchor_rows.extend(picked_tier[:tq])

    # Validation pool: 400 rows stratified across Tiers 1-6 (25% opening, 75% mid/late).
    val_tier_quotas = _distribute_int(val_target, [1.0] * len(TIERS))
    val_rows: list[dict[str, Any]] = []
    for tier, vq in zip(TIERS, val_tier_quotas, strict=True):
        pool = val_by_tier[tier]
        v_open = [r for r in pool if r["turn"] is not None and r["turn"] <= 4]
        v_later = [r for r in pool if r["turn"] is not None and r["turn"] > 4]
        rng = random.Random(f"{split_seed}:val:t{tier}")
        rng.shuffle(v_open)
        rng.shuffle(v_later)
        n_open = min(len(v_open), max(1, round(vq * 0.25)))
        val_rows.extend(v_open[:n_open])
        val_rows.extend(v_later[: vq - n_open])

    # 3. Build uncapped GSM8K `train` CoT replay pool with strict 0-overlap verification against `test`.
    gsm_train_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    gsm_test_p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    gsm_train_raw = pq.read_table(gsm_train_p).to_pylist()
    gsm_test_raw = pq.read_table(gsm_test_p).to_pylist()
    gsm_test_norm = {_normalize_text(str(r["question"])) for r in gsm_test_raw}

    gsm_rows: list[dict[str, Any]] = []
    gsm_overlap = 0
    seen_gsm: set[str] = set()
    rng_gsm = random.Random(f"{split_seed}:gsm8k_prompt_style")
    for idx, item in enumerate(gsm_train_raw):
        q = str(item["question"]).strip()
        q_norm = _normalize_text(q)
        if q_norm in gsm_test_norm:
            gsm_overlap += 1
            continue
        if q_norm in seen_gsm:
            continue
        seen_gsm.add(q_norm)
        ans = _CALC_TAG_RE.sub("", str(item["answer"])).strip()
        if "####" not in ans or len(ans) < 15:
            continue
        if "<|im_start|>" in q or "<|im_end|>" in q or "<|im_start|>" in ans or "<|im_end|>" in ans:
            continue
        # Mix eval prompt format (60%) with natural phrasing (40%) so model stays general.
        if rng_gsm.random() < 0.60:
            user_prompt = (
                "Solve the following math problem step by step. "
                "Put your final numeric answer at the end as '#### <number>'.\n\n"
                f"Problem: {q}"
            )
        else:
            user_prompt = (
                "Solve this math problem step by step and end with '#### <number>'.\n\n"
                f"{q}"
            )
        gsm_rows.append(
            _uniform_row(
                messages=[{"role": "user", "content": user_prompt}, {"role": "assistant", "content": ans}],
                source="replay_gsm8k_cot",
                priority_tag=f"gsm8k_train_{idx}",
            )
        )
    if gsm_overlap != 0:
        raise AssertionError(f"GSM8K train/test overlap detected: {gsm_overlap}")

    # 4. Build uncapped/medium UltraChat `train_sft` replay pool (200..1,200 chars, clean complete turns).
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub/datasets--HuggingFaceH4--ultrachat_200k")
    uc_parquets = sorted(glob.glob(cache_dir + "/**/train_sft-*.parquet", recursive=True))
    if not uc_parquets:
        raise FileNotFoundError("No cached ultrachat_200k train_sft parquets found")

    uc_candidates: list[dict[str, Any]] = []
    seen_uc: set[str] = set()
    for pf_path in uc_parquets:
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
            for msgs in batch.column("messages").to_pylist():
                if not msgs or len(msgs) < 2:
                    continue
                if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                    continue
                # Accept clean 1-turn or 2-turn complete prefix whose FINAL assistant response is 200..1200 chars.
                clean: list[dict[str, str]] = []
                bad = False
                max_pairs = min(2, len(msgs) // 2)
                for p_idx in range(max_pairs):
                    u, a = msgs[2 * p_idx], msgs[2 * p_idx + 1]
                    if u.get("role") != "user" or a.get("role") != "assistant":
                        break
                    uc = str(u.get("content") or "").strip()
                    ac = str(a.get("content") or "").strip()
                    if len(uc) < 10 or len(ac) < 40 or len(ac) > ultrachat_max_chars:
                        break
                    if "<|im_start|>" in uc or "<|im_end|>" in uc or "<|im_start|>" in ac or "<|im_end|>" in ac:
                        bad = True
                        break
                    clean.append({"role": "user", "content": uc})
                    clean.append({"role": "assistant", "content": ac})
                if bad or not clean:
                    continue
                last_asst_len = len(clean[-1]["content"])
                if not (ultrachat_min_chars <= last_asst_len <= ultrachat_max_chars):
                    continue
                h = hashlib.sha256(json.dumps(clean, ensure_ascii=True).encode("utf-8")).hexdigest()
                if h in seen_uc:
                    continue
                seen_uc.add(h)
                uc_candidates.append(
                    _uniform_row(
                        messages=clean,
                        source="replay_ultrachat",
                        priority_tag=f"uc_{len(clean)//2}turn",
                    )
                )
    rng_uc = random.Random(f"{split_seed}:ultrachat_pool")
    rng_uc.shuffle(uc_candidates)
    uc_pool = uc_candidates[:ultrachat_pool_cap]

    # 5. Exact Qwen3 last-assistant tokenization of every static pool (dropping any > max_seq_len).
    open_tok = tokenize_last_assistant_parallel(opening_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    anchor_tok = tokenize_last_assistant_parallel(anchor_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    val_tok = tokenize_last_assistant_parallel(val_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    gsm_tok = tokenize_last_assistant_parallel(gsm_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers)
    uc_tok = tokenize_last_assistant_parallel(uc_pool, tok_path=tok_path, cfg_path=cfg_path, workers=workers)

    def _filter_and_annotate(rows: list[dict[str, Any]], stats: list[tuple[int, int, int, int]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        seq_lens, incls, excls = [], [], []
        for r, (sl, inc, exc, sp) in zip(rows, stats, strict=True):
            if sl <= max_seq_len and sp == 1 and inc > 0 and exc > 0:
                kept.append({**r, "_tok_seq": sl, "_tok_incl": inc, "_tok_excl": exc})
                seq_lens.append(sl)
                incls.append(inc)
                excls.append(exc)
        n = max(1, len(kept))
        return kept, {
            "rows": len(kept),
            "dropped_over_max_seq_or_span": len(rows) - len(kept),
            "seq_len_mean": round(sum(seq_lens) / n, 2),
            "seq_len_max": max(seq_lens) if seq_lens else 0,
            "last_incl_mean": round(sum(incls) / n, 2),
            "last_incl_total": sum(incls),
            "last_excl_mean": round(sum(excls) / n, 2),
            "last_excl_total": sum(excls),
        }

    opening_kept, open_summary = _filter_and_annotate(opening_rows, open_tok)
    anchor_kept, anchor_summary = _filter_and_annotate(anchor_rows, anchor_tok)
    val_kept, val_summary = _filter_and_annotate(val_rows, val_tok)
    gsm_kept, gsm_summary = _filter_and_annotate(gsm_rows, gsm_tok)
    uc_kept, uc_summary = _filter_and_annotate(uc_pool, uc_tok)

    def _write_jsonl(path: Path, items: Sequence[dict[str, Any]]) -> int:
        with open(path, "w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=True) + "\n")
        return path.stat().st_size

    files_info = {
        "opening_expert.jsonl": _write_jsonl(static_dir / "opening_expert.jsonl", opening_kept),
        "anchor_expert.jsonl": _write_jsonl(static_dir / "anchor_expert.jsonl", anchor_kept),
        "val_400.jsonl": _write_jsonl(static_dir / "val_400.jsonl", val_kept),
        "replay_gsm8k_train.jsonl": _write_jsonl(static_dir / "replay_gsm8k_train.jsonl", gsm_kept),
        "replay_ultrachat_train.jsonl": _write_jsonl(static_dir / "replay_ultrachat_train.jsonl", uc_kept),
    }

    meta = {
        "model_tokenizer": model_id,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "expert_input_rows": total_expert_input,
        "train_flights_count": len(train_flights),
        "val_flights_count": len(val_flights),
        "val_flights": sorted([list(fl) for fl in val_flights]),
        "gsm8k_train_rows_raw": len(gsm_train_raw),
        "gsm8k_test_rows_checked": len(gsm_test_raw),
        "gsm8k_train_vs_test_overlap": gsm_overlap,
        "ultrachat_total_clean_candidates": len(uc_candidates),
        "ultrachat_char_bounds": [ultrachat_min_chars, ultrachat_max_chars],
        "opening_turn_counts": dict(sorted(Counter(r["turn"] for r in opening_kept).items())),
        "opening_tier_counts": dict(sorted(Counter(f"tier{r['tier']}" for r in opening_kept).items())),
        "anchor_priority_counts": dict(sorted(Counter(r["priority_tag"] for r in anchor_kept).items())),
        "summaries": {
            "opening_expert": open_summary,
            "anchor_expert": anchor_summary,
            "val_400": val_summary,
            "replay_gsm8k_train": gsm_summary,
            "replay_ultrachat_train": uc_summary,
        },
        "files_bytes": files_info,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (static_dir / "static_pools_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _extract_tier_seed(row: dict[str, Any]) -> tuple[int, int]:
    info = row.get("info") or {}
    if "tier" in info and "seed" in info:
        return int(info["tier"]), int(info["seed"])
    ctx = row.get("context") or {}
    if "tier" in ctx and "seed" in ctx:
        return int(ctx["tier"]), int(ctx["seed"])
    m = _EPISODE_ID_RE.fullmatch(str(row.get("id", "")))
    if m:
        return int(m.group(1)), int(m.group(2))
    raise ValueError(f"cannot determine (tier, seed) for episode id={row.get('id')!r}")


def load_rollout_episodes(rollout_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load episode dicts from one or more trajectory JSONL files or directories."""
    files: list[Path] = []
    for raw in rollout_paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        elif p.is_file():
            files.append(p)
        else:
            files.extend(Path(m) for m in sorted(glob.glob(str(raw))))
    if not files:
        raise FileNotFoundError(f"no trajectory JSONL files found under {rollout_paths}")

    episodes: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int, str]] = set()
    for fp in files:
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") != "episode":
                    continue
                tier, seed = _extract_tier_seed(row)
                ep_key = (tier, seed, str(row.get("sample_index", 0)))
                if ep_key in seen_keys:
                    continue
                seen_keys.add(ep_key)
                episodes.append(row)
    if not episodes:
        raise ValueError(f"no type=='episode' rows found in {[str(f) for f in files]}")
    return episodes


def _verify_strict_dockable(
    flight: ffi.Flight,
    *,
    t_kind: int,
    t_param: int,
    enc: int,
    first_action: str,
) -> bool:
    """Clone ``flight``, step ``first_action`` (rule:4), then roll out ``rule:4`` to completion; True iff strict dock."""
    twin = flight.clone()
    try:
        step0 = twin.step(first_action, encoding=enc)
        if step0.outcome != 0:
            return bool(twin.metrics().strict_success)
        for _ in range(MAX_RECOVERY_ROLLOUT_TURNS):
            try:
                act = twin.teacher_action(t_kind, t_param, enc)
            except ffi.SpaceBenchError as exc:
                if exc.status == ffi.SB_ERR_NO_REFERENCE:
                    return False
                raise
            step = twin.step(act, encoding=enc)
            if step.outcome != 0:
                break
        return bool(twin.metrics().strict_success)
    finally:
        twin.close()


def _classify_state(
    *,
    tier: int,
    turn_idx: int,
    range_m: float | None,
    closing_m_s: float | None,
    agreed: bool,
) -> tuple[int, str]:
    """Assign (priority_rank, tag); lower rank = higher priority for DAgger labeling."""
    if 1 <= turn_idx <= 8:
        return (0, "p0_opening_1_8_disagree" if not agreed else "p0_opening_1_8_agree")
    if turn_idx == 0 and not agreed:
        return (0, "p0_opening_0_disagree")
    if range_m is not None and range_m < 5.0 and closing_m_s is not None and (closing_m_s < 0.05 or closing_m_s > 0.10):
        tag = "p1_term_lt5m_slow" if closing_m_s < 0.05 else "p1_term_lt5m_fast"
        return (1, tag)
    if closing_m_s is not None and (
        closing_m_s < -0.05 or (range_m is not None and range_m < 25.0 and closing_m_s < 0.03)
    ):
        return (2, "p2_backout_or_creeper")
    if not agreed:
        if tier in _HIGH_ROI_TIERS:
            return (3, f"p3_disagree_t{tier}")
        return (4, f"p4_disagree_t{tier}")
    if tier in _HIGH_ROI_TIERS:
        return (5, f"p5_agree_t{tier}")
    return (6, f"p6_agree_t{tier}")


def _replay_episodes_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Replay a shard of on-policy episodes, query rule:4, and verify strict-dockability on candidate states."""
    worker_id: int = task["worker_id"]
    lib_path: str = task["lib_path"]
    episodes: list[dict[str, Any]] = task["episodes"]
    encoding_name: str = task["encoding_name"]
    history_turns: int = task["history_turns"]
    split_seed: int = task["split_seed"]
    agreement_keep_prob: float = task["agreement_keep_prob"]
    max_verify_per_episode: int = task["max_verify_per_episode"]
    dead_tail_streak: int = task["dead_tail_streak"]

    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding_name)
    spec = teacher_code("rule4")
    assert spec is not None
    t_kind, t_param = spec
    rng = random.Random(f"{split_seed}:dagger_worker:{worker_id}")

    verified_rows: list[dict[str, Any]] = []
    stats = Counter()

    for ep_i, row in enumerate(episodes):
        tier, seed = _extract_tier_seed(row)
        info = row.get("info") or {}
        turn_log = list(info.get("turn_log") or [])
        if not turn_log:
            # Fallback to executed_actions if turn_log is missing.
            turn_log = [{"status": "ok", "raw_text": a} for a in (info.get("executed_actions") or [])]
        if not turn_log:
            stats["empty_episodes"] += 1
            continue

        # Pass 1 (fast ~5ms): replay once to inspect turn count & select which step indices to verify.
        flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
        try:
            brief = flight.brief(enc)
            system_text = format_system_prompt(brief, DEFAULT_SYSTEM_INSTRUCTION)
            history: list[dict[str, str]] = [{"role": "system", "content": system_text}]
            ep_verified = 0
            consec_unrec = 0
            dead_tail = False
            sim_turn = 0
            pending_error_msg: str | None = None

            for turn_entry in turn_log:
                status = str(turn_entry.get("status") or "ok")
                raw = str(turn_entry.get("raw_text") or "").strip()
                if status in ("length_cutoff", "empty"):
                    stats["skipped_cutoff_empty"] += 1
                    continue

                disp = flight.display()
                user_text = format_invalid_action_feedback(pending_error_msg, disp) if pending_error_msg else disp
                pending_error_msg = None
                history.append({"role": "user", "content": user_text})

                # Query rule:4 at the current live state before applying the student's action.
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
                agreed = (status == "ok") and (teacher_act is not None) and (raw == teacher_act)
                prio_rank, prio_tag = _classify_state(
                    tier=tier,
                    turn_idx=sim_turn,
                    range_m=rng_m,
                    closing_m_s=cls_v,
                    agreed=agreed,
                )
                stats["states_visited"] += 1
                if agreed:
                    stats["states_agreed"] += 1
                else:
                    stats["states_disagreed"] += 1

                # Decide whether to run full strict-dock verification on this state.
                is_must_check = prio_rank in (0, 1)
                should_check = False
                if teacher_act is not None and (is_must_check or ep_verified < max_verify_per_episode):
                    if is_must_check:
                        should_check = True
                    elif not dead_tail:
                        if prio_rank == 2:
                            should_check = True
                        elif prio_rank == 3:
                            should_check = True
                        elif prio_rank == 4:
                            # Tiers 4/6 disagreements: verify 55% (still substantial, de-emphasized vs T1/2/3/5).
                            should_check = rng.random() < 0.55
                        elif prio_rank == 5:
                            should_check = rng.random() < agreement_keep_prob
                        else:
                            should_check = rng.random() < (agreement_keep_prob * 0.50)

                if should_check and teacher_act is not None:
                    stats["states_checked"] += 1
                    strict_ok = _verify_strict_dockable(
                        flight, t_kind=t_kind, t_param=t_param, enc=enc, first_action=teacher_act
                    )
                    if strict_ok:
                        stats["states_strict_dockable"] += 1
                        consec_unrec = 0
                        ep_verified += 1
                        prefix = slice_conversation(history, history_turns)
                        msgs = [*prefix, {"role": "assistant", "content": teacher_act}]
                        verified_rows.append(
                            {
                                **_uniform_row(
                                    messages=msgs,
                                    source="spacebench_dagger_r1",
                                    tier=tier,
                                    seed=seed,
                                    turn=sim_turn,
                                    priority_tag=prio_tag,
                                    agreed=agreed,
                                    range_m=rng_m,
                                    closing_m_s=cls_v,
                                ),
                                "_prio_rank": prio_rank,
                            }
                        )
                    else:
                        stats["states_unrecoverable_filtered"] += 1
                        if sim_turn >= 20 and prio_rank >= 2:
                            consec_unrec += 1
                            if consec_unrec >= dead_tail_streak:
                                dead_tail = True

                # Advance live flight by the student's actual action to follow the true on-policy trajectory.
                if status == "ok":
                    history.append({"role": "assistant", "content": raw})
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
        finally:
            flight.close()

        stats["episodes_replayed"] += 1
        if (ep_i + 1) % 20 == 0:
            print(
                f"[dagger w{worker_id}] episodes={ep_i + 1}/{len(episodes)} "
                f"checked={stats['states_checked']} strict={stats['states_strict_dockable']} "
                f"filtered_unrec={stats['states_unrecoverable_filtered']}",
                flush=True,
            )

    return {"rows": verified_rows, "stats": dict(stats)}


def select_targeted_dagger_rows(
    verified_rows: list[dict[str, Any]],
    *,
    target: int,
    split_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select up to ``target`` verified strict-dockable DAgger rows respecting targeted priority weighting."""
    rng = random.Random(f"{split_seed}:dagger_select")
    by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in verified_rows:
        by_rank[int(r["_prio_rank"])].append(r)
    for k in by_rank:
        rng.shuffle(by_rank[k])

    selected: list[dict[str, Any]] = []
    # Cap agreements at ~25% of target so disagreements drive recovery while agreements anchor working behavior.
    max_agreements = int(round(target * 0.25))
    agreements_added = 0

    # Priority order: 0 (opening 1-8) -> 1 (terminal <5m outside [0.05,0.10]) -> 2 (backout/creeper) ->
    # 3 (T1/2/3/5 disagreements) -> 5 (T1/2/3/5 agreements, capped) -> 4 (T4/6 disagreements) -> 6 (T4/6 agreements).
    for rank in (0, 1, 2, 3, 5, 4, 6):
        if len(selected) >= target:
            break
        pool = by_rank.get(rank, [])
        for r in pool:
            if len(selected) >= target:
                break
            is_ag = bool(r.get("agreed"))
            if is_ag and rank >= 5 and agreements_added >= max_agreements:
                continue
            selected.append({k: v for k, v in r.items() if not k.startswith("_")})
            if is_ag:
                agreements_added += 1

    # If we still have room and unused verified agreements, top up cleanly.
    if len(selected) < target:
        seen_ids = {id(r) for r in selected}
        leftovers = [r for r in verified_rows if id(r) not in seen_ids]
        rng.shuffle(leftovers)
        for r in leftovers:
            if len(selected) >= target:
                break
            selected.append({k: v for k, v in r.items() if not k.startswith("_")})

    tag_counts = Counter(str(r["priority_tag"]) for r in selected)
    tier_counts = Counter(f"tier{r['tier']}" for r in selected)
    n_agree = sum(1 for r in selected if r.get("agreed"))
    return selected, {
        "verified_pool_total": len(verified_rows),
        "selected_total": len(selected),
        "selected_disagreements": len(selected) - n_agree,
        "selected_agreements": n_agree,
        "selected_agreement_fraction": round(n_agree / max(1, len(selected)), 4),
        "selected_by_tier": dict(sorted(tier_counts.items())),
        "selected_by_priority_tag": dict(sorted(tag_counts.items())),
    }


def calibrate_math_chat_replay(
    *,
    gsm_pool: list[dict[str, Any]],
    uc_pool: list[dict[str, Any]],
    spacebench_incl_total: int,
    spacebench_excl_total: int,
    target_replay_share: float,
    min_replay_share: float,
    max_replay_share: float,
    gsm_token_fraction: float,
    split_seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]], dict[str, Any]]:
    """Select uncapped GSM8K-train CoT + UltraChat rows hitting exact target_replay_share in [min, max]."""
    target_replay_incl = int(round(spacebench_incl_total * target_replay_share / (1.0 - target_replay_share)))
    target_gsm_incl = int(round(target_replay_incl * gsm_token_fraction))
    target_uc_incl = target_replay_incl - target_gsm_incl

    rng_g = random.Random(f"{split_seed}:cal_gsm")
    rng_u = random.Random(f"{split_seed}:cal_uc")
    gsm_order = list(gsm_pool)
    uc_order = list(uc_pool)
    rng_g.shuffle(gsm_order)
    rng_u.shuffle(uc_order)

    sel_gsm: list[dict[str, Any]] = []
    sel_uc: list[dict[str, Any]] = []
    gsm_incl = gsm_excl = 0
    for r in gsm_order:
        if gsm_incl >= target_gsm_incl:
            break
        sel_gsm.append(r)
        gsm_incl += int(r["_tok_incl"])
        gsm_excl += int(r["_tok_excl"])

    uc_incl = uc_excl = 0
    for r in uc_order:
        if uc_incl >= target_uc_incl:
            break
        sel_uc.append(r)
        uc_incl += int(r["_tok_incl"])
        uc_excl += int(r["_tok_excl"])

    # If either pool ran short, top up from the other to stay inside [min_replay_share, max_replay_share].
    total_rp_incl = gsm_incl + uc_incl
    total_rp_excl = gsm_excl + uc_excl
    share_incl = total_rp_incl / max(1, spacebench_incl_total + total_rp_incl)
    share_excl = total_rp_excl / max(1, spacebench_excl_total + total_rp_excl)

    if not (min_replay_share <= share_incl <= max_replay_share):
        raise RuntimeError(
            f"calibrated replay share (include_marker=True) {share_incl:.4f} outside "
            f"[{min_replay_share}, {max_replay_share}]"
        )
    if not (min_replay_share <= share_excl <= max_replay_share):
        raise RuntimeError(
            f"calibrated replay share (content+eos) {share_excl:.4f} outside "
            f"[{min_replay_share}, {max_replay_share}]"
        )

    out_rows: list[dict[str, Any]] = []
    out_stats: list[tuple[int, int, int, int]] = []
    for r in sel_gsm + sel_uc:
        out_stats.append((int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1))
        out_rows.append({k: v for k, v in r.items() if not k.startswith("_")})

    return out_rows, out_stats, {
        "target_replay_share": target_replay_share,
        "target_replay_incl_tokens": target_replay_incl,
        "gsm8k_rows": len(sel_gsm),
        "gsm8k_incl_tokens": gsm_incl,
        "gsm8k_excl_tokens": gsm_excl,
        "gsm8k_share_of_total_incl": round(gsm_incl / max(1, spacebench_incl_total + total_rp_incl), 5),
        "ultrachat_rows": len(sel_uc),
        "ultrachat_incl_tokens": uc_incl,
        "ultrachat_excl_tokens": uc_excl,
        "ultrachat_share_of_total_incl": round(uc_incl / max(1, spacebench_incl_total + total_rp_incl), 5),
        "total_replay_rows": len(out_rows),
        "replay_share_incl_marker": round(share_incl, 5),
        "replay_share_content_eos": round(share_excl, 5),
        "spacebench_share_incl_marker": round(1.0 - share_incl, 5),
        "spacebench_share_content_eos": round(1.0 - share_excl, 5),
    }


def _load_static_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _verify_spacebench_single_label(rows: Sequence[dict[str, Any]], *, label: str) -> dict[str, Any]:
    invalid_actions = 0
    bad_sys = 0
    bad_roles = 0
    for r in rows:
        msgs = r["messages"]
        if len(msgs) < 3 or msgs[0]["role"] != "system" or msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
            bad_roles += 1
        if not str(msgs[0]["content"]).rstrip().endswith(DEFAULT_SYSTEM_INSTRUCTION):
            bad_sys += 1
        if not is_valid_ladder16_action(str(msgs[-1]["content"])):
            invalid_actions += 1
    if invalid_actions or bad_sys or bad_roles:
        raise AssertionError(
            f"{label} audit failed: invalid_actions={invalid_actions}, bad_sys={bad_sys}, bad_roles={bad_roles}"
        )
    return {"rows": len(rows), "invalid_actions": 0, "bad_system_prompts": 0, "bad_roles": 0}


def summarize_last_token_audit(
    rows: Sequence[dict[str, Any]],
    stats: Sequence[tuple[int, int, int, int]],
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    """Summarize exact Qwen3 last-assistant token counts & shares across sources."""
    groups: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    overall_max_seq = 0
    truncated = 0
    zero_span = 0
    for r, st in zip(rows, stats, strict=True):
        groups[str(r["source"])].append(st)
        if st[0] > overall_max_seq:
            overall_max_seq = st[0]
        if st[0] > max_seq_len:
            truncated += 1
        if st[3] != 1 or st[1] <= 0:
            zero_span += 1
    if truncated or zero_span:
        raise AssertionError(f"last-assistant token audit failed: truncated={truncated}, zero_span={zero_span}")

    tot_incl = sum(st[1] for st in stats)
    tot_excl = sum(st[2] for st in stats)
    by_src: dict[str, dict[str, Any]] = {}
    for src, items in sorted(groups.items()):
        n = len(items)
        s_incl = sum(x[1] for x in items)
        s_excl = sum(x[2] for x in items)
        by_src[src] = {
            "rows": n,
            "seq_len_mean": round(sum(x[0] for x in items) / n, 2),
            "seq_len_max": max(x[0] for x in items),
            "last_incl_mean": round(s_incl / n, 2),
            "last_incl_total": s_incl,
            "last_incl_share": round(s_incl / max(1, tot_incl), 5),
            "last_excl_mean": round(s_excl / n, 2),
            "last_excl_total": s_excl,
            "last_excl_share": round(s_excl / max(1, tot_excl), 5),
        }

    sb_incl = sum(v["last_incl_total"] for k, v in by_src.items() if k.startswith("spacebench"))
    sb_excl = sum(v["last_excl_total"] for k, v in by_src.items() if k.startswith("spacebench"))
    rp_incl = sum(v["last_incl_total"] for k, v in by_src.items() if k.startswith("replay"))
    rp_excl = sum(v["last_excl_total"] for k, v in by_src.items() if k.startswith("replay"))
    return {
        "train_on_last_assistant_only": True,
        "max_seq_len_limit": max_seq_len,
        "observed_max_seq_len": overall_max_seq,
        "truncated_rows": truncated,
        "zero_span_rows": zero_span,
        "total_unmasked_incl_marker": tot_incl,
        "total_unmasked_content_eos": tot_excl,
        "spacebench_share_incl_marker": round(sb_incl / max(1, tot_incl), 5),
        "spacebench_share_content_eos": round(sb_excl / max(1, tot_excl), 5),
        "replay_share_incl_marker": round(rp_incl / max(1, tot_incl), 5),
        "replay_share_content_eos": round(rp_excl / max(1, tot_excl), 5),
        "by_source": by_src,
    }


def upload_private_dataset(local_dir: Path, *, repo_id: str, path_in_repo: str) -> dict[str, Any]:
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
        commit_message=f"Upload {path_in_repo} (DAgger R1 + uncapped Math CoT replay)",
    )
    expected = {f"{path_in_repo}/{f.name}": f.stat().st_size for f in sorted(local_dir.iterdir()) if f.is_file()}
    remote: dict[str, int] = {}
    for item in api.list_repo_tree(repo_id=repo_id, repo_type="dataset", path_in_repo=path_in_repo, recursive=True):
        if hasattr(item, "size") and item.size is not None:
            remote[item.path] = int(item.size)
    for rel, exp_sz in expected.items():
        if remote.get(rel) != exp_sz:
            raise RuntimeError(f"HF byte mismatch for {rel}: local={exp_sz} remote={remote.get(rel)}")
    return {"repo_id": repo_id, "path_in_repo": path_in_repo, "private": True, "commit_oid": commit.oid, "files": expected}


def build_dagger_r1_dataset(
    *,
    rollout_paths: Sequence[str | Path],
    static_dir: Path,
    output_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    dagger_target: int = DEFAULT_DAGGER_TARGET,
    opening_limit: int | None = None,
    anchor_limit: int | None = None,
    target_replay_share: float = DEFAULT_TARGET_REPLAY_SHARE,
    min_replay_share: float = DEFAULT_MIN_REPLAY_SHARE,
    max_replay_share: float = DEFAULT_MAX_REPLAY_SHARE,
    gsm_token_fraction: float = DEFAULT_GSM8K_TOKEN_FRACTION,
    agreement_keep_prob: float = 0.25,
    max_verify_per_episode: int = 110,
    dead_tail_streak: int = 10,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    split_seed: int = DEFAULT_SPLIT_SEED,
    workers: int = 4,
    encoding_name: str = "ladder16",
    history_turns: int = DEFAULT_HISTORY_TURNS,
    check_eval_displays: bool = True,
) -> dict[str, Any]:
    """Replay on-policy rollouts, strict-dock filter, merge static pools, token-calibrate replay, audit & write."""
    t_start = time.monotonic()
    lib_path = resolve_library_path()
    lib_sha = verify_library_sha256(lib_path)
    tok_path, cfg_path = resolve_qwen3_tokenizer_files(model_id)

    static_meta_path = static_dir / "static_pools_meta.json"
    if not static_meta_path.is_file():
        raise FileNotFoundError(f"static pools not found in {static_dir}; run --prepare_static_pools first")
    static_meta = json.loads(static_meta_path.read_text(encoding="utf-8"))
    val_flights = {(int(t), int(s)) for t, s in static_meta["val_flights"]}

    # 1. Load on-policy rollouts and verify strict non-eval seed isolation BEFORE touching FFI.
    episodes = load_rollout_episodes(rollout_paths)
    dagger_flights = {_extract_tier_seed(ep) for ep in episodes}
    require_non_eval_seeds([seed for _, seed in dagger_flights])
    print(
        f"[dagger-r1] FFI sha256={lib_sha[:16]}... | loaded {len(episodes)} rollouts "
        f"({len(dagger_flights)} unique flights, 0 eval seeds)",
        flush=True,
    )

    # 2. Replay on-policy rollouts in parallel and verify 100% strict-dockability on candidate states.
    t1 = time.monotonic()
    n_workers = max(1, workers)
    shards = [episodes[w::n_workers] for w in range(n_workers)]
    tasks = [
        {
            "worker_id": w,
            "lib_path": lib_path,
            "episodes": shards[w],
            "encoding_name": encoding_name,
            "history_turns": history_turns,
            "split_seed": split_seed,
            "agreement_keep_prob": agreement_keep_prob,
            "max_verify_per_episode": max_verify_per_episode,
            "dead_tail_streak": dead_tail_streak,
        }
        for w in range(n_workers)
        if shards[w]
    ]
    if len(tasks) == 1:
        worker_outs = [_replay_episodes_worker(tasks[0])]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            worker_outs = list(pool.map(_replay_episodes_worker, tasks))

    verified_pool: list[dict[str, Any]] = []
    replay_stats: Counter[str] = Counter()
    for wo in worker_outs:
        verified_pool.extend(wo["rows"])
        replay_stats.update(wo["stats"])
    dagger_rows, dagger_sel_stats = select_targeted_dagger_rows(
        verified_pool, target=dagger_target, split_seed=split_seed
    )
    print(
        f"[dagger-r1] replayed {replay_stats['episodes_replayed']} episodes in {time.monotonic() - t1:.1f}s: "
        f"visited={replay_stats['states_visited']} checked={replay_stats['states_checked']} "
        f"strict_dockable={replay_stats['states_strict_dockable']} "
        f"filtered_unrec={replay_stats['states_unrecoverable_filtered']} -> selected={len(dagger_rows)}",
        flush=True,
    )

    # 3. Load pre-staged static expert pools + val split + replay pools.
    opening_raw = _load_static_jsonl(static_dir / "opening_expert.jsonl")
    anchor_raw = _load_static_jsonl(static_dir / "anchor_expert.jsonl")
    val_raw = _load_static_jsonl(static_dir / "val_400.jsonl")
    gsm_pool = _load_static_jsonl(static_dir / "replay_gsm8k_train.jsonl")
    uc_pool = _load_static_jsonl(static_dir / "replay_ultrachat_train.jsonl")

    if opening_limit is not None:
        opening_raw = opening_raw[:opening_limit]
    if anchor_limit is not None:
        anchor_raw = anchor_raw[:anchor_limit]

    opening_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in opening_raw]
    opening_stats = [(int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1) for r in opening_raw]
    anchor_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in anchor_raw]
    anchor_stats = [(int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1) for r in anchor_raw]
    val_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in val_raw]
    val_stats = [(int(r["_tok_seq"]), int(r["_tok_incl"]), int(r["_tok_excl"]), 1) for r in val_raw]

    # 4. Verify SpaceBench grammar & tokenize DAgger rows with exact Qwen3 last-assistant masking.
    dagger_tok_stats = tokenize_last_assistant_parallel(
        dagger_rows, tok_path=tok_path, cfg_path=cfg_path, workers=workers
    )
    # Filter any accidental > max_seq_len row (should be 0).
    clean_dagger_rows, clean_dagger_stats = [], []
    for r, st in zip(dagger_rows, dagger_tok_stats, strict=True):
        if st[0] <= max_seq_len and st[3] == 1 and st[1] > 0:
            clean_dagger_rows.append(r)
            clean_dagger_stats.append(st)

    sb_train_rows = clean_dagger_rows + opening_rows + anchor_rows
    sb_train_stats = clean_dagger_stats + opening_stats + anchor_stats
    sb_train_verify = _verify_spacebench_single_label(sb_train_rows, label="train_spacebench")
    sb_val_verify = _verify_spacebench_single_label(val_rows, label="val_spacebench")

    sb_incl_total = sum(st[1] for st in sb_train_stats)
    sb_excl_total = sum(st[2] for st in sb_train_stats)

    # 5. Calibrate uncapped GSM8K-train CoT + UltraChat replay to exact 60-70% SB / 30-40% replay tokens!
    replay_rows, replay_stats_tok, replay_cal = calibrate_math_chat_replay(
        gsm_pool=gsm_pool,
        uc_pool=uc_pool,
        spacebench_incl_total=sb_incl_total,
        spacebench_excl_total=sb_excl_total,
        target_replay_share=target_replay_share,
        min_replay_share=min_replay_share,
        max_replay_share=max_replay_share,
        gsm_token_fraction=gsm_token_fraction,
        split_seed=split_seed,
    )
    print(
        f"[dagger-r1] calibrated replay: GSM8K={replay_cal['gsm8k_rows']} + UltraChat={replay_cal['ultrachat_rows']} "
        f"| SpaceBench={replay_cal['spacebench_share_incl_marker']:.2%} / "
        f"Replay={replay_cal['replay_share_incl_marker']:.2%} (incl_marker), "
        f"SB={replay_cal['spacebench_share_content_eos']:.2%} / "
        f"Replay={replay_cal['replay_share_content_eos']:.2%} (content+eos)",
        flush=True,
    )

    # 6. Combine, shuffle deterministically, run full token + contamination audits, and write JSONLs.
    paired = list(zip(sb_train_rows + replay_rows, sb_train_stats + replay_stats_tok, strict=True))
    rng_shuf = random.Random(f"{split_seed}:dagger_final_shuffle")
    rng_shuf.shuffle(paired)
    train_rows = [p[0] for p in paired]
    train_tok_stats = [p[1] for p in paired]

    train_token_audit = summarize_last_token_audit(train_rows, train_tok_stats, max_seq_len=max_seq_len)
    val_token_audit = summarize_last_token_audit(val_rows, val_stats, max_seq_len=max_seq_len)

    train_flights = {(int(r["tier"]), int(r["seed"])) for r in sb_train_rows if r["tier"] is not None}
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
        encoding_name=encoding_name,
    )
    print(f"[dagger-r1] contamination audit PASSED: {json.dumps(contamination)}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    test_path = output_dir / "test.jsonl"
    meta_path = output_dir / "dataset_meta.json"

    with open(train_path, "w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    with open(test_path, "w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")

    meta: dict[str, Any] = {
        "dataset_name": "dagger_r1_v2",
        "model_tokenizer": model_id,
        "ffi_library_sha256": lib_sha,
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "encoding": encoding_name,
        "teacher": "rule4",
        "history_turns": history_turns,
        "train_on_last_assistant_only_target": True,
        "split_seed": split_seed,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_dagger_rows": len(clean_dagger_rows),
        "train_opening_expert_rows": len(opening_rows),
        "train_anchor_expert_rows": len(anchor_rows),
        "train_replay_rows": len(replay_rows),
        "dagger_replay_stats": dict(sorted(replay_stats.items())),
        "dagger_selection_stats": dagger_sel_stats,
        "replay_calibration": replay_cal,
        "gsm8k_train_vs_test_overlap": static_meta["gsm8k_train_vs_test_overlap"],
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


def run_self_test(*, static_dir: Path, workers: int) -> None:
    """Unit-test DAgger replay, strict-dock filtering, weighting, and 60-70% / 30-40% token calibration."""
    import tempfile

    lib = ffi.load_library(resolve_library_path())
    enc = encoding_code("ladder16")
    t_kind, t_param = teacher_code("rule4")  # type: ignore[misc]

    # Create 6 realistic mock rollout episodes on fresh DAGGER_SEEDS (40000..40005, Tiers 1-6)
    # with turn 1-2 divergence, a rejected parse error turn, and mixed agreement/disagreement turns.
    mock_episodes: list[dict[str, Any]] = []
    for idx, tier in enumerate(TIERS):
        seed = 40000 + idx
        f = ffi.Flight(tier, seed, teacher=True, lib=lib)
        turn_log: list[dict[str, Any]] = []
        try:
            for t in range(35):
                t_act = f.teacher_action(t_kind, t_param, enc)
                if t == 1:
                    # Simulate turn-1 divergence like v2_100
                    s_act = "coast 110"
                elif t == 5:
                    # Simulate one rejected syntax error turn
                    turn_log.append(
                        {
                            "step_index": len(turn_log),
                            "raw_text": "fire 1:7 9:5 coast 183",
                            "accepted": False,
                            "status": "parse_error",
                            "error_message": "invalid pulse ticks",
                        }
                    )
                    s_act = t_act
                elif t % 3 == 0:
                    s_act = "coast 39"
                else:
                    s_act = t_act
                step = f.step(s_act, encoding=enc)
                turn_log.append(
                    {
                        "step_index": len(turn_log),
                        "raw_text": s_act,
                        "accepted": True,
                        "status": "ok",
                        "error_message": None,
                    }
                )
                if step.outcome != 0:
                    break
            m = f.metrics()
            mock_episodes.append(
                {
                    "type": "episode",
                    "id": f"t{tier}_s{seed}",
                    "info": {
                        "tier": tier,
                        "seed": seed,
                        "encoding": "ladder16",
                        "strict_success": bool(m.strict_success),
                        "outcome": int(m.outcome),
                        "turns_taken": int(m.turns_taken),
                        "turn_log": turn_log,
                    },
                }
            )
        finally:
            f.close()

    with tempfile.TemporaryDirectory(prefix="dagger_r1_selftest_") as tmp:
        tmp_p = Path(tmp)
        rollout_file = tmp_p / "mock_rollouts.jsonl"
        with open(rollout_file, "w", encoding="utf-8") as fh:
            for ep in mock_episodes:
                fh.write(json.dumps(ep) + "\n")
        out_dir = tmp_p / "out"
        meta = build_dagger_r1_dataset(
            rollout_paths=[rollout_file],
            static_dir=static_dir,
            output_dir=out_dir,
            dagger_target=120,
            opening_limit=60,
            anchor_limit=60,
            workers=workers,
            check_eval_displays=False,
        )
        assert meta["train_dagger_rows"] > 50, meta["train_dagger_rows"]
        assert meta["contamination_audit"]["passed"] is True
        assert meta["gsm8k_train_vs_test_overlap"] == 0
        assert meta["train_token_audit"]["truncated_rows"] == 0
        assert 0.60 <= meta["train_token_audit"]["spacebench_share_incl_marker"] <= 0.70
        assert 0.30 <= meta["train_token_audit"]["replay_share_incl_marker"] <= 0.40
        assert 0.60 <= meta["train_token_audit"]["spacebench_share_content_eos"] <= 0.70
        assert 0.30 <= meta["train_token_audit"]["replay_share_content_eos"] <= 0.40
        assert meta["spacebench_train_verification"]["invalid_actions"] == 0

        # Negative test: verify DEV/TEST/JUDGE seeds are strictly refused.
        bad_file = tmp_p / "bad_dev_rollout.jsonl"
        bad_ep = {**mock_episodes[0], "id": "t1_s2000", "info": {**mock_episodes[0]["info"], "seed": 2000}}
        bad_file.write_text(json.dumps(bad_ep) + "\n", encoding="utf-8")
        try:
            build_dagger_r1_dataset(
                rollout_paths=[bad_file],
                static_dir=static_dir,
                output_dir=tmp_p / "bad_out",
                dagger_target=10,
                workers=1,
                check_eval_displays=False,
            )
            raise AssertionError("expected ValueError for DEV_SEEDS rollout")
        except ValueError as exc:
            assert "held-out eval seed" in str(exc)

        print("[dagger-r1 self-test] PASSED (incl. DEV_SEEDS refusal):", json.dumps(meta["train_token_audit"], indent=2))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build & audit Targeted On-Policy DAgger Round 1 dataset.")
    p.add_argument("--prepare_static_pools", action="store_true", help="Pre-build static expert & replay pools.")
    p.add_argument("--self_test", action="store_true", help="Run end-to-end unit test on mock DAGGER_SEEDS rollouts.")
    p.add_argument("--expert_jsonl", default=DEFAULT_EXPERT_JSONL)
    p.add_argument("--static_dir", default=DEFAULT_STATIC_POOLS_DIR)
    p.add_argument("--rollout_paths", nargs="+", default=[DEFAULT_ROLLOUTS_DIR])
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    p.add_argument("--dagger_target", type=int, default=DEFAULT_DAGGER_TARGET)
    p.add_argument("--opening_target", type=int, default=DEFAULT_OPENING_TARGET)
    p.add_argument("--anchor_target", type=int, default=DEFAULT_ANCHOR_TARGET)
    p.add_argument("--val_target", type=int, default=DEFAULT_VAL_TARGET)
    p.add_argument("--target_replay_share", type=float, default=DEFAULT_TARGET_REPLAY_SHARE)
    p.add_argument("--min_replay_share", type=float, default=DEFAULT_MIN_REPLAY_SHARE)
    p.add_argument("--max_replay_share", type=float, default=DEFAULT_MAX_REPLAY_SHARE)
    p.add_argument("--gsm_token_fraction", type=float, default=DEFAULT_GSM8K_TOKEN_FRACTION)
    p.add_argument("--agreement_keep_prob", type=float, default=0.25)
    p.add_argument("--max_verify_per_episode", type=int, default=110)
    p.add_argument("--dead_tail_streak", type=int, default=10)
    p.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip_eval_display_check", action="store_true")
    p.add_argument("--upload_repo", default=None, help="Optional private HF dataset repo to upload & byte-verify.")
    p.add_argument("--upload_subdir", default="dagger_r1_v2")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.prepare_static_pools:
        meta = build_static_pools(
            expert_jsonl=Path(args.expert_jsonl),
            static_dir=Path(args.static_dir),
            model_id=args.model_id,
            opening_target=args.opening_target,
            anchor_target=args.anchor_target,
            val_target=args.val_target,
            max_seq_len=args.max_seq_len,
            split_seed=args.split_seed,
            workers=args.workers,
        )
        print(json.dumps(meta, indent=2))
        return 0
    if args.self_test:
        run_self_test(static_dir=Path(args.static_dir), workers=args.workers)
        return 0

    meta = build_dagger_r1_dataset(
        rollout_paths=args.rollout_paths,
        static_dir=Path(args.static_dir),
        output_dir=Path(args.output_dir),
        model_id=args.model_id,
        dagger_target=args.dagger_target,
        target_replay_share=args.target_replay_share,
        min_replay_share=args.min_replay_share,
        max_replay_share=args.max_replay_share,
        gsm_token_fraction=args.gsm_token_fraction,
        agreement_keep_prob=args.agreement_keep_prob,
        max_verify_per_episode=args.max_verify_per_episode,
        dead_tail_streak=args.dead_tail_streak,
        max_seq_len=args.max_seq_len,
        split_seed=args.split_seed,
        workers=args.workers,
        check_eval_displays=not args.skip_eval_display_check,
    )
    if args.upload_repo:
        meta["hf_upload"] = upload_private_dataset(
            Path(args.output_dir), repo_id=args.upload_repo, path_in_repo=args.upload_subdir
        )
        (Path(args.output_dir) / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
