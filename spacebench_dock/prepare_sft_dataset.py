"""Deterministic SFT dataset subsampler, flight-level splitter, replay mixer and contamination auditor.

Reads stride-1 JSONL trajectory files written by ``generate_sft_data.py`` and emits ``train.jsonl``,
``test.jsonl`` (flight-level stratified holdout) and ``dataset_meta.json``. Stdlib-only on CPU hosts;
``--materialize_arrow`` uses ``datasets`` inside the Halo image to write a local ``DatasetDict``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from spacebench_dock import ffi
from spacebench_dock.window import (
    DEV_SEEDS,
    SYSTEM_INSTRUCTION_SHA256,
    TEST_SEEDS,
    TIERS,
    encoding_code,
    require_non_eval_seeds,
    resolve_library_path,
)

DEFAULT_KEEP_INITIAL_TURNS = 4
DEFAULT_VAL_FRACTION = 0.02
DEFAULT_SPLIT_SEED = 42
MINHASH_PERMS = 64
MINHASH_SAMPLE_LIMIT = 500
MINHASH_WARN_JACCARD = 0.90
_PRIME64 = (1 << 61) - 1
_WORD_RE = re.compile(r"[A-Za-z0-9_:.-]+")


def flight_phase(tier: int, seed: int, stride: int, split_seed: int) -> int:
    """Return a deterministic per-flight stride phase in ``[0, stride)``."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    digest = hashlib.sha256(f"{split_seed}:{tier}:{seed}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % stride


def keep_turn(turn: int, *, stride: int, phase: int, keep_initial_turns: int) -> bool:
    """Return True when ``turn`` is kept: always for ``turn <= keep_initial_turns`` or at ``(turn - phase) % stride == 0``."""
    if turn <= keep_initial_turns:
        return True
    return (turn - phase) % stride == 0


def split_flights_by_tier(
    flights: Iterable[tuple[int, int]], *, val_fraction: float, split_seed: int
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Stratify flights by tier into disjoint ``(train_flights, val_flights)`` sets."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0.0, 1.0), got {val_fraction}")
    by_tier: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for tier, seed in sorted(set(flights)):
        by_tier[tier].append((tier, seed))

    train_set: set[tuple[int, int]] = set()
    val_set: set[tuple[int, int]] = set()
    for tier in sorted(by_tier):
        tier_flights = list(by_tier[tier])
        rng = random.Random(f"{split_seed}:tier:{tier}")
        rng.shuffle(tier_flights)
        if val_fraction == 0.0 or len(tier_flights) < 2:
            n_val = 0
        else:
            n_val = max(1, min(len(tier_flights) - 1, round(len(tier_flights) * val_fraction)))
        val_set.update(tier_flights[:n_val])
        train_set.update(tier_flights[n_val:])
    return train_set, val_set


def _shingles(text: str, k: int = 5) -> set[int]:
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        return {int.from_bytes(hashlib.blake2b(" ".join(tokens).encode(), digest_size=8).digest(), "big") % _PRIME64}
    out: set[int] = set()
    for i in range(len(tokens) - k + 1):
        gram = " ".join(tokens[i : i + k]).encode()
        out.add(int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "big") % _PRIME64)
    return out


def _minhash_coeffs(num_perms: int = MINHASH_PERMS) -> list[tuple[int, int]]:
    rng = random.Random(0x5BACE_D0C4)
    return [(rng.randrange(1, _PRIME64 - 1), rng.randrange(0, _PRIME64 - 1)) for _ in range(num_perms)]


def _minhash_signature(shingles: set[int], coeffs: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    if not shingles:
        return tuple(0 for _ in coeffs)
    return tuple(min((a * h + b) % _PRIME64 for h in shingles) for a, b in coeffs)


def _sig_jaccard(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    return sum(1 for x, y in zip(left, right, strict=True) if x == y) / len(left)


def _last_user_text(messages: Sequence[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _conversation_hash(messages: Sequence[dict[str, Any]]) -> str:
    payload = json.dumps(messages, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _eval_initial_displays(encoding_name: str = "ladder16", sample_seeds: int = 10) -> set[str]:
    """Collect initial simulator displays from held-out DEV and TEST seeds for contamination checks."""
    lib = ffi.load_library(resolve_library_path())
    enc = encoding_code(encoding_name)
    displays: set[str] = set()
    held_out = list(DEV_SEEDS)[:sample_seeds] + list(TEST_SEEDS)[:sample_seeds]
    for tier in TIERS:
        for seed in held_out:
            flight = ffi.Flight(tier, seed, teacher=False, lib=lib)
            try:
                displays.add(flight.display().strip())
            finally:
                flight.close()
    return displays


def audit_contamination(
    *,
    train_flights: set[tuple[int, int]],
    val_flights: set[tuple[int, int]],
    train_rows: Sequence[dict[str, Any]],
    val_rows: Sequence[dict[str, Any]],
    check_eval_displays: bool = False,
    encoding_name: str = "ladder16",
) -> dict[str, Any]:
    """Verify train/val flight disjointness, non-eval seeds, exact-window non-overlap and MinHash similarity."""
    all_seeds = [seed for _, seed in (train_flights | val_flights)]
    require_non_eval_seeds(all_seeds)

    flight_overlap = sorted(train_flights & val_flights)
    sb_train = [r for r in train_rows if r.get("source", "spacebench") == "spacebench"]
    train_hashes = {_conversation_hash(r["messages"]) for r in sb_train}
    val_hashes = {_conversation_hash(r["messages"]) for r in val_rows}
    exact_overlap = len(train_hashes & val_hashes)

    eval_display_overlap = 0
    if check_eval_displays:
        eval_displays = _eval_initial_displays(encoding_name=encoding_name)
        for row in sb_train:
            if _last_user_text(row["messages"]).strip() in eval_displays:
                eval_display_overlap += 1

    # MinHash near-duplicate scan on a deterministic sample of user observations across train vs val.
    coeffs = _minhash_coeffs()
    rng = random.Random(42)
    train_sample = sb_train if len(sb_train) <= MINHASH_SAMPLE_LIMIT else rng.sample(sb_train, MINHASH_SAMPLE_LIMIT)
    val_sample = list(val_rows) if len(val_rows) <= MINHASH_SAMPLE_LIMIT else rng.sample(list(val_rows), MINHASH_SAMPLE_LIMIT)
    train_sigs = [_minhash_signature(_shingles(_last_user_text(r["messages"])), coeffs) for r in train_sample]
    val_sigs = [_minhash_signature(_shingles(_last_user_text(r["messages"])), coeffs) for r in val_sample]
    max_jaccard = 0.0
    near_dups = 0
    for vs in val_sigs:
        best = max((_sig_jaccard(vs, ts) for ts in train_sigs), default=0.0)
        if best > max_jaccard:
            max_jaccard = best
        if best >= MINHASH_WARN_JACCARD:
            near_dups += 1

    passed = (len(flight_overlap) == 0) and (exact_overlap == 0) and (eval_display_overlap == 0)
    report = {
        "passed": passed,
        "flight_overlap_count": len(flight_overlap),
        "exact_conversation_overlap": exact_overlap,
        "eval_initial_display_overlap": eval_display_overlap,
        "minhash_train_sample": len(train_sigs),
        "minhash_val_sample": len(val_sigs),
        "minhash_max_jaccard": round(max_jaccard, 4),
        "minhash_near_duplicates_ge_090": near_dups,
    }
    if not passed:
        raise ValueError(f"contamination audit failed: {json.dumps(report)}")
    return report


def _load_replay_rows(path: Path, count: int, split_seed: int) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    raw_rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"replay row in {path} is missing a non-empty 'messages' list")
            raw_rows.append({"messages": messages, "tier": None, "seed": None, "turn": None, "source": "replay"})
    if not raw_rows:
        raise ValueError(f"replay file {path} contains no rows")
    rng = random.Random(f"{split_seed}:replay")
    rng.shuffle(raw_rows)
    if count <= len(raw_rows):
        return raw_rows[:count]
    # Cycle deterministically if requested replay count exceeds source rows.
    out: list[dict[str, Any]] = []
    while len(out) < count:
        out.extend(raw_rows[: count - len(out)])
    return out


def prepare_dataset(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    stride: int = 1,
    keep_initial_turns: int = DEFAULT_KEEP_INITIAL_TURNS,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    replay_jsonl: str | Path | None = None,
    replay_ratio: float = 0.0,
    max_val_rows: int | None = None,
    max_train_spacebench_rows: int | None = None,
    check_eval_displays: bool = False,
) -> dict[str, Any]:
    """Subsample, flight-split, optionally mix replay, audit, and write ``train.jsonl``/``test.jsonl``/``dataset_meta.json``."""
    if not 0.0 <= replay_ratio < 1.0:
        raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")
    if replay_ratio > 0.0 and replay_jsonl is None:
        raise ValueError("--replay_jsonl is required when --replay_ratio > 0")

    input_paths = [Path(p) for p in inputs]
    if not input_paths:
        raise ValueError("at least one input JSONL file is required")

    # Pass 1: discover unique flights and check held-out seed isolation before keeping anything.
    flights: set[tuple[int, int]] = set()
    encodings: set[str] = set()
    teachers: set[str] = set()
    total_input_rows = 0
    for path in input_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                total_input_rows += 1
                flights.add((int(row["tier"]), int(row["seed"])))
                if row.get("encoding"):
                    encodings.add(str(row["encoding"]))
                if row.get("teacher"):
                    teachers.add(str(row["teacher"]))

    require_non_eval_seeds([seed for _, seed in flights])
    train_flights, val_flights = split_flights_by_tier(flights, val_fraction=val_fraction, split_seed=split_seed)
    phases = {fl: flight_phase(fl[0], fl[1], stride, split_seed) for fl in flights}

    # Pass 2: subsample rows deterministically into flight-disjoint train and val lists.
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    tier_train_counts: dict[str, int] = defaultdict(int)
    tier_val_counts: dict[str, int] = defaultdict(int)

    for path in input_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                tier = int(row["tier"])
                seed = int(row["seed"])
                turn = int(row["turn"])
                key = (tier, seed)
                if not keep_turn(turn, stride=stride, phase=phases[key], keep_initial_turns=keep_initial_turns):
                    continue
                out_row = {
                    "messages": row["messages"],
                    "tier": tier,
                    "seed": seed,
                    "turn": turn,
                    "source": "spacebench",
                }
                if key in val_flights:
                    val_rows.append(out_row)
                    tier_val_counts[f"tier{tier}"] += 1
                else:
                    train_rows.append(out_row)
                    tier_train_counts[f"tier{tier}"] += 1

    if max_train_spacebench_rows is not None:
        if max_train_spacebench_rows <= 0:
            raise ValueError(f"max_train_spacebench_rows must be > 0, got {max_train_spacebench_rows}")
        if len(train_rows) < max_train_spacebench_rows:
            raise ValueError(
                f"max_train_spacebench_rows={max_train_spacebench_rows} exceeds available subsampled rows ({len(train_rows)})"
            )
        if len(train_rows) > max_train_spacebench_rows:
            init_rows = [r for r in train_rows if int(r["turn"]) <= keep_initial_turns]
            later_rows = [r for r in train_rows if int(r["turn"]) > keep_initial_turns]
            cap_rng = random.Random(f"{split_seed}:train_cap")
            if len(init_rows) >= max_train_spacebench_rows:
                cap_rng.shuffle(init_rows)
                train_rows = init_rows[:max_train_spacebench_rows]
            else:
                cap_rng.shuffle(later_rows)
                train_rows = init_rows + later_rows[: max_train_spacebench_rows - len(init_rows)]
            tier_train_counts = defaultdict(int)
            for row in train_rows:
                tier_train_counts[f"tier{row['tier']}"] += 1

    sb_train_count = len(train_rows)
    replay_count = 0
    if replay_ratio > 0.0 and replay_jsonl is not None:
        replay_count = round(sb_train_count * replay_ratio / (1.0 - replay_ratio))
        train_rows.extend(_load_replay_rows(Path(replay_jsonl), replay_count, split_seed))

    rng = random.Random(f"{split_seed}:shuffle")
    rng.shuffle(train_rows)
    if max_val_rows is not None and len(val_rows) > max_val_rows:
        val_rng = random.Random(f"{split_seed}:val_cap")
        val_rng.shuffle(val_rows)
        val_rows = val_rows[:max_val_rows]
        tier_val_counts = defaultdict(int)
        for row in val_rows:
            tier_val_counts[f"tier{row['tier']}"] += 1

    enc_name = next(iter(encodings)) if len(encodings) == 1 else "ladder16"
    audit = audit_contamination(
        train_flights=train_flights,
        val_flights=val_flights,
        train_rows=train_rows,
        val_rows=val_rows,
        check_eval_displays=check_eval_displays,
        encoding_name=enc_name,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    with open(train_path, "w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    test_path: Path | None = None
    if val_rows:
        test_path = out_dir / "test.jsonl"
        with open(test_path, "w", encoding="utf-8") as fh:
            for row in val_rows:
                fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    meta: dict[str, Any] = {
        "inputs": [str(p) for p in input_paths],
        "output_dir": str(out_dir),
        "teachers": sorted(teachers),
        "encodings": sorted(encodings),
        "system_instruction_sha256": SYSTEM_INSTRUCTION_SHA256,
        "stride": stride,
        "keep_initial_turns": keep_initial_turns,
        "val_fraction": val_fraction,
        "max_train_spacebench_rows": max_train_spacebench_rows,
        "split_seed": split_seed,
        "replay_jsonl": str(replay_jsonl) if replay_jsonl is not None else None,
        "replay_ratio": replay_ratio,
        "total_input_rows": total_input_rows,
        "total_flights": len(flights),
        "train_flights": len(train_flights),
        "val_flights": len(val_flights),
        "train_spacebench_rows": sb_train_count,
        "train_replay_rows": replay_count,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_rows_by_tier": dict(sorted(tier_train_counts.items())),
        "val_rows_by_tier": dict(sorted(tier_val_counts.items())),
        "audit": audit,
    }
    meta_path = out_dir / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def materialize_dataset_dict(data_dir: str | Path, arrow_dir: str | Path) -> list[str]:
    """Convert ``train.jsonl`` (and optional ``test.jsonl``) in ``data_dir`` into an Arrow ``DatasetDict`` for Halo."""
    ds_mod = importlib.import_module("datasets")
    src = Path(data_dir)
    data_files: dict[str, str] = {}
    train_file = src / "train.jsonl"
    if not train_file.is_file():
        raise FileNotFoundError(f"expected train.jsonl under {src}")
    data_files["train"] = str(train_file)
    test_file = src / "test.jsonl"
    if test_file.is_file() and test_file.stat().st_size > 0:
        data_files["test"] = str(test_file)
    ds = ds_mod.load_dataset("json", data_files=data_files)
    # Keep only the messages column so SpaceBench rows and replay rows share one uniform Arrow schema.
    keep_cols = ["messages"]
    for split_name in list(ds.keys()):
        drop_cols = [c for c in ds[split_name].column_names if c not in keep_cols]
        if drop_cols:
            ds[split_name] = ds[split_name].remove_columns(drop_cols)
    out = Path(arrow_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out))
    return sorted(ds.keys())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Subsample, flight-split, mix replay, and audit SpaceBench SFT data.")
    parser.add_argument("--input", nargs="+", default=None, help="Stride-1 JSONL input file(s) from generate_sft_data.")
    parser.add_argument("--output_dir", required=True, help="Output directory for train.jsonl, test.jsonl, dataset_meta.json.")
    parser.add_argument("--stride", type=int, default=1, help="Subsampling stride with per-flight phase offset.")
    parser.add_argument(
        "--keep_initial_turns",
        type=int,
        default=DEFAULT_KEEP_INITIAL_TURNS,
        help="Always keep turns 0..K inclusive to preserve short-history windows (default 4).",
    )
    parser.add_argument("--val_fraction", type=float, default=DEFAULT_VAL_FRACTION, help="Flight-level val fraction.")
    parser.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED, help="Deterministic split/phase/shuffle seed.")
    parser.add_argument("--replay_jsonl", default=None, help="Optional general-capability JSONL with 'messages' field.")
    parser.add_argument("--replay_ratio", type=float, default=0.0, help="Fraction of final train rows from replay.")
    parser.add_argument("--max_val_rows", type=int, default=None, help="Optional cap on held-out val rows (e.g. 400).")
    parser.add_argument(
        "--max_train_spacebench_rows",
        type=int,
        default=None,
        help="Optional exact SpaceBench train row target (preserves turns 0..K first, then deterministic sample).",
    )
    parser.add_argument("--check_eval_displays", action="store_true", help="Check train observations against DEV/TEST displays.")
    parser.add_argument(
        "--materialize_arrow",
        default=None,
        help="Convert train.jsonl (+ optional test.jsonl) in --output_dir into a Halo Arrow DatasetDict at this path.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.materialize_arrow is not None and not args.input:
        splits = materialize_dataset_dict(args.output_dir, args.materialize_arrow)
        print(json.dumps({"arrow_dir": args.materialize_arrow, "splits": splits}))
        return 0
    if not args.input:
        raise SystemExit("--input is required unless running --materialize_arrow on an existing --output_dir")
    meta = prepare_dataset(
        args.input,
        args.output_dir,
        stride=args.stride,
        keep_initial_turns=args.keep_initial_turns,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        replay_jsonl=args.replay_jsonl,
        replay_ratio=args.replay_ratio,
        max_val_rows=args.max_val_rows,
        max_train_spacebench_rows=args.max_train_spacebench_rows,
        check_eval_displays=args.check_eval_displays,
    )
    if args.materialize_arrow is not None:
        meta["arrow_splits"] = materialize_dataset_dict(args.output_dir, args.materialize_arrow)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
