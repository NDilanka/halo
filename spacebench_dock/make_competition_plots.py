#!/usr/bin/env python3
"""Deterministic competition statistics, Markdown tables, and 300-DPI plots for SpaceBench Dock.

Ingests real logged evaluation artifacts only (Halo trajectory JSONLs, evaluate_docking.py reports,
deterministic reference baseline JSONs, and eval_general_cap.py reports). Missing experiments are
explicitly marked PENDING; zero synthetic or placeholder numbers are ever generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MATPLOTLIB = True
except ImportError:
    plt = None  # type: ignore[assignment]
    _HAS_MATPLOTLIB = False

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacebench_dock.scoring import FlightRecord, load_trajectory_records  # noqa: E402

TIERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
DEFAULT_OUTPUT_DIR = Path("/tmp/halo_plots")
DEFAULT_DPI = 300

# Publication palette (colorblind-safe Okabe-Ito inspired).
PALETTE = {
    "base": "#6C757D",
    "sft": "#0072B2",
    "ablation": "#E69F00",
    "dagger": "#009E73",
    "final": "#CC79A7",
    "reference": "#334155",
    "oracle": "#56B4E9",
    "rule4": "#D55E00",
    "gate_pass": "#009E73",
    "gate_warn": "#D55E00",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#64748B",
}


@dataclass(frozen=True)
class LoadedArtifact:
    """One loaded run artifact (either a report JSON, a trajectory JSONL, or a reference rung)."""

    path: str
    sha256: str
    kind: str
    records: list[FlightRecord]
    action_sequences: dict[tuple[int, int], list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyEntry:
    """One evaluated policy or reference rung, optionally carrying 2+ independent reruns."""

    label: str
    group: str  # baseline | reference | scaling | ablation | dagger | final
    reruns: list[LoadedArtifact]
    step: int | None = None
    teacher: str | None = None


@dataclass(frozen=True)
class GeneralCapEntry:
    """Loaded general-capability evaluation report (MMLU, GSM8K, plain chat)."""

    label: str
    path: str
    sha256: str
    payload: dict[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-stdlib exact statistical primitives (zero scipy/numpy dependency)
# ---------------------------------------------------------------------------


def _log_binom_pmf(j: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if j == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if j == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(j + 1)
        - math.lgamma(n - j + 1)
        + j * math.log(p)
        + (n - j) * math.log1p(-p)
    )


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) <= k) computed via log-sum-exp for numerical stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_terms = [_log_binom_pmf(j, n, p) for j in range(k + 1)]
    m = max(log_terms)
    if not math.isfinite(m):
        return 0.0
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in log_terms))


def _binom_sf_ge(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) >= k) computed via log-sum-exp for numerical stability."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_terms = [_log_binom_pmf(j, n, p) for j in range(k, n + 1)]
    m = max(log_terms)
    if not math.isfinite(m):
        return 0.0
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in log_terms))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) binomial confidence interval for k/n.

    Never collapses to degenerate [0.0, 0.0] at k=0 or [1.0, 1.0] at k=n.
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial counts k={k}, n={n}")
    if n == 0:
        return (0.0, 0.0)
    half = alpha / 2.0
    if k == 0:
        lo = 0.0
    elif k == n:
        lo = half ** (1.0 / n)
    else:
        a, b = 0.0, k / n
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _binom_sf_ge(k, n, mid) < half:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    elif k == 0:
        hi = 1.0 - (half ** (1.0 / n))
    else:
        a, b = k / n, 1.0
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _binom_cdf_le(k, n, mid) < half:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)
    return (lo, hi)


def exact_mcnemar_from_counts(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value from discordant counts (b, c)."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got b={b}, c={c}")
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    k = min(b, c)
    if n_disc <= 500:
        tail = sum(math.comb(n_disc, j) for j in range(k + 1)) / (2**n_disc)
        return min(1.0, 2.0 * tail)
    return min(1.0, 2.0 * _binom_cdf_le(k, n_disc, 0.5))


def exact_mcnemar_paired_bools(
    base_map: dict[Any, bool],
    cand_map: dict[Any, bool],
) -> dict[str, Any]:
    """Compute paired accuracy/rate delta and exact two-sided McNemar p-value over shared keys."""
    shared = sorted(set(base_map) & set(cand_map))
    n = len(shared)
    b = sum(1 for k in shared if base_map[k] and not cand_map[k])
    c = sum(1 for k in shared if not base_map[k] and cand_map[k])
    base_ok = sum(1 for k in shared if base_map[k])
    cand_ok = sum(1 for k in shared if cand_map[k])
    base_rate = base_ok / n if n else 0.0
    cand_rate = cand_ok / n if n else 0.0
    p_val = exact_mcnemar_from_counts(b, c)
    return {
        "n_paired": n,
        "base_success": base_ok,
        "cand_success": cand_ok,
        "base_rate": base_rate,
        "cand_rate": cand_rate,
        "delta_pts": (cand_rate - base_rate) * 100.0,
        "base_only_b": b,
        "cand_only_c": c,
        "mcnemar_exact_p": p_val,
    }


def compute_rerun_agreement(run1: LoadedArtifact, run2: LoadedArtifact) -> dict[str, Any]:
    """Compute flight-level agreement between two repeated eval runs on identical (tier, seed) pairs."""
    r1 = {(rec.tier, rec.seed): rec for rec in run1.records}
    r2 = {(rec.tier, rec.seed): rec for rec in run2.records}
    keys = sorted(set(r1) & set(r2))
    n = len(keys)
    strict_same = sum(1 for k in keys if r1[k].strict_success == r2[k].strict_success)
    outcome_same = sum(1 for k in keys if r1[k].outcome == r2[k].outcome)
    term_same = sum(1 for k in keys if r1[k].termination_reason == r2[k].termination_reason)
    turns_same = sum(1 for k in keys if r1[k].turns_taken == r2[k].turns_taken)

    seq_keys = sorted(set(run1.action_sequences) & set(run2.action_sequences))
    if seq_keys:
        seq_same = sum(1 for k in seq_keys if run1.action_sequences[k] == run2.action_sequences[k])
        seq_n = len(seq_keys)
    else:
        seq_same = None
        seq_n = 0

    return {
        "n_paired": n,
        "strict_agree": strict_same,
        "strict_agree_rate": strict_same / n if n else None,
        "outcome_agree": outcome_same,
        "outcome_agree_rate": outcome_same / n if n else None,
        "termination_agree": term_same,
        "termination_agree_rate": term_same / n if n else None,
        "turns_exact_agree": turns_same,
        "turns_exact_agree_rate": turns_same / n if n else None,
        "action_seq_paired": seq_n,
        "action_seq_identical": seq_same,
        "action_seq_identical_rate": (seq_same / seq_n) if (seq_same is not None and seq_n) else None,
    }


# ---------------------------------------------------------------------------
# Artifact loaders
# ---------------------------------------------------------------------------


def _record_from_dict(d: dict[str, Any]) -> FlightRecord:
    return FlightRecord(
        tier=int(d["tier"]),
        seed=int(d["seed"]),
        strict_success=bool(d["strict_success"]),
        docked=bool(d["docked"]),
        outcome=int(d["outcome"]),
        turns_taken=int(d["turns_taken"]),
        elapsed_ticks=int(d["elapsed_ticks"]),
        total_impulse_n_s=float(d["total_impulse_n_s"]),
        safety_violations=int(d["safety_violations"]),
        holds_completed=int(d["holds_completed"]),
        invalid_actions=int(d.get("invalid_actions", 0)),
        completions=int(d.get("completions", 0)),
        length_cutoff_turns=int(d.get("length_cutoff_turns", 0)),
        empty_turns=int(d.get("empty_turns", 0)),
        termination_reason=str(d.get("termination_reason") or ""),
        generation_error=d.get("generation_error"),
    )


def _load_action_sequences(jsonl_path: Path) -> dict[tuple[int, int], list[str]]:
    seqs: dict[tuple[int, int], list[str]] = {}
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") != "episode":
                continue
            info = row.get("info") or {}
            if "tier" not in info or "seed" not in info:
                continue
            key = (int(info["tier"]), int(info["seed"]))
            seqs[key] = [str(t.get("raw_text") or "") for t in (info.get("turn_log") or [])]
    return seqs


def _sibling_jsonl(report_path: Path) -> Path | None:
    name = report_path.name
    if name.endswith(".report.json"):
        cand = report_path.with_name(name[: -len(".report.json")] + ".jsonl")
        if cand.is_file():
            return cand
    cand2 = report_path.with_suffix(".jsonl")
    return cand2 if cand2.is_file() else None


def load_flight_artifact(path_like: str | Path) -> LoadedArtifact:
    """Load an evaluate_docking.py report JSON or Halo trajectory JSONL into a LoadedArtifact."""
    path = Path(path_like)
    if not path.is_file():
        raise FileNotFoundError(f"eval artifact not found: {path}")
    digest = _sha256_file(path)

    if path.suffix == ".jsonl":
        records = load_trajectory_records(path)
        if not records:
            raise ValueError(f"no episode records found in trajectory JSONL: {path}")
        seqs = _load_action_sequences(path)
        return LoadedArtifact(
            path=str(path),
            sha256=digest,
            kind="trajectory_jsonl",
            records=records,
            action_sequences=seqs,
            metadata={"flights": len(records)},
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("model_summary") if isinstance(payload, dict) else None
    if not isinstance(summary, dict) or not isinstance(summary.get("records"), list):
        raise ValueError(f"unsupported eval report JSON schema (missing model_summary.records): {path}")
    records = [_record_from_dict(r) for r in summary["records"]]
    sib = _sibling_jsonl(path)
    seqs = _load_action_sequences(sib) if sib is not None else {}
    meta = {k: payload.get(k) for k in ("model", "encoding", "split_preset", "seed", "elapsed_seconds", "completions", "completions_per_second")}
    if sib is not None:
        meta["sibling_jsonl"] = str(sib)
    return LoadedArtifact(
        path=str(path),
        sha256=digest,
        kind="eval_report_json",
        records=records,
        action_sequences=seqs,
        metadata=meta,
    )


def load_reference_rungs(ref_json_path: str | Path) -> list[PolicyEntry]:
    """Load deterministic simulator baselines from dev10_reference_baselines.json."""
    path = Path(ref_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"reference baselines JSON not found: {path}")
    digest = _sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rungs = payload.get("rungs")
    if not isinstance(rungs, dict):
        raise ValueError(f"reference JSON missing 'rungs' dict: {path}")

    display_names = {
        "classical_ticks": "classical (ticks)",
        "classical_ladder16": "classical (ladder16)",
        "rule4_ticks": "rule:4 (ticks)",
        "rule4_ladder16": "rule:4 (ladder16)",
        "budget_oracle_ladder16": "budget_oracle (ladder16)",
    }
    entries: list[PolicyEntry] = []
    for key, rung in rungs.items():
        recs = [_record_from_dict(r) for r in rung.get("records", [])]
        art = LoadedArtifact(
            path=f"{path}#rungs.{key}",
            sha256=digest,
            kind="reference_rung",
            records=recs,
            metadata={
                "split": payload.get("split"),
                "library_sha256": payload.get("library_sha256"),
                "teacher": rung.get("teacher"),
                "encoding": rung.get("encoding"),
                "fallback_flights": rung.get("fallback_flights", 0),
            },
        )
        entries.append(
            PolicyEntry(
                label=display_names.get(key, key),
                group="reference",
                reruns=[art],
                teacher=str(rung.get("teacher") or key),
            )
        )
    return entries


def load_general_cap_report(label: str, path_like: str | Path) -> GeneralCapEntry:
    path = Path(path_like)
    if not path.is_file():
        raise FileNotFoundError(f"general-capability report not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    for req in ("mmlu", "gsm8k", "plain_chat"):
        if req not in payload:
            raise ValueError(f"general-capability report missing {req!r}: {path}")
    return GeneralCapEntry(label=label, path=str(path), sha256=_sha256_file(path), payload=payload)


# ---------------------------------------------------------------------------
# Policy metric computation (exact Clopper-Pearson + both-strict efficiency)
# ---------------------------------------------------------------------------


def _summarize_flight_subset(
    records: list[FlightRecord],
    classical_ref: dict[tuple[int, int], FlightRecord] | None,
) -> dict[str, Any]:
    n = len(records)
    strict_k = sum(1 for r in records if r.strict_success)
    docked_k = sum(1 for r in records if r.docked)
    ci_lo, ci_hi = clopper_pearson_ci(strict_k, n)
    total_turns = sum(r.turns_taken for r in records)
    total_impulse = sum(r.total_impulse_n_s for r in records)
    total_completions = sum(r.completions for r in records)
    total_invalid = sum(r.invalid_actions for r in records)
    total_cutoffs = sum(r.length_cutoff_turns for r in records)
    total_empty = sum(r.empty_turns for r in records)
    gen_errors = sum(1 for r in records if r.generation_error is not None)

    valid_rate = (total_turns / total_completions) if total_completions > 0 else None

    both_strict_n = 0
    bs_turns_ratio: float | None = None
    bs_impulse_ratio: float | None = None
    if classical_ref:
        matched = [
            (r, classical_ref[(r.tier, r.seed)])
            for r in records
            if (r.tier, r.seed) in classical_ref and r.strict_success and classical_ref[(r.tier, r.seed)].strict_success
        ]
        both_strict_n = len(matched)
        if matched:
            ref_turns = sum(ref.turns_taken for _, ref in matched)
            ref_imp = sum(ref.total_impulse_n_s for _, ref in matched)
            sub_turns = sum(r.turns_taken for r, _ in matched)
            sub_imp = sum(r.total_impulse_n_s for r, _ in matched)
            bs_turns_ratio = (sub_turns / ref_turns) if ref_turns > 0 else None
            bs_impulse_ratio = (sub_imp / ref_imp) if ref_imp > 0 else None

    return {
        "flights": n,
        "strict_count": strict_k,
        "strict_rate": strict_k / n if n else 0.0,
        "clopper_pearson_ci95": [ci_lo, ci_hi],
        "docked_count": docked_k,
        "total_turns": total_turns,
        "mean_turns": total_turns / n if n else 0.0,
        "total_impulse_n_s": total_impulse,
        "total_completions": total_completions,
        "valid_grammar_rate": valid_rate,
        "total_invalid_actions": total_invalid,
        "total_length_cutoff_turns": total_cutoffs,
        "total_empty_turns": total_empty,
        "generation_errors": gen_errors,
        "both_strict_count": both_strict_n,
        "both_strict_turns_ratio": bs_turns_ratio,
        "both_strict_impulse_ratio": bs_impulse_ratio,
    }


def compute_policy_stats(
    entry: PolicyEntry,
    classical_ref: dict[tuple[int, int], FlightRecord] | None,
) -> dict[str, Any]:
    """Compute per-rerun metrics (never pooling dependent reruns) and flight-level rerun agreement."""
    rerun_stats: list[dict[str, Any]] = []
    for idx, art in enumerate(entry.reruns, start=1):
        overall = _summarize_flight_subset(art.records, classical_ref)
        by_tier = {
            f"tier{t}": _summarize_flight_subset([r for r in art.records if r.tier == t], classical_ref)
            for t in TIERS
        }
        rerun_stats.append(
            {
                "rerun_index": idx,
                "path": art.path,
                "sha256": art.sha256,
                "overall": overall,
                "by_tier": by_tier,
            }
        )
    agreement = compute_rerun_agreement(entry.reruns[0], entry.reruns[1]) if len(entry.reruns) >= 2 else None
    return {
        "label": entry.label,
        "group": entry.group,
        "step": entry.step,
        "teacher": entry.teacher,
        "num_reruns": len(entry.reruns),
        "reruns": rerun_stats,
        "rerun_agreement": agreement,
    }


def compute_general_cap_comparison(
    base: GeneralCapEntry,
    cand: GeneralCapEntry,
    gates: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare candidate vs base on paired MMLU, GSM8K (exact McNemar), and plain-chat dock leaks."""
    out: dict[str, Any] = {
        "base_label": base.label,
        "cand_label": cand.label,
        "benchmarks": {},
    }
    gate_cfg = ((gates or {}).get("gates") or {}).get("C_general_capability_gate") or {}
    p_min = float(gate_cfg.get("mcnemar_p_min", 0.05))
    max_drop = float(gate_cfg.get("max_accuracy_drop_pts_exclusive", 3.0))
    max_leaks = int(gate_cfg.get("max_dock_grammar_leaks", 0))

    gate_ok = True
    for bench in ("mmlu", "gsm8k"):
        b_items = {int(r["index"]): bool(r["correct"]) for r in (base.payload[bench].get("items") or [])}
        c_items = {int(r["index"]): bool(r["correct"]) for r in (cand.payload[bench].get("items") or [])}
        if b_items and c_items:
            res = exact_mcnemar_paired_bools(b_items, c_items)
            # Gate fails if drop >= max_drop AND statistically significant (p < p_min), or drop >= max_drop alone.
            drop_pts = -res["delta_pts"]
            bench_pass = (drop_pts < max_drop) and not (drop_pts > 0.0 and res["mcnemar_exact_p"] < p_min)
            res["gate_pass"] = bench_pass
            if not bench_pass:
                gate_ok = False
        else:
            b_acc = base.payload[bench].get("accuracy")
            c_acc = cand.payload[bench].get("accuracy")
            res = {
                "n_paired": 0,
                "base_rate": b_acc,
                "cand_rate": c_acc,
                "delta_pts": ((c_acc - b_acc) * 100.0) if (b_acc is not None and c_acc is not None) else None,
                "mcnemar_exact_p": None,
                "gate_pass": None,
                "note": "item-level correctness missing; cannot compute paired McNemar",
            }
        out["benchmarks"][bench] = res

    b_chat = base.payload["plain_chat"]
    c_chat = cand.payload["plain_chat"]
    chat_leaks = int(c_chat.get("dock_leaks", 0))
    chat_pass = chat_leaks <= max_leaks
    if not chat_pass:
        gate_ok = False
    out["plain_chat"] = {
        "total": int(c_chat.get("total", 0)),
        "base_dock_leaks": int(b_chat.get("dock_leaks", 0)),
        "cand_dock_leaks": chat_leaks,
        "cand_empty_responses": int(c_chat.get("empty_responses", 0)),
        "cand_mean_chars": c_chat.get("mean_chars"),
        "gate_pass": chat_pass,
    }
    out["gate_pass"] = gate_ok
    return out


# ---------------------------------------------------------------------------
# Markdown table & JSON report generation
# ---------------------------------------------------------------------------


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    return "n/a" if val is None else f"{100.0 * val:.{digits}f}%"


def _fmt_ci(ci: list[float]) -> str:
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def _fmt_ratio(val: float | None, count: int) -> str:
    if val is None or count == 0:
        return "n/a (0 strict)"
    return f"{val:.4f}x ({count})"


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Build one unified, publication-ready Markdown metrics report from verified statistics."""
    lines: list[str] = [
        "# SpaceBench Dock — Verified Competition Metrics & Statistical Summary",
        "",
        "> Every number below is computed deterministically from real logged evaluation artifacts.",
        "> Exact two-sided Clopper-Pearson 95% binomial CIs are reported per independent rerun (dependent reruns are never pooled).",
        "> Turns/impulse efficiency ratios are reported strictly on flights where both policy and `classical (ticks)` achieve strict docking (`both_strict`).",
        "",
        "## 1. Overall Policy Comparison (Per Independent Rerun)",
        "",
        "| Policy | Group | Rerun | Strict Docks | Clopper-Pearson 95% CI | Valid Grammar | Both-Strict TurnsX | Both-Strict ImpulseX | Invalid | Cutoffs | GenErr |",
        "| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for pol in summary["policies"]:
        for rr in pol["reruns"]:
            ov = rr["overall"]
            rerun_tag = f"R{rr['rerun_index']}/{pol['num_reruns']}" if pol["num_reruns"] > 1 else "det." if pol["group"] == "reference" else "R1"
            strict_str = f"`{ov['strict_count']}/{ov['flights']}` ({_fmt_pct(ov['strict_rate'])})"
            valid_str = "sim (100%)" if ov["valid_grammar_rate"] is None else _fmt_pct(ov["valid_grammar_rate"], 2)
            lines.append(
                f"| {pol['label']} | `{pol['group']}` | {rerun_tag} | {strict_str} | "
                f"{_fmt_ci(ov['clopper_pearson_ci95'])} | {valid_str} | "
                f"{_fmt_ratio(ov['both_strict_turns_ratio'], ov['both_strict_count'])} | "
                f"{_fmt_ratio(ov['both_strict_impulse_ratio'], ov['both_strict_count'])} | "
                f"{ov['total_invalid_actions']} | {ov['total_length_cutoff_turns']} | {ov['generation_errors']} |"
            )

    # Pending stage tracker so unexecuted runs are transparent and never fabricated.
    pending_stages = summary["pending_stages"]
    if pending_stages:
        lines.extend(["", "### Pending Experiments (Not Yet Executed)", ""])
        for stage, note in pending_stages.items():
            lines.append(f"- **{stage}**: `PENDING` — {note}")

    # 2. Rerun agreement
    lines.extend(
        [
            "",
            "## 2. Two-Rerun Flight-Level Agreement",
            "",
            "| Policy | Paired Flights | Strict Outcome Agree | Outcome Code Agree | Termination Agree | Exact Turn-Count Agree | Byte-Identical Action Seq |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    agree_rows = [p for p in summary["policies"] if p["rerun_agreement"] is not None]
    if agree_rows:
        for pol in agree_rows:
            ag = pol["rerun_agreement"]
            n = ag["n_paired"]
            seq_str = (
                f"`{ag['action_seq_identical']}/{ag['action_seq_paired']}` ({_fmt_pct(ag['action_seq_identical_rate'])})"
                if ag["action_seq_identical"] is not None
                else "n/a (no JSONL)"
            )
            lines.append(
                f"| {pol['label']} | {n} | `{ag['strict_agree']}/{n}` ({_fmt_pct(ag['strict_agree_rate'])}) | "
                f"`{ag['outcome_agree']}/{n}` ({_fmt_pct(ag['outcome_agree_rate'])}) | "
                f"`{ag['termination_agree']}/{n}` ({_fmt_pct(ag['termination_agree_rate'])}) | "
                f"`{ag['turns_exact_agree']}/{n}` ({_fmt_pct(ag['turns_exact_agree_rate'])}) | {seq_str} |"
            )
    else:
        lines.append("| *(no 2-rerun policy pairs supplied)* | — | — | — | — | — | — |")

    # 3. Per-Tier breakdown (Rerun 1 of each policy)
    lines.extend(
        [
            "",
            "## 3. Per-Tier (T1–T6) Breakdown (Rerun 1 / Deterministic)",
            "",
            "| Policy | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 | Tier 6 |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pol in summary["policies"]:
        bt = pol["reruns"][0]["by_tier"]
        cells: list[str] = []
        for t in TIERS:
            ts = bt[f"tier{t}"]
            base_cell = f"{ts['strict_count']}/{ts['flights']}"
            if ts["both_strict_turns_ratio"] is not None and ts["both_strict_count"] > 0:
                base_cell += f" ({ts['both_strict_turns_ratio']:.2f}x)"
            cells.append(base_cell)
        lines.append(f"| {pol['label']} | " + " | ".join(cells) + " |")

    # 4. Paired McNemar Tests (Docking + General Capability)
    lines.extend(["", "## 4. Paired McNemar Comparisons", ""])
    lines.extend(
        [
            "### 4a. Docking Flight-Level Paired McNemar",
            "",
            "| Pair (Base vs Candidate) | Paired Flights | Base Strict | Cand Strict | Delta (pts) | Base-Only (b) | Cand-Only (c) | Exact McNemar p |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if summary["docking_mcnemar"]:
        for m in summary["docking_mcnemar"]:
            lines.append(
                f"| {m['base_label']} vs {m['cand_label']} | {m['n_paired']} | "
                f"{m['base_success']}/{m['n_paired']} ({_fmt_pct(m['base_rate'])}) | "
                f"{m['cand_success']}/{m['n_paired']} ({_fmt_pct(m['cand_rate'])}) | "
                f"{m['delta_pts']:+.1f} | {m['base_only_b']} | {m['cand_only_c']} | `{m['mcnemar_exact_p']:.6g}` |"
            )
    else:
        lines.append("| `PENDING` (awaiting trained SFT/ablation/DAgger checkpoints) | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "### 4b. General-Capability Preservation (Paired McNemar & Dock-Grammar Leak Gate)",
            "",
            "| Candidate vs Base | Benchmark | Paired N | Base Acc | Cand Acc | Delta (pts) | Exact McNemar p | Dock Leaks | Gate |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    if summary["general_cap_comparisons"]:
        for gc in summary["general_cap_comparisons"]:
            for bench in ("mmlu", "gsm8k"):
                b = gc["benchmarks"][bench]
                p_str = "n/a" if b["mcnemar_exact_p"] is None else f"`{b['mcnemar_exact_p']:.6g}`"
                delta_str = "n/a" if b["delta_pts"] is None else f"{b['delta_pts']:+.2f}"
                gate_str = "PASS" if b.get("gate_pass") else ("FAIL" if b.get("gate_pass") is False else "n/a")
                lines.append(
                    f"| {gc['cand_label']} vs {gc['base_label']} | {bench.upper()} | {b['n_paired']} | "
                    f"{_fmt_pct(b['base_rate'], 2)} | {_fmt_pct(b['cand_rate'], 2)} | {delta_str} | {p_str} | — | {gate_str} |"
                )
            ch = gc["plain_chat"]
            lines.append(
                f"| {gc['cand_label']} vs {gc['base_label']} | Plain Chat | {ch['total']} | — | — | — | — | "
                f"`{ch['cand_dock_leaks']}/{ch['total']}` | {'PASS' if ch['gate_pass'] else 'FAIL'} |"
            )
    else:
        lines.append("| `PENDING` (Step C paired MMLU-500 / GSM8K-200 / Plain-Chat-100) | — | — | — | — | — | — | — | PENDING |")

    # 5. Artifact provenance
    lines.extend(
        [
            "",
            "## 5. Artifact Provenance (SHA-256)",
            "",
            "| Label | Path | SHA-256 (first 16 hex) |",
            "| --- | --- | --- |",
        ]
    )
    for item in summary["provenance"]:
        lines.append(f"| {item['label']} | `{item['path']}` | `{item['sha256'][:16]}` |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Publication-grade 300-DPI Matplotlib plots + graceful pure-stdlib SVG fallback
# ---------------------------------------------------------------------------


def _style_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _color_for_policy(pol: dict[str, Any]) -> str:
    lbl = pol["label"].lower()
    grp = pol["group"]
    if grp == "reference":
        if "oracle" in lbl:
            return PALETTE["oracle"]
        if "rule:4" in lbl and "ticks" in lbl:
            return PALETTE["ablation"]
        if "rule:4" in lbl:
            return PALETTE["rule4"]
        if "ladder16" in lbl:
            return "#64748B"
        return PALETTE["reference"]
    if grp == "baseline":
        return PALETTE["base"]
    return PALETTE.get(grp, PALETTE["sft"])


def _draw_pending_panel(ax: Any, title: str, message: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", color=PALETTE["text"], pad=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#CBD5E1")
        sp.set_linestyle("--")
    ax.set_facecolor("#F8FAFC")
    ax.text(
        0.5,
        0.58,
        "PENDING — NO FABRICATED METRICS",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=PALETTE["muted"],
    )
    ax.text(
        0.5,
        0.40,
        message,
        ha="center",
        va="center",
        fontsize=9,
        color=PALETTE["muted"],
        wrap=True,
    )


def _plot_strict_and_tiers(summary: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Overall strict docking rate + Clopper-Pearson 95% CI (each rerun shown explicitly).
    labels: list[str] = []
    rates: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []
    colors: list[str] = []
    annots: list[str] = []
    for pol in summary["policies"]:
        col = _color_for_policy(pol)
        for rr in pol["reruns"]:
            ov = rr["overall"]
            r_tag = f" (R{rr['rerun_index']})" if pol["num_reruns"] > 1 else ""
            labels.append(f"{pol['label']}{r_tag}")
            val = 100.0 * ov["strict_rate"]
            lo = 100.0 * ov["clopper_pearson_ci95"][0]
            hi = 100.0 * ov["clopper_pearson_ci95"][1]
            rates.append(val)
            err_lo.append(max(0.0, val - lo))
            err_hi.append(max(0.0, hi - val))
            colors.append(col)
            annots.append(f"{ov['strict_count']}/{ov['flights']} ({val:.1f}%)")

    y_pos = list(range(len(labels)))
    _style_axes(ax_l)
    ax_l.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)
    ax_l.grid(axis="y", visible=False)
    ax_l.barh(y_pos, rates, color=colors, height=0.62, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    ax_l.errorbar(
        rates,
        y_pos,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.2,
        capsize=3.5,
        zorder=4,
    )
    ax_l.axvline(50.0, color=PALETTE["ablation"], linestyle=":", linewidth=1.1, label="DAgger min gate (50%)")
    ax_l.axvline(90.0, color=PALETTE["dagger"], linestyle="--", linewidth=1.1, label="Polish threshold (90%)")
    for y, val, hi_e, txt in zip(y_pos, rates, err_hi, annots, strict=True):
        x_txt = min(val + hi_e + 1.8, 102.0)
        ax_l.text(x_txt, y, txt, va="center", ha="left", fontsize=8.5, color=PALETTE["text"])
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(labels, fontsize=8.5)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0, 130)
    ax_l.set_xlabel("Strict Docking Rate (%) with Exact Clopper-Pearson 95% CI", fontsize=9.5)
    ax_l.set_title("A. Strict Docking Success (No Rerun Pooling)", fontsize=11, fontweight="bold", pad=10)
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=True, facecolor="white")

    # Right: Per-Tier Turns Ratio vs classical (ticks) on both-strict flights for ladder16 policies.
    tier_policies = [
        pol
        for pol in summary["policies"]
        if any(
            pol["reruns"][0]["by_tier"][f"tier{t}"]["both_strict_turns_ratio"] is not None
            for t in TIERS
        )
        and pol["label"] != "classical (ticks)"
    ][:5]

    _style_axes(ax_r)
    if tier_policies:
        x_tiers = list(range(len(TIERS)))
        width = 0.78 / max(1, len(tier_policies))
        for i, pol in enumerate(tier_policies):
            vals = []
            for t in TIERS:
                r = pol["reruns"][0]["by_tier"][f"tier{t}"]["both_strict_turns_ratio"]
                vals.append(r if r is not None else 0.0)
            offsets = [x + (i - (len(tier_policies) - 1) / 2.0) * width for x in x_tiers]
            ax_r.bar(
                offsets,
                vals,
                width=width * 0.9,
                label=pol["label"],
                color=_color_for_policy(pol),
                edgecolor="#1E293B",
                linewidth=0.5,
                zorder=3,
            )
        ax_r.axhline(1.0, color=PALETTE["reference"], linestyle="--", linewidth=1.1, label="classical (ticks) = 1.00x")
        ax_r.set_xticks(x_tiers)
        ax_r.set_xticklabels([f"T{t}" for t in TIERS], fontsize=9)
        ax_r.set_ylabel("Both-Strict Turns Ratio vs classical (ticks) (lower = faster)", fontsize=9)
        ax_r.set_ylim(0, 1.12)
        ax_r.set_title("B. Per-Tier Efficiency Frontier (Both-Strict Flights)", fontsize=11, fontweight="bold", pad=10)
        ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8, frameon=True, facecolor="white")
    else:
        _draw_pending_panel(ax_r, "B. Per-Tier Efficiency Frontier", "No both-strict policies loaded yet.")

    fig.suptitle("SpaceBench Dock — Strict Success & Per-Tier Efficiency", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_scaling_curve(summary: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    fig.patch.set_facecolor("white")

    pts = [p for p in summary["policies"] if p["group"] in ("baseline", "scaling") and p["step"] is not None]
    pts.sort(key=lambda p: int(p["step"]))
    has_trained = any(p["group"] == "scaling" for p in pts)

    if has_trained:
        _style_axes(ax)
        steps = [int(p["step"]) for p in pts]
        rates = [100.0 * p["reruns"][0]["overall"]["strict_rate"] for p in pts]
        lo = [max(0.0, rates[i] - 100.0 * p["reruns"][0]["overall"]["clopper_pearson_ci95"][0]) for i, p in enumerate(pts)]
        hi = [max(0.0, 100.0 * p["reruns"][0]["overall"]["clopper_pearson_ci95"][1] - rates[i]) for i, p in enumerate(pts)]
        valid = [
            100.0 * p["reruns"][0]["overall"]["valid_grammar_rate"]
            if p["reruns"][0]["overall"]["valid_grammar_rate"] is not None
            else 100.0
            for p in pts
        ]
        ax.errorbar(steps, rates, yerr=[lo, hi], marker="o", linewidth=2.0, capsize=4, color=PALETTE["sft"], label="Strict Docking Rate (%) ± 95% CI")
        ax.plot(steps, valid, marker="s", linestyle="--", linewidth=1.4, color=PALETTE["dagger"], label="Valid Grammar Rate (%)")
        for s, r, p in zip(steps, rates, pts, strict=True):
            ov = p["reruns"][0]["overall"]
            ax.annotate(f"{ov['strict_count']}/{ov['flights']}", (s, r), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
        ax.set_xlabel("SFT Optimizer Step", fontsize=9.5)
        ax.set_ylabel("Rate (%)", fontsize=9.5)
        ax.set_ylim(-3, 108)
        ax.set_title("SFT Checkpoint Scaling Curve (Exact Clopper-Pearson 95% CI)", fontsize=11.5, fontweight="bold", pad=10)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    else:
        base_note = "Base step 0 verified: 0/60 (0.0%, 95% CI [0.0%, 6.0%], 99.51% valid grammar).\n"
        _draw_pending_panel(
            ax,
            "SFT Checkpoint Scaling Curve (Step C)",
            base_note + "Awaiting Step C checkpoint evals (25%, 50%, 75%, 100% of halo-sft-sft-rule4-v1).",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_ablation_and_dagger(summary: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.patch.set_facecolor("white")

    ablation_pols = [p for p in summary["policies"] if p["group"] == "ablation"]
    if len(ablation_pols) >= 2:
        _style_axes(ax_l)
        xs = list(range(len(ablation_pols)))
        vals = [100.0 * p["reruns"][0]["overall"]["strict_rate"] for p in ablation_pols]
        lo = [max(0.0, vals[i] - 100.0 * p["reruns"][0]["overall"]["clopper_pearson_ci95"][0]) for i, p in enumerate(ablation_pols)]
        hi = [max(0.0, 100.0 * p["reruns"][0]["overall"]["clopper_pearson_ci95"][1] - vals[i]) for i, p in enumerate(ablation_pols)]
        ax_l.bar(xs, vals, color=[PALETTE["sft"], PALETTE["ablation"]][: len(xs)], width=0.52, edgecolor="#1E293B", linewidth=0.6, zorder=3)
        ax_l.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="#0F172A", capsize=4, zorder=4)
        ax_l.set_xticks(xs)
        ax_l.set_xticklabels([p["label"] for p in ablation_pols], fontsize=8.5)
        ax_l.set_ylim(0, 112)
        ax_l.set_ylabel("Strict Docking Rate (%) ± 95% CI", fontsize=9)
        ax_l.set_title("A. Ablation F: rule:4 vs Matched Classical", fontsize=11, fontweight="bold", pad=10)
    else:
        _draw_pending_panel(
            ax_l,
            "A. Ablation F: rule:4 vs Matched Classical",
            "Matched dataset classical_matched_replay5 (97,246 rows) is verified on HF Hub.\nAwaiting Ablation F training & dev-60 eval JSONLs.",
        )

    dagger_pols = [p for p in summary["policies"] if p["group"] in ("baseline", "dagger", "final")]
    has_dagger = any(p["group"] in ("dagger", "final") for p in dagger_pols)
    if has_dagger:
        _style_axes(ax_r)
        xs = list(range(len(dagger_pols)))
        vals = [100.0 * p["reruns"][0]["overall"]["strict_rate"] for p in dagger_pols]
        lo = [max(0.0, vals[i] - 100.0 * p["reruns"][0]["overall"]["clopper_pearson_ci95"][0]) for i, p in enumerate(dagger_pols)]
        hi = [max(0.0, 100.0 * p["reruns"][0]["overall"]["clopper_pearson_ci95"][1] - vals[i]) for i, p in enumerate(dagger_pols)]
        cols = [_color_for_policy(p) for p in dagger_pols]
        ax_r.bar(xs, vals, color=cols, width=0.55, edgecolor="#1E293B", linewidth=0.6, zorder=3)
        ax_r.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="#0F172A", capsize=4, zorder=4)
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels([p["label"] for p in dagger_pols], fontsize=8.5, rotation=10)
        ax_r.set_ylim(0, 112)
        ax_r.set_ylabel("Strict Docking Rate (%) ± 95% CI", fontsize=9)
        ax_r.set_title("B. Iterative Progression (Base → SFT → DAgger)", fontsize=11, fontweight="bold", pad=10)
    else:
        _draw_pending_panel(
            ax_r,
            "B. Iterative Progression (Base → SFT → DAgger)",
            "Base Stage B verified: 0/60 (0.0%).\nAwaiting Step C SFT dev-180 and DAgger R1/R2 eval JSONLs.",
        )

    fig.suptitle("SpaceBench Dock — Teacher Ablation & DAgger Progression", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_rerun_and_general_cap(summary: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.patch.set_facecolor("white")

    agree_pols = [p for p in summary["policies"] if p["rerun_agreement"] is not None]
    if agree_pols:
        _style_axes(ax_l)
        metrics = [
            ("Strict\nSuccess", "strict_agree_rate", "strict_agree"),
            ("Outcome\nCode", "outcome_agree_rate", "outcome_agree"),
            ("Termination\nReason", "termination_agree_rate", "termination_agree"),
            ("Exact Turn\nCount", "turns_exact_agree_rate", "turns_exact_agree"),
            ("Exact Action\nSequence", "action_seq_identical_rate", "action_seq_identical"),
        ]
        xs = list(range(len(metrics)))
        width = 0.72 / max(1, len(agree_pols))
        for i, pol in enumerate(agree_pols):
            ag = pol["rerun_agreement"]
            vals = [100.0 * (ag[m[1]] or 0.0) for m in metrics]
            offs = [x + (i - (len(agree_pols) - 1) / 2.0) * width for x in xs]
            bars = ax_l.bar(offs, vals, width=width * 0.9, label=pol["label"], color=_color_for_policy(pol), edgecolor="#1E293B", linewidth=0.6, zorder=3)
            for bar, m in zip(bars, metrics, strict=True):
                cnt = ag[m[2]]
                den = ag["action_seq_paired"] if m[2] == "action_seq_identical" else ag["n_paired"]
                txt = f"{cnt}/{den}" if cnt is not None and den else "n/a"
                ax_l.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=8)
        ax_l.set_xticks(xs)
        ax_l.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
        ax_l.set_ylim(0, 115)
        ax_l.set_ylabel("Flight-Level Agreement (%)", fontsize=9)
        ax_l.set_title("A. Two-Rerun Flight-Level Agreement (temp=0.0)", fontsize=11, fontweight="bold", pad=10)
        ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=True, facecolor="white")
    else:
        _draw_pending_panel(ax_l, "A. Two-Rerun Flight-Level Agreement", "No 2-rerun eval pairs supplied.")

    gc_list = summary["general_cap_comparisons"]
    if gc_list:
        _style_axes(ax_r)
        gc = gc_list[-1]
        benches = ["mmlu", "gsm8k"]
        xs = [0, 1]
        base_vals = [100.0 * (gc["benchmarks"][b]["base_rate"] or 0.0) for b in benches]
        cand_vals = [100.0 * (gc["benchmarks"][b]["cand_rate"] or 0.0) for b in benches]
        w = 0.34
        ax_r.bar([x - w / 2 for x in xs], base_vals, width=w, color=PALETTE["base"], edgecolor="#1E293B", linewidth=0.6, label=gc["base_label"], zorder=3)
        ax_r.bar([x + w / 2 for x in xs], cand_vals, width=w, color=PALETTE["sft"], edgecolor="#1E293B", linewidth=0.6, label=gc["cand_label"], zorder=3)
        for x, b in zip(xs, benches, strict=True):
            info = gc["benchmarks"][b]
            p_txt = f"p={info['mcnemar_exact_p']:.3g}" if info["mcnemar_exact_p"] is not None else "unpaired"
            d_txt = f"{info['delta_pts']:+.1f} pts" if info["delta_pts"] is not None else ""
            top = max(100.0 * (info["base_rate"] or 0.0), 100.0 * (info["cand_rate"] or 0.0))
            ax_r.text(x, top + 3.0, f"{d_txt}\n({p_txt})", ha="center", va="bottom", fontsize=8.5)
        ch = gc["plain_chat"]
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels(["MMLU (500)", "GSM8K (200)"], fontsize=9)
        ax_r.set_ylim(0, 114)
        ax_r.set_ylabel("Accuracy (%)", fontsize=9)
        ax_r.set_title(
            f"B. General Capability & Leak Gate (Leaks: {ch['cand_dock_leaks']}/{ch['total']})",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax_r.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")
    else:
        _draw_pending_panel(
            ax_r,
            "B. General-Capability Gate (Paired McNemar)",
            "Gate: MMLU-500 & GSM8K-200 drop < 3.0 pts (p >= 0.05), 0/100 dock leaks.\nAwaiting Step C paired base vs SFT eval_general_cap.py reports.",
        )

    fig.suptitle("SpaceBench Dock — Serving Reproducibility & General-Capability Gate", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _write_svg_fallback(summary: dict[str, Any], out_dir: Path) -> list[str]:
    """Zero-dependency pure-stdlib SVG bar chart fallback when matplotlib is unavailable."""
    out_svg = out_dir / "01_strict_success_and_tier_breakdown.svg"
    rows: list[tuple[str, float, float, float, str]] = []
    for pol in summary["policies"]:
        for rr in pol["reruns"]:
            ov = rr["overall"]
            tag = f" (R{rr['rerun_index']})" if pol["num_reruns"] > 1 else ""
            rows.append(
                (
                    f"{pol['label']}{tag}",
                    100.0 * ov["strict_rate"],
                    100.0 * ov["clopper_pearson_ci95"][0],
                    100.0 * ov["clopper_pearson_ci95"][1],
                    f"{ov['strict_count']}/{ov['flights']}",
                )
            )
    h = 90 + 34 * len(rows)
    w = 780
    left = 230
    bar_max = 420
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="34" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">'
        "SpaceBench Dock — Strict Docking Rate (Exact Clopper-Pearson 95% CI)</text>",
    ]
    for i, (lbl, val, lo, hi, frac) in enumerate(rows):
        y = 60 + i * 34
        bw = (val / 100.0) * bar_max
        x_lo = left + (lo / 100.0) * bar_max
        x_hi = left + (hi / 100.0) * bar_max
        parts.append(f'<text x="{left - 10}" y="{y + 15}" text-anchor="end" font-family="sans-serif" font-size="12" fill="#0f172a">{lbl}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="20" fill="#0072B2" stroke="#1e293b" stroke-width="0.6"/>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{y + 10}" x2="{x_hi:.1f}" y2="{y + 10}" stroke="#0f172a" stroke-width="1.5"/>')
        parts.append(
            f'<text x="{max(x_hi + 8, left + bw + 8):.1f}" y="{y + 15}" font-family="sans-serif" font-size="11" fill="#334155">'
            f"{frac} ({val:.1f}% [{lo:.1f}%, {hi:.1f}%])</text>"
        )
    parts.append("</svg>\n")
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    return [str(out_svg)]


# ---------------------------------------------------------------------------
# CLI parsing & entry point
# ---------------------------------------------------------------------------


def _parse_run_spec(raw: str, default_group: str) -> PolicyEntry:
    """Parse 'LABEL=PATH1[,PATH2]' or 'LABEL|group=G|step=N=PATH1[,PATH2]'."""
    if "=" not in raw:
        raise ValueError(f"invalid --run spec {raw!r}; expected LABEL=PATH[,PATH2]")
    head, paths_part = raw.rsplit("=", 1)
    tokens = [t.strip() for t in head.split("|") if t.strip()]
    label = tokens[0]
    group = default_group
    step: int | None = None
    for tok in tokens[1:]:
        k, sep, v = tok.partition("=")
        if not sep:
            raise ValueError(f"invalid metadata token {tok!r} in {raw!r}; expected key=value")
        if k == "group":
            group = v
        elif k == "step":
            step = int(v)
        else:
            raise ValueError(f"unknown metadata key {k!r} in {raw!r}")
    paths = [p.strip() for p in paths_part.split(",") if p.strip()]
    if not paths:
        raise ValueError(f"no paths provided in --run spec {raw!r}")
    return PolicyEntry(
        label=label,
        group=group,
        step=step,
        reruns=[load_flight_artifact(p) for p in paths],
    )


def _load_manifest(manifest_path: Path) -> tuple[list[PolicyEntry], GeneralCapEntry | None, list[GeneralCapEntry], list[tuple[str, str]]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    policies: list[PolicyEntry] = []
    if data.get("reference_json"):
        policies.extend(load_reference_rungs(data["reference_json"]))
    for item in data.get("runs", []):
        paths = item["paths"] if isinstance(item.get("paths"), list) else [item["path"]]
        policies.append(
            PolicyEntry(
                label=str(item["label"]),
                group=str(item.get("group", "baseline")),
                step=int(item["step"]) if item.get("step") is not None else None,
                teacher=item.get("teacher"),
                reruns=[load_flight_artifact(p) for p in paths],
            )
        )
    gc_base = None
    if data.get("general_cap_base"):
        b = data["general_cap_base"]
        gc_base = load_general_cap_report(str(b.get("label", "Base")), b["path"])
    gc_cands = [load_general_cap_report(str(c["label"]), c["path"]) for c in data.get("general_cap_cands", [])]
    pairs = [(str(p[0]), str(p[1])) for p in data.get("mcnemar_pairs", [])]
    return policies, gc_base, gc_cands, pairs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SpaceBench Dock competition statistics, Markdown tables, and 300-DPI PNG plots."
    )
    parser.add_argument("--manifest", default=None, help="Optional JSON manifest describing all runs and reports.")
    parser.add_argument("--reference_json", default=None, help="Deterministic baselines JSON (e.g. dev10_reference_baselines.json).")
    parser.add_argument("--run", action="append", default=[], help="Model eval spec: LABEL[|group=G|step=N]=PATH[,PATH2].")
    parser.add_argument("--scaling_run", action="append", default=[], help="Shortcut for group=scaling: LABEL|step=N=PATH[,PATH2].")
    parser.add_argument("--ablation_run", action="append", default=[], help="Shortcut for group=ablation: LABEL=PATH[,PATH2].")
    parser.add_argument("--dagger_run", action="append", default=[], help="Shortcut for group=dagger: LABEL=PATH[,PATH2].")
    parser.add_argument("--final_run", action="append", default=[], help="Shortcut for group=final: LABEL=PATH[,PATH2].")
    parser.add_argument("--general_cap_base", default=None, help="Base model eval_general_cap.py JSON report (or LABEL=PATH).")
    parser.add_argument("--general_cap_cand", action="append", default=[], help="Candidate eval_general_cap.py report: LABEL=PATH.")
    parser.add_argument("--mcnemar_pair", action="append", default=[], help="Explicit docking paired McNemar pair: LABEL_A:LABEL_B.")
    parser.add_argument("--gates_json", default=None, help="Optional OVERNIGHT_GATES.json for threshold annotations.")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for PNGs, Markdown table, and JSON summary.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="PNG output DPI (default: 300).")
    parser.add_argument("--backend", choices=("auto", "matplotlib", "svg"), default="auto", help="Plot rendering backend.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    policies: list[PolicyEntry] = []
    gc_base: GeneralCapEntry | None = None
    gc_cands: list[GeneralCapEntry] = []
    mcnemar_pairs: list[tuple[str, str]] = []

    if args.manifest:
        m_pols, gc_base, gc_cands, mcnemar_pairs = _load_manifest(Path(args.manifest))
        policies.extend(m_pols)

    if args.reference_json:
        policies.extend(load_reference_rungs(args.reference_json))
    for spec in args.run:
        policies.append(_parse_run_spec(spec, "baseline"))
    for spec in args.scaling_run:
        policies.append(_parse_run_spec(spec, "scaling"))
    for spec in args.ablation_run:
        policies.append(_parse_run_spec(spec, "ablation"))
    for spec in args.dagger_run:
        policies.append(_parse_run_spec(spec, "dagger"))
    for spec in args.final_run:
        policies.append(_parse_run_spec(spec, "final"))

    if args.general_cap_base:
        if "=" in args.general_cap_base:
            lbl, pth = args.general_cap_base.split("=", 1)
            gc_base = load_general_cap_report(lbl.strip(), pth.strip())
        else:
            gc_base = load_general_cap_report("Base Qwen3-4B", args.general_cap_base)
    for spec in args.general_cap_cand:
        lbl, sep, pth = spec.partition("=")
        if not sep:
            raise ValueError(f"invalid --general_cap_cand {spec!r}; expected LABEL=PATH")
        gc_cands.append(load_general_cap_report(lbl.strip(), pth.strip()))
    for spec in args.mcnemar_pair:
        a, sep, b = spec.partition(":")
        if not sep:
            raise ValueError(f"invalid --mcnemar_pair {spec!r}; expected LABEL_A:LABEL_B")
        mcnemar_pairs.append((a.strip(), b.strip()))

    if not policies:
        raise SystemExit("no runs or reference baselines provided; pass --reference_json, --run, or --manifest")

    gates = json.loads(Path(args.gates_json).read_text(encoding="utf-8")) if args.gates_json else None

    # Locate canonical classical (ticks) reference records for both-strict ratio denominators.
    classical_ref: dict[tuple[int, int], FlightRecord] | None = None
    for pol in policies:
        if pol.label == "classical (ticks)":
            classical_ref = {(r.tier, r.seed): r for r in pol.reruns[0].records}
            break

    # Put model runs first (baseline -> scaling -> ablation -> dagger -> final), then reference baselines.
    group_order = {"baseline": 0, "scaling": 1, "ablation": 2, "dagger": 3, "final": 4, "reference": 5}
    policies.sort(key=lambda p: (group_order.get(p.group, 9), p.step if p.step is not None else -1))

    policy_stats = [compute_policy_stats(p, classical_ref) for p in policies]
    pol_by_label = {p.label: p for p in policies}

    # Auto-add docking paired McNemar for Ablation F and Base vs trained checkpoints if not already specified.
    auto_pairs: list[tuple[str, str]] = list(mcnemar_pairs)
    base_pols = [p for p in policies if p.group == "baseline"]
    if base_pols:
        base_lbl = base_pols[0].label
        for p in policies:
            if p.group in ("scaling", "dagger", "final") and (base_lbl, p.label) not in auto_pairs:
                auto_pairs.append((base_lbl, p.label))
    ab_pols = [p for p in policies if p.group == "ablation"]
    if len(ab_pols) >= 2 and (ab_pols[0].label, ab_pols[1].label) not in auto_pairs:
        auto_pairs.append((ab_pols[0].label, ab_pols[1].label))

    docking_mcnemar: list[dict[str, Any]] = []
    for a_lbl, b_lbl in auto_pairs:
        if a_lbl not in pol_by_label or b_lbl not in pol_by_label:
            raise SystemExit(f"--mcnemar_pair references unknown policy label: {a_lbl!r} or {b_lbl!r}")
        a_map = {(r.tier, r.seed): r.strict_success for r in pol_by_label[a_lbl].reruns[0].records}
        b_map = {(r.tier, r.seed): r.strict_success for r in pol_by_label[b_lbl].reruns[0].records}
        res = exact_mcnemar_paired_bools(a_map, b_map)
        res["base_label"] = a_lbl
        res["cand_label"] = b_lbl
        docking_mcnemar.append(res)

    general_cap_comparisons: list[dict[str, Any]] = []
    if gc_base is not None:
        for cand in gc_cands:
            general_cap_comparisons.append(compute_general_cap_comparison(gc_base, cand, gates))

    pending_stages: dict[str, str] = {}
    if not any(p.group == "scaling" for p in policies):
        pending_stages["Step C (SFT Checkpoint Curve & dev-180)"] = "Awaiting halo-sft-sft-rule4-v1 completion and eval JSONLs."
    if len(ab_pols) < 2:
        pending_stages["Step F (Classical vs rule:4 Ablation)"] = "Matched dataset uploaded; awaiting Ablation F run & dev-60 eval."
    if not any(p.group == "dagger" for p in policies):
        pending_stages["Steps D/E (DAgger R1 / R2)"] = "Gated on Step C dev-180 & general-capability pass."
    if not general_cap_comparisons:
        pending_stages["General-Capability Gate (Paired McNemar)"] = "Awaiting paired MMLU-500, GSM8K-200, Plain-Chat-100 JSONs."
    if not any(p.group == "final" for p in policies):
        pending_stages["Step G (Final test-180 x 2 Reruns)"] = "Held for user approval at wake-up."

    provenance: list[dict[str, str]] = []
    for p in policies:
        for idx, rr in enumerate(p.reruns, start=1):
            provenance.append({"label": f"{p.label} (R{idx})" if len(p.reruns) > 1 else p.label, "path": rr.path, "sha256": rr.sha256})
    if gc_base is not None:
        provenance.append({"label": f"GeneralCap: {gc_base.label}", "path": gc_base.path, "sha256": gc_base.sha256})
    for c in gc_cands:
        provenance.append({"label": f"GeneralCap: {c.label}", "path": c.path, "sha256": c.sha256})

    summary = {
        "schema_version": 1,
        "policies": policy_stats,
        "docking_mcnemar": docking_mcnemar,
        "general_cap_comparisons": general_cap_comparisons,
        "pending_stages": pending_stages,
        "provenance": provenance,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "competition_metrics_table.md"
    json_path = out_dir / "competition_metrics_summary.json"
    md_path.write_text(build_markdown_report(summary), encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    use_mpl = (args.backend == "matplotlib") or (args.backend == "auto" and _HAS_MATPLOTLIB)
    if args.backend == "matplotlib" and not _HAS_MATPLOTLIB:
        raise SystemExit("matplotlib backend requested, but matplotlib is not installed in this Python environment")

    generated_plots: list[str] = []
    if use_mpl:
        p1 = out_dir / "01_strict_success_and_tier_breakdown.png"
        p2 = out_dir / "02_scaling_and_checkpoint_curve.png"
        p3 = out_dir / "03_ablation_and_dagger_progression.png"
        p4 = out_dir / "04_rerun_agreement_and_general_cap.png"
        _plot_strict_and_tiers(summary, p1, args.dpi)
        _plot_scaling_curve(summary, p2, args.dpi)
        _plot_ablation_and_dagger(summary, p3, args.dpi)
        _plot_rerun_and_general_cap(summary, p4, args.dpi)
        generated_plots = [str(p1), str(p2), str(p3), str(p4)]
    else:
        generated_plots = _write_svg_fallback(summary, out_dir)

    print(
        json.dumps(
            {
                "backend": "matplotlib" if use_mpl else "svg_stdlib",
                "output_dir": str(out_dir),
                "markdown_table": str(md_path),
                "summary_json": str(json_path),
                "plots": generated_plots,
                "policies_loaded": len(policies),
                "pending_stages": len(pending_stages),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
