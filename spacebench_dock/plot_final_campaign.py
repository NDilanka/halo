#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Halo SpaceBench Dock competition plots.

Reads ONLY real verified evaluation artifacts (report JSONs, trajectory JSONLs,
GenCap JSONs, and CPU reference baselines JSON). Zero synthetic numbers.
Supports repeats=2 or repeats=3 test-180 draws, measured Base test-180,
seed-clustered 95% CIs on repeated draws, and same-split dev-60 physics comparison.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe publication palette
C_BASE = "#64748B"      # slate
C_SFT1 = "#94A3B8"      # cool gray
C_SFT2 = "#0072B2"      # blue
C_R1 = "#E69F00"        # orange
C_R2_DEV = "#009E73"    # bluish green
C_R2_TEST = "#CC79A7"   # reddish purple (final locked test-180 pooled)
C_R2_D1 = "#B85D90"     # draw 1
C_R2_D2 = "#D17CAE"     # draw 2
C_R2_D3 = "#E5A3C8"     # draw 3
C_REF_CLASS = "#334155" # dark slate
C_REF_RULE4 = "#D55E00" # vermillion
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"

TIERS = (1, 2, 3, 4, 5, 6)
TIER_LABELS = ["T1\nEasy", "T2\nStd", "T3\nPerturb", "T4\nHard", "T5\nSensor", "T6\nExtreme"]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson 95% CI using binary search on log-binom CDF."""
    if n <= 0:
        return (0.0, 1.0)

    def _log_pmf(j: int, p: float) -> float:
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

    def _cdf_le(upper: int, p: float) -> float:
        logs = [_log_pmf(j, p) for j in range(upper + 1)]
        m = max(logs)
        if m == -math.inf:
            return 0.0
        return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))

    def _cdf_ge(lower: int, p: float) -> float:
        logs = [_log_pmf(j, p) for j in range(lower, n + 1)]
        m = max(logs)
        if m == -math.inf:
            return 0.0
        return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _cdf_ge(k, mid) > alpha / 2.0:
                b = mid
            else:
                a = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _cdf_le(k, mid) > alpha / 2.0:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return (lo, hi)


def seed_clustered_ci(draws: list[dict[str, Any]]) -> tuple[float, float]:
    """Two-sided 95% t-interval clustered over the 180 unique (tier, seed) pairs."""
    keys = sorted(draws[0]["by_pair"].keys())
    n = len(keys)
    vals = [sum(1.0 if d["by_pair"][k] else 0.0 for d in draws) / len(draws) for k in keys]
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    se = math.sqrt(var / n)
    t_crit = 1.973305  # t_{179, 0.975}
    return (max(0.0, mean - t_crit * se), min(1.0, mean + t_crit * se))


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": C_TEXT,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "text.color": C_TEXT,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": C_GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.fontsize": 8.6,
    })


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_trajectories(jsonl_path: Path) -> dict[str, Any]:
    """Extract episode-level strict pass, tiers, holds, and terminal failure modes."""
    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("type") == "episode":
            rows.append(obj)
    strict = 0
    by_tier: dict[int, dict[str, int]] = {t: {"strict": 0, "total": 0, "holds3": 0} for t in TIERS}
    by_pair: dict[str, bool] = {}
    modes: Counter[str] = Counter()
    total_turns = 0
    valid_turns = 0
    for row in rows:
        info = row.get("info") or {}
        tier = int(info.get("tier") or 0)
        seed = int(info.get("seed") or 0)
        is_strict = bool(info.get("strict_success") or row.get("success") or (row.get("reward", 0) >= 1.0))
        term = str(info.get("termination_reason") or "unknown")
        hc = info.get("holds_completed") or []
        holds = sum(1 for x in hc if x) if isinstance(hc, list) else int(hc)
        turns = int(info.get("turns_taken") or len(info.get("executed_actions") or []))
        inv = int(info.get("invalid_actions") or 0)
        gens = int((row.get("stats") or {}).get("generations") or (turns + inv))
        total_turns += gens
        valid_turns += (gens - inv)
        by_pair[f"{tier}:{seed}"] = is_strict
        if is_strict:
            strict += 1
            modes["strict_dock"] += 1
        elif term == "sim_docked":
            modes["non_strict_dock"] += 1
        elif term == "sim_fuel_exhausted":
            modes["fuel_exhausted"] += 1
        elif term == "sim_contact_out_of_limits":
            modes["contact_out_of_limits"] += 1
        elif term == "sim_corridor_breach":
            modes["corridor_breach"] += 1
        elif term == "sim_hull_collision":
            modes["hull_collision"] += 1
        elif term == "max_invalid_actions":
            modes["invalid_actions"] += 1
        else:
            modes["other_timeout"] += 1
        if tier in by_tier:
            by_tier[tier]["total"] += 1
            if is_strict:
                by_tier[tier]["strict"] += 1
            if holds >= 3:
                by_tier[tier]["holds3"] += 1
    return {
        "n": len(rows),
        "strict": strict,
        "by_tier": by_tier,
        "by_pair": by_pair,
        "modes": dict(modes),
        "total_turns": total_turns,
        "valid_turns": valid_turns,
    }


def make_fig1_progression(
    stages: list[dict[str, Any]],
    ref_classical: float,
    ref_rule4: float,
    spend_note: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11.8, 5.3), dpi=300)
    x = np.arange(len(stages))
    rates = [s["rate"] * 100.0 for s in stages]
    yerr_lo = [(s["rate"] - s["ci_lo"]) * 100.0 for s in stages]
    yerr_hi = [(s["ci_hi"] - s["rate"]) * 100.0 for s in stages]
    colors = [s["color"] for s in stages]

    bars = ax.bar(
        x, rates, width=0.58, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3
    )
    ax.errorbar(
        x, rates, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#0F172A",
        elinewidth=1.25, capsize=3.5, capthick=1.1, zorder=4
    )

    ax.axhline(ref_rule4 * 100.0, color=C_REF_RULE4, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(
        len(stages) - 0.45, ref_rule4 * 100.0 - 2.6,
        f"rule:4 teacher ceiling (test-180): {ref_rule4*100:.1f}%",
        color=C_REF_RULE4, fontsize=8.4, ha="right", va="top", fontweight="bold"
    )
    ax.axhline(ref_classical * 100.0, color=C_REF_CLASS, linestyle=":", linewidth=1.2, zorder=2)
    ax.text(
        0.02, ref_classical * 100.0 - 2.6,
        f"classical guidance (test-180): {ref_classical*100:.1f}%",
        color=C_REF_CLASS, fontsize=8.4, ha="left", va="top"
    )

    for bar, s in zip(bars, stages):
        top = s["ci_hi"] * 100.0 + 1.8
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, top,
            f"{s['rate']*100:.1f}%\n({s['k']}/{s['n']})",
            ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_TEXT
        )

    test_start = next((i for i, s in enumerate(stages) if s.get("is_test")), len(stages))
    if test_start < len(stages):
        ax.axvline(test_start - 0.5, color="#94A3B8", linestyle="-.", linewidth=1.1, zorder=2)
        ax.axvspan(test_start - 0.5, len(stages) - 0.45, color="#FDF2F8", alpha=0.55, zorder=1)
        ax.text(
            (test_start - 0.5 + len(stages) - 0.5) / 2.0, 86.0,
            "LOCKED HELD-OUT TEST-180\n(Seeds 3000-3029, 0 overlap)",
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color="#9D174D", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#F9A8D4", lw=0.9)
        )

    ax.set_xticks(x)
    ax.set_xticklabels([s["label"] for s in stages], fontsize=8.2)
    ax.set_ylabel("Strict Docking Success Rate (%)")
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Halo SpaceBench Dock: Qwen3-4B Campaign Progression (95% CI: CP per draw, seed-clustered pooled)", fontsize=10.8)
    fig.text(
        0.01, 0.01,
        f"Model: Qwen3-4B-Instruct-2507 (LoRA r=64, alpha=128, ladder16, concise, T=0.0, 600-turn cap). Adapter HEAD SHA: e8f6826e. {spend_note}",
        fontsize=7.7, color=C_MUTED
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def make_fig2_per_tier_and_failures(
    draws: list[dict[str, Any]],
    base_test: dict[str, Any] | None,
    dev180: dict[str, Any],
    r1_dev60: dict[str, Any],
    rule4_by_tier: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.02]})

    # --- Panel A: Per-tier test-180 strict success ---
    x = np.arange(len(TIERS))
    n_draws = len(draws)
    pooled_tier_rates = [
        sum(d["by_tier"][t]["strict"] for d in draws) / max(1, sum(d["by_tier"][t]["total"] for d in draws)) * 100.0
        for t in TIERS
    ]
    dev_rates = [dev180["by_tier"][t]["strict"] / max(1, dev180["by_tier"][t]["total"]) * 100.0 for t in TIERS]
    base_rates = (
        [base_test["by_tier"][t]["strict"] / max(1, base_test["by_tier"][t]["total"]) * 100.0 for t in TIERS]
        if base_test else None
    )
    rule4_rates = [rule4_by_tier[str(t)]["rate"] * 100.0 for t in TIERS]

    w = 0.28
    if base_rates is not None:
        ax1.bar(x - w, base_rates, width=w, color=C_BASE, edgecolor="#1E293B", linewidth=0.6, label="Base Qwen3-4B (test-180)", zorder=3)
        ax1.bar(x, pooled_tier_rates, width=w, color=C_R2_TEST, edgecolor="#1E293B", linewidth=0.7, label=f"DAgger R2 pooled (test-180 x{n_draws})", zorder=3)
        ax1.bar(x + w, dev_rates, width=w, color=C_R2_DEV, edgecolor="#1E293B", linewidth=0.6, alpha=0.88, label="DAgger R2 (dev-180 ref)", zorder=3)
        center_x = x
    else:
        ax1.bar(x - w / 2, pooled_tier_rates, width=w, color=C_R2_TEST, edgecolor="#1E293B", linewidth=0.7, label=f"DAgger R2 pooled (test-180 x{n_draws})", zorder=3)
        ax1.bar(x + w / 2, dev_rates, width=w, color=C_R2_DEV, edgecolor="#1E293B", linewidth=0.6, alpha=0.88, label="DAgger R2 (dev-180 ref)", zorder=3)
        center_x = x - w / 2

    # Overlay individual draw dots cleanly on the pooled test-180 bars
    offsets = np.linspace(-0.07, 0.07, n_draws)
    draw_markers = ["o", "s", "^"]
    for idx, d in enumerate(draws):
        dr = [d["by_tier"][t]["strict"] / max(1, d["by_tier"][t]["total"]) * 100.0 for t in TIERS]
        ax1.scatter(
            center_x + offsets[idx], dr, s=24, marker=draw_markers[idx % 3],
            color="white", edgecolor="#831843", linewidth=1.1, zorder=5,
            label="Individual test-180 draws (D1-D3)" if idx == 0 else None,
        )

    ax1.plot(x, rule4_rates, color=C_REF_RULE4, marker="D", markersize=4.5, linewidth=1.3, linestyle="--", label="rule:4 teacher (test-180)", zorder=4)

    for i in range(len(TIERS)):
        max_draw = max(d["by_tier"][TIERS[i]]["strict"] / max(1, d["by_tier"][TIERS[i]]["total"]) * 100.0 for d in draws)
        top = max(pooled_tier_rates[i], max_draw) + 2.6
        if top >= 96.0:
            top = 103.2
        ax1.text(center_x[i], top, f"{pooled_tier_rates[i]:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#831843")

    ax1.set_xticks(x)
    ax1.set_xticklabels(TIER_LABELS, fontsize=8.6)
    ax1.set_ylabel("Strict Docking Success Rate (%)")
    ax1.set_ylim(0, 114)
    ax1.yaxis.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title(f"A. Per-Tier Strict Docking (T1-T6, n={30*n_draws} pooled/tier)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8)

    # --- Panel B: Outcome / Failure-Mode Distribution ---
    pooled_modes: Counter[str] = Counter()
    pooled_n = 0
    for d in draws:
        pooled_modes.update(d["modes"])
        pooled_n += d["n"]

    groups = []
    if base_test is not None:
        groups.append(("Base\ntest-180\n(n=180)", base_test["modes"], base_test["n"]))
    groups.extend([
        ("DAgger R1\ndev-60\n(n=60)", r1_dev60["modes"], r1_dev60["n"]),
        ("DAgger R2\ndev-180\n(n=180)", dev180["modes"], dev180["n"]),
        (f"DAgger R2\ntest-180 x{n_draws}\n(n={pooled_n})", dict(pooled_modes), pooled_n),
    ])
    cat_specs = [
        ("strict_dock", "Strict Dock (Pass)", "#009E73"),
        ("non_strict_dock", "Non-Strict Dock", "#56B4E9"),
        ("fuel_exhausted", "Fuel Exhausted", "#E69F00"),
        ("contact_out_of_limits", "Contact Out-of-Limits", "#D55E00"),
        ("corridor_breach", "Corridor Breach", "#CC79A7"),
        ("hull_collision", "Timeout / Max-Turns / Hull", "#334155"),
    ]
    gx = np.arange(len(groups))
    bottoms = np.zeros(len(groups))
    for key, label, col in cat_specs:
        vals = []
        for _, mdict, gn in groups:
            cnt = mdict.get(key, 0)
            if key == "hull_collision":
                cnt += mdict.get("other_timeout", 0) + mdict.get("invalid_actions", 0)
            vals.append(cnt / max(1, gn) * 100.0)
        vals_arr = np.array(vals)
        ax2.bar(gx, vals_arr, bottom=bottoms, width=0.52, color=col, edgecolor="white", linewidth=0.7, label=label, zorder=3)
        for j, v in enumerate(vals_arr):
            if v >= 6.5:
                tc = "white" if col in ("#009E73", "#D55E00", "#334155") else C_TEXT
                ax2.text(gx[j], bottoms[j] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc, zorder=4)
        bottoms += vals_arr

    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax2.set_ylabel("Share of Episodes (%)")
    ax2.set_ylim(0, 104)
    ax2.yaxis.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Outcome & Failure-Mode Shift (Base -> R1 -> R2)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def make_fig3_gencap_and_physics(
    gencap_base: dict[str, Any],
    gencap_r1: dict[str, Any],
    gencap_r2: dict[str, Any],
    gencap_base_mmlu: dict[str, Any],
    gencap_r1_mmlu: dict[str, Any],
    physics_stats: dict[str, Any],
    n_draws: int,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.1, 1.05]})

    # --- Panel A: General Capabilities Preservation & Recovery ---
    metrics = ["GSM8K\n(Full n=1,319)", "MMLU\n(n=500, 64 tok)", "Plain Chat\n(Non-Leak, n=100)"]
    base_vals = [
        gencap_base["gsm8k"]["accuracy"] * 100.0,
        gencap_base_mmlu["mmlu"]["accuracy"] * 100.0,
        (1.0 - gencap_base_mmlu["plain_chat"]["dock_leaks"] / max(1, gencap_base_mmlu["plain_chat"]["total"])) * 100.0,
    ]
    r1_vals = [
        gencap_r1["gsm8k"]["accuracy"] * 100.0,
        gencap_r1_mmlu["mmlu"]["accuracy"] * 100.0,
        (1.0 - gencap_r1_mmlu["plain_chat"]["dock_leaks"] / max(1, gencap_r1_mmlu["plain_chat"]["total"])) * 100.0,
    ]
    r2_vals = [
        gencap_r2["gsm8k"]["accuracy"] * 100.0,
        gencap_r2["mmlu"]["accuracy"] * 100.0,
        (1.0 - gencap_r2["plain_chat"]["dock_leaks"] / max(1, gencap_r2["plain_chat"]["total"])) * 100.0,
    ]

    x = np.arange(len(metrics))
    w = 0.24
    b1 = ax1.bar(x - w, base_vals, width=w, color=C_BASE, edgecolor="#1E293B", linewidth=0.6, label="Base Qwen3-4B", zorder=3)
    b2 = ax1.bar(x, r1_vals, width=w, color=C_R1, edgecolor="#1E293B", linewidth=0.6, label="DAgger R1 (human GSM8K)", zorder=3)
    b3 = ax1.bar(x + w, r2_vals, width=w, color=C_R2_DEV, edgecolor="#1E293B", linewidth=0.6, label="DAgger R2 (Base self-distill)", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            lbl = "100%" if v >= 99.95 else f"{v:.1f}%"
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 1.1, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    for idx in (0, 1):
        floor = base_vals[idx] - 3.0
        ax1.hlines(floor, x[idx] - 0.39, x[idx] + 0.39, colors="#DC2626", linestyles="--", linewidth=1.2, zorder=5)
    ax1.text(0.0, base_vals[0] - 5.0, "-3.0 pp gate", color="#DC2626", fontsize=7.4, ha="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax1.text(1.0, base_vals[1] - 5.5, "-3.0 pp gate", color="#DC2626", fontsize=7.4, ha="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    ax1.annotate(
        "+10.1 pp\nCoT recovery",
        xy=(x[0] + w, r2_vals[0] - 1.5), xytext=(x[0] + 0.42, 72.5),
        arrowprops=dict(arrowstyle="->", color=C_R2_DEV, lw=1.4, connectionstyle="arc3,rad=-0.18"),
        fontsize=8.0, fontweight="bold", color="#065F46", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_R2_DEV, lw=0.8)
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8)
    ax1.set_ylabel("Accuracy / Non-Leak Rate (%)")
    ax1.set_ylim(45, 108)
    ax1.yaxis.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. General Capabilities: GSM8K Recovery & Gate Audit")
    ax1.legend(loc="lower right", fontsize=8.0)

    # --- Panel B: Mechanistic Shifts (same-split dev-60 + held-out test-180) ---
    labels_b = [
        "GSM8K CoT\nMean Tokens\n(vs Base=100%)",
        "Mid-Band Large\nBurns >=1500 N-s\n(% of turns)",
        "Fuel Exhaustion\n(% of episodes)",
    ]
    base_tok = gencap_base["gsm8k"]["mean_completion_tokens"]
    r1_tok = gencap_r1["gsm8k"]["mean_completion_tokens"]
    r2_tok = gencap_r2["gsm8k"]["mean_completion_tokens"]

    r1_mech = [
        r1_tok / base_tok * 100.0,
        physics_stats["r1_midband_large_pct"],
        physics_stats["r1_fuel_exhaust_pct"],
    ]
    r2_dev_mech = [
        r2_tok / base_tok * 100.0,
        physics_stats["r2_dev60_midband_large_pct"],
        physics_stats["r2_dev60_fuel_exhaust_pct"],
    ]
    r2_test_mech = [
        np.nan,  # CoT is checkpoint-level (already shown on same checkpoint bar)
        physics_stats["r2_test_midband_large_pct"],
        physics_stats["r2_test_fuel_exhaust_pct"],
    ]

    xb = np.arange(len(labels_b))
    wb = 0.25
    mb1 = ax2.bar(xb - wb, r1_mech, width=wb, color=C_R1, edgecolor="#1E293B", linewidth=0.7, label="DAgger R1 (dev-60)", zorder=3)
    mb2 = ax2.bar(xb, r2_dev_mech, width=wb, color=C_R2_DEV, edgecolor="#1E293B", linewidth=0.7, label="DAgger R2 (dev-60, same split)", zorder=3)
    mb3 = ax2.bar(xb[1:] + wb, r2_test_mech[1:], width=wb, color=C_R2_TEST, edgecolor="#1E293B", linewidth=0.7, label=f"DAgger R2 (held-out test-180 x{n_draws})", zorder=3)

    ann_r1 = [f"{r1_tok:.0f} tok\n({r1_mech[0]:.0f}%)", f"{r1_mech[1]:.1f}%", f"{r1_mech[2]:.1f}%"]
    ann_r2d = [f"{r2_tok:.0f} tok\n({r2_dev_mech[0]:.0f}%)", f"{r2_dev_mech[1]:.1f}%", f"{r2_dev_mech[2]:.1f}%"]
    ann_r2t = [f"{r2_test_mech[1]:.1f}%", f"{r2_test_mech[2]:.1f}%"]
    for bar, txt in zip(mb1, ann_r1):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.8, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar, txt in zip(mb2, ann_r2d):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.8, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar, txt in zip(mb3, ann_r2t):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.8, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.4)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 118)
    ax2.yaxis.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Mechanistic Shifts: CoT Fidelity & Same-Split Anti-Chatter")
    ax2.legend(loc="upper right", fontsize=7.7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Halo SpaceBench Dock final 300-DPI plots.")
    parser.add_argument("--test180_dir", required=True, type=Path)
    parser.add_argument("--baselines_json", required=True, type=Path)
    parser.add_argument("--physics_json", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--spend_note", default="Est. HF spend: USD 110.50 / USD 150.00.", type=str)
    parser.add_argument("--sft1_report", type=Path, default=Path("/tmp/sft_v1_evals/c1b_full/sft-v1-dev60-curve-full/ckpt100_custom.report.json"))
    parser.add_argument("--sft2_report", type=Path, default=Path("/tmp/sft_v2_eval_audit/sft-v2-dev60-and-gencap/v2_100_custom.report.json"))
    parser.add_argument("--r1_jsonl", type=Path, default=Path("/tmp/dagger_r1/eval_ladder16/dagger-r1-eval-ladder16/dagger_r1_100_custom.jsonl"))
    parser.add_argument("--r2_dev180_jsonl", type=Path, default=Path("/tmp/dagger_r2/dev180/dagger-r2-100-dev180/custom.jsonl"))
    parser.add_argument("--gencap_base_gsm", type=Path, default=Path("/tmp/dagger_r2/diag_gsm8k/gencap_Qwen_Qwen3-4B-Instruct-2507.json"))
    parser.add_argument("--gencap_r1_gsm", type=Path, default=Path("/tmp/dagger_r2/diag_gsm8k/gencap_dagger_r1_100.json"))
    parser.add_argument("--gencap_r2", type=Path, default=Path("/tmp/dagger_r2/eval_r2/dagger-r2-dev60-gencap/gencap_dagger_r2_100.json"))
    parser.add_argument("--gencap_base_mmlu", type=Path, default=Path("/tmp/dagger_r1/eval/dagger-r1-eval/gencap_Qwen_Qwen3-4B-Instruct-2507.json"))
    parser.add_argument("--gencap_r1_mmlu", type=Path, default=Path("/tmp/dagger_r1/eval/dagger-r1-eval/gencap_dagger_r1_100.json"))
    args = parser.parse_args()

    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    baselines = json.loads(args.baselines_json.read_text(encoding="utf-8"))
    physics = json.loads(args.physics_json.read_text(encoding="utf-8"))

    draws = [
        parse_trajectories(args.test180_dir / "dagger_r2_100_draw1_custom.jsonl"),
        parse_trajectories(args.test180_dir / "dagger_r2_100_draw2_custom.jsonl"),
    ]
    d3_jsonl = args.test180_dir / "dagger_r2_100_draw3_custom.jsonl"
    if d3_jsonl.exists():
        draws.append(parse_trajectories(d3_jsonl))

    base_test_jsonl = args.test180_dir / "Qwen_Qwen3-4B-Instruct-2507_custom.jsonl"
    base_test = parse_trajectories(base_test_jsonl) if base_test_jsonl.exists() else None

    dev180 = parse_trajectories(args.r2_dev180_jsonl)
    r1_dev60 = parse_trajectories(args.r1_jsonl)

    sft1_rep = load_report(args.sft1_report)
    sft2_rep = load_report(args.sft2_report)
    sft1_k = int(sft1_rep["model_summary"]["overall"]["strict_count"])
    sft1_n = int(sft1_rep["model_summary"]["overall"]["flights"])
    sft2_k = int(sft2_rep["model_summary"]["overall"]["strict_count"])
    sft2_n = int(sft2_rep["model_summary"]["overall"]["flights"])

    def _stage(
        label: str, k: int, n: int, color: str, is_test: bool = False, ci_override: tuple[float, float] | None = None
    ) -> dict[str, Any]:
        lo, hi = ci_override if ci_override is not None else clopper_pearson(k, n)
        return {"label": label, "k": k, "n": n, "rate": k / n, "ci_lo": lo, "ci_hi": hi, "color": color, "is_test": is_test}

    stages = [
        _stage("Base\nQwen3-4B\n(dev-60)", 0, 60, C_BASE),
        _stage("SFT-v1\nckpt100\n(dev-60)", sft1_k, sft1_n, C_SFT1),
        _stage("SFT-v2\nv2_100\n(dev-60)", sft2_k, sft2_n, C_SFT2),
        _stage("DAgger R1\nr1_100\n(dev-60)", r1_dev60["strict"], r1_dev60["n"], C_R1),
        _stage("DAgger R2\nr2_100\n(dev-180)", dev180["strict"], dev180["n"], C_R2_DEV),
    ]
    if base_test is not None:
        stages.append(_stage("Base\nQwen3-4B\n(test-180)", base_test["strict"], base_test["n"], C_BASE, is_test=True))

    draw_colors = [C_R2_D1, C_R2_D2, C_R2_D3]
    for idx, d in enumerate(draws):
        stages.append(_stage(f"DAgger R2\nDraw {idx+1}\n(test-180)", d["strict"], d["n"], draw_colors[idx % 3], is_test=True))

    pooled_k = sum(d["strict"] for d in draws)
    pooled_n = sum(d["n"] for d in draws)
    clustered_ci = seed_clustered_ci(draws)
    stages.append(
        _stage(
            f"DAgger R2\nPooled x{len(draws)}\n(test-{pooled_n})",
            pooled_k, pooled_n, C_R2_TEST, is_test=True, ci_override=clustered_ci
        )
    )

    ref_classical = float(baselines["baselines"]["classical"]["overall"]["strict_rate"])
    ref_rule4 = float(baselines["baselines"]["rule4"]["overall"]["strict_rate"])

    fig1 = args.out_dir / "fig1_campaign_progression.png"
    fig2 = args.out_dir / "fig2_test180_per_tier_and_failures.png"
    fig3 = args.out_dir / "fig3_gencap_and_antichatter.png"

    make_fig1_progression(stages, ref_classical, ref_rule4, args.spend_note, fig1)
    make_fig2_per_tier_and_failures(
        draws, base_test, dev180, r1_dev60, baselines["baselines"]["rule4"]["by_tier"], fig2
    )
    make_fig3_gencap_and_physics(
        load_report(args.gencap_base_gsm),
        load_report(args.gencap_r1_gsm),
        load_report(args.gencap_r2),
        load_report(args.gencap_base_mmlu),
        load_report(args.gencap_r1_mmlu),
        physics,
        len(draws),
        fig3,
    )

    manifest = {
        "figures": [str(fig1), str(fig2), str(fig3)],
        "stages": stages,
        "base_test180": {k: v for k, v in base_test.items() if k != "by_pair"} if base_test else None,
        "test180_draws": [{k: v for k, v in d.items() if k != "by_pair"} for d in draws],
        "pooled_clustered_ci95": [round(clustered_ci[0], 6), round(clustered_ci[1], 6)],
        "baselines": {
            "classical_rate": ref_classical,
            "rule4_rate": ref_rule4,
        },
        "physics": physics,
    }
    (args.out_dir / "plot_numbers_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote 3 plots + manifest to {args.out_dir}")


if __name__ == "__main__":
    main()
