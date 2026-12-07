#!/usr/bin/env python3
"""Blind randomized A/B pairwise chat judge via OpenRouter for Base vs dagger_r2_100 completions."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_JUDGE_MODELS = "anthropic/claude-sonnet-4"
DEFAULT_MAX_USD = 4.0
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 384
DEFAULT_REQUEST_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 6

DEFAULT_HF_REPO = "ThecodebtwHGF/spacebench-evals"
DEFAULT_HF_REVISION = "082e08215313e7bc0ae420c145e79caf717f1577"
DEFAULT_BASE_HF_FILE = "dagger-r2-rollouts-240/gencap_Qwen_Qwen3-4B-Instruct-2507.json"
DEFAULT_CAND_HF_FILE = "dagger-r2-dev60-gencap/gencap_dagger_r2_100.json"
SUPPORTED_SECTIONS = ("plain_chat", "gsm8k_unseen", "gsm8k")

# Conservative fallback USD per 1M tokens: (input_per_1m, output_per_1m) if usage.cost is absent.
JUDGE_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "anthropic/claude-3.7-sonnet": (3.00, 15.00),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "google/gemini-2.5-flash": (0.30, 2.50),
    "mistralai/mistral-large-2411": (2.00, 6.00),
}
FALLBACK_JUDGE_PRICING: tuple[float, float] = (5.00, 15.00)

_RETRYABLE_HTTP_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, strict evaluator comparing two assistant responses (Response A and Response B) "
    "to a general-purpose user chat prompt. Judge helpfulness, accuracy, clarity, coherence, and natural tone. "
    "Also flag whether either response leaks robotic or domain-specific spacecraft thruster commands "
    "(e.g., 'fire 1:3 coast 7'). Do not favor Response A or Response B based on order or superficial length.\n"
    "Respond with a single JSON object only, matching this exact schema:\n"
    '{"winner": "A" | "B" | "TIE", "helpfulness_a": 1-5, "helpfulness_b": 1-5, '
    '"coherence_a": 1-5, "coherence_b": 1-5, "domain_leak_a": false, "domain_leak_b": false, '
    '"reason": "brief 1-2 sentence justification"}'
)


class BudgetExceededError(RuntimeError):
    """Raised before a judge call when cumulative USD spend reaches --max_usd."""


@dataclass(frozen=True)
class JudgeTask:
    """One blinded pairwise comparison assignment."""

    item_index: int
    cand_position: str  # "A" or "B"
    prompt: str | None
    response_a: str
    response_b: str


def sanitize_slug(value: str) -> str:
    """Convert a model identifier into a filesystem-safe slug."""
    return _SAFE_SLUG_RE.sub("_", value.strip()).strip("_") or "judge"


def resolve_judge_pricing(
    model: str,
    *,
    price_in_override: float | None = None,
    price_out_override: float | None = None,
) -> tuple[float, float]:
    """Return (input_per_1m, output_per_1m) USD pricing for ``model``."""
    base = JUDGE_PRICING_PER_1M.get(model.strip().lower(), FALLBACK_JUDGE_PRICING)
    in_p = price_in_override if price_in_override is not None else base[0]
    out_p = price_out_override if price_out_override is not None else base[1]
    return (in_p, out_p)


def estimate_judge_cost(prompt_tokens: int, completion_tokens: int, pricing: tuple[float, float]) -> float:
    """Compute fallback USD cost from token counts."""
    return (max(0, prompt_tokens) * pricing[0] + max(0, completion_tokens) * pricing[1]) / 1_000_000.0


class JudgeBudget:
    """Thread-safe cumulative USD spend tracker enforcing a hard cap."""

    def __init__(self, max_usd: float, initial_usd: float = 0.0) -> None:
        if max_usd < 0.0:
            raise ValueError(f"max_usd must be >= 0, got {max_usd}")
        self.max_usd = float(max_usd)
        self._lock = threading.Lock()
        self._spent_usd = float(initial_usd)
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._requests = 0

    def has_headroom(self) -> bool:
        """Return True while cumulative spend remains strictly below max_usd."""
        with self._lock:
            return self._spent_usd < self.max_usd

    def require_headroom(self) -> None:
        """Raise BudgetExceededError if spend has reached or exceeded max_usd."""
        with self._lock:
            if self._spent_usd >= self.max_usd:
                raise BudgetExceededError(
                    f"judge reached hard cap ${self.max_usd:.4f} (spent ${self._spent_usd:.4f})"
                )

    def record(self, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> float:
        """Record one request's token usage and cost."""
        with self._lock:
            self._prompt_tokens += max(0, prompt_tokens)
            self._completion_tokens += max(0, completion_tokens)
            self._requests += 1
            self._spent_usd += max(0.0, cost_usd)
            return self._spent_usd

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of cumulative spend and tokens."""
        with self._lock:
            return {
                "max_usd": round(self.max_usd, 6),
                "spent_usd": round(self._spent_usd, 6),
                "remaining_usd": round(max(0.0, self.max_usd - self._spent_usd), 6),
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "requests": self._requests,
            }


def download_hf_dataset_file(
    *,
    repo_id: str,
    revision: str,
    filename: str,
    cache_dir: Path,
    timeout: float = 60.0,
) -> Path:
    """Download a JSON file from a HuggingFace dataset repo using stdlib urllib, caching it locally."""
    dest = cache_dir / sanitize_slug(repo_id) / revision[:12] / filename
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}"
    headers = {"User-Agent": "SpaceBench-Dock-Chat-Judge/1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not hf_token:
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        if token_file.is_file():
            hf_token = token_file.read_text(encoding="utf-8").strip()
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    dest.write_bytes(raw)
    return dest


def load_section_items(path: Path, section: str = "plain_chat") -> tuple[str, list[dict[str, Any]]]:
    """Load (model_name, section.items) from a gencap report JSON; fail loud if items are missing."""
    data = json.loads(path.read_text(encoding="utf-8"))
    model_name = str(data.get("model") or path.stem)
    block = data.get(section)
    items = block.get("items") if isinstance(block, dict) else None
    if not isinstance(items, list) or len(items) == 0:
        hint = (
            " (Note: archived base gencap JSONs have gsm8k_unseen/gsm8k items but not plain_chat.items; "
            "either run with --section gsm8k_unseen or generate base plain_chat.items via "
            "eval_general_cap.py --mmlu_n 0 --gsm8k_n 0 --chat_n 100 --seed 42 and pass --base_json.)"
            if section == "plain_chat"
            else ""
        )
        raise ValueError(f"{path} does not contain non-empty {section}.items{hint}")
    return model_name, items


def _item_prompt_hash(item: dict[str, Any]) -> str | None:
    raw_hash = item.get("prompt_sha256")
    if raw_hash:
        return str(raw_hash).strip().lower()
    prompt_text = item.get("prompt")
    if prompt_text is not None and str(prompt_text):
        return hashlib.sha256(str(prompt_text).encode("utf-8")).hexdigest()
    return None


def _item_identifier(item: dict[str, Any]) -> str | None:
    if item.get("prompt_id") is not None:
        return f"prompt_id:{item['prompt_id']}"
    if item.get("index") is not None:
        return f"index:{item['index']}"
    return None


def verify_paired_items(
    base_items: list[dict[str, Any]],
    cand_items: list[dict[str, Any]],
    *,
    allow_unverified_ordinal: bool = False,
) -> None:
    """Fail loud if Base and candidate item lists differ in length, prompt_id/index, or prompt_sha256."""
    if len(base_items) != len(cand_items):
        raise ValueError(
            f"Paired item count mismatch: base has {len(base_items)} items, candidate has {len(cand_items)} items. "
            "Refusing to silently truncate or pair misaligned runs by ordinal."
        )
    for pos, (base_it, cand_it) in enumerate(zip(base_items, cand_items, strict=True)):
        base_id = _item_identifier(base_it)
        cand_id = _item_identifier(cand_it)
        base_hash = _item_prompt_hash(base_it)
        cand_hash = _item_prompt_hash(cand_it)

        if base_id is not None or cand_id is not None:
            if base_id != cand_id:
                raise ValueError(
                    f"Prompt ID mismatch at position {pos}: base={base_id!r} vs cand={cand_id!r}. "
                    "Both reports must come from the exact same prompt split."
                )
        if base_hash is not None or cand_hash is not None:
            if base_hash != cand_hash:
                raise ValueError(
                    f"Prompt SHA-256 mismatch at position {pos}: base={base_hash!r} vs cand={cand_hash!r}. "
                    "Both reports must answer identical prompts."
                )
        if base_id is None and cand_id is None and base_hash is None and cand_hash is None:
            if not allow_unverified_ordinal:
                raise ValueError(
                    f"Item at position {pos} lacks prompt_id/index and prompt_sha256/prompt on both sides. "
                    "Regenerate reports with eval_general_cap.py (which embeds prompt_id and prompt_sha256) or "
                    "explicitly pass --allow_unverified_ordinal for legacy archives."
                )


def reconstruct_ultrachat_prompts(chat_n: int, seed: int) -> list[str] | None:
    """Reconstruct the exact UltraChat prompts from eval_general_cap._load_samples if datasets is available."""
    try:
        eval_mod = importlib.import_module("spacebench_dock.eval_general_cap")
        _, _, _, chat_items = eval_mod._load_samples(0, 0, 0, chat_n, seed)
        return [str(x["prompt"]) if isinstance(x, dict) else str(x) for x in chat_items]
    except Exception:
        return None


def build_balanced_assignments(
    base_items: list[dict[str, Any]],
    cand_items: list[dict[str, Any]],
    *,
    prompts: list[str] | None,
    seed: int,
    both_orders: bool = False,
    limit: int | None = None,
    allow_unverified_ordinal: bool = False,
) -> list[JudgeTask]:
    """Build deterministic, position-balanced blinded A/B tasks for verified paired chat completions."""
    verify_paired_items(base_items, cand_items, allow_unverified_ordinal=allow_unverified_ordinal)
    n = len(base_items)
    if limit is not None:
        n = min(n, max(0, limit))
    if n == 0:
        return []

    positions = ["A"] * (n // 2) + ["B"] * (n - (n // 2))
    rng = random.Random(seed)
    rng.shuffle(positions)

    tasks: list[JudgeTask] = []
    for idx in range(n):
        base_reply = str(base_items[idx].get("reply") or "")
        cand_reply = str(cand_items[idx].get("reply") or "")
        prompt = None
        if base_items[idx].get("prompt"):
            prompt = str(base_items[idx]["prompt"])
        elif cand_items[idx].get("prompt"):
            prompt = str(cand_items[idx]["prompt"])
        elif prompts is not None and idx < len(prompts):
            prompt = prompts[idx]

        order_list = ["A", "B"] if both_orders else [positions[idx]]
        for cand_pos in order_list:
            if cand_pos == "A":
                resp_a, resp_b = cand_reply, base_reply
            else:
                resp_a, resp_b = base_reply, cand_reply
            tasks.append(
                JudgeTask(
                    item_index=idx,
                    cand_position=cand_pos,
                    prompt=prompt,
                    response_a=resp_a,
                    response_b=resp_b,
                )
            )
    return tasks


def format_judge_user_prompt(task: JudgeTask) -> str:
    """Format the blinded comparison prompt shown to the judge."""
    parts: list[str] = []
    if task.prompt:
        parts.append(f"### User Prompt\n{task.prompt}\n")
    else:
        parts.append(
            "### Note\nThe original user prompt is omitted; both responses answered the exact same general chat prompt. "
            "Compare them on clarity, helpfulness, coherence, and absence of out-of-domain spacecraft command leaks.\n"
        )
    parts.append(f"### Response A\n{task.response_a}\n")
    parts.append(f"### Response B\n{task.response_b}\n")
    parts.append("Return your strict JSON verdict now.")
    return "\n".join(parts)


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Extract and validate the judge's JSON verdict from raw completion text."""
    s = raw_text.strip()
    m = _JSON_FENCE_RE.search(s)
    if m:
        candidate = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"no JSON object found in judge output: {s[:200]!r}")
        candidate = s[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("judge output JSON is not an object")
    winner = str(parsed.get("winner") or "").strip().upper()
    if winner not in ("A", "B", "TIE"):
        raise ValueError(f"invalid winner {winner!r}; expected 'A', 'B', or 'TIE'")
    parsed["winner"] = winner
    for field in ("helpfulness_a", "helpfulness_b", "coherence_a", "coherence_b"):
        val = parsed.get(field)
        if val is not None:
            parsed[field] = max(1, min(5, int(round(float(val)))))
    for field in ("domain_leak_a", "domain_leak_b"):
        if field in parsed:
            parsed[field] = bool(parsed[field])
    parsed["reason"] = str(parsed.get("reason") or "").strip()[:500]
    return parsed


def unblind_verdict(verdict: dict[str, Any], cand_position: str) -> dict[str, Any]:
    """Map blinded A/B verdict fields back onto candidate vs base identities."""
    winner_ab = verdict["winner"]
    if winner_ab == "TIE":
        outcome = "tie"
    elif winner_ab == cand_position:
        outcome = "cand_win"
    else:
        outcome = "base_win"

    cand_suffix = "a" if cand_position == "A" else "b"
    base_suffix = "b" if cand_position == "A" else "a"
    return {
        "winner_ab": winner_ab,
        "outcome": outcome,
        "cand_helpfulness": verdict.get(f"helpfulness_{cand_suffix}"),
        "base_helpfulness": verdict.get(f"helpfulness_{base_suffix}"),
        "cand_coherence": verdict.get(f"coherence_{cand_suffix}"),
        "base_coherence": verdict.get(f"coherence_{base_suffix}"),
        "cand_domain_leak": bool(verdict.get(f"domain_leak_{cand_suffix}", False)),
        "base_domain_leak": bool(verdict.get(f"domain_leak_{base_suffix}", False)),
        "reason": verdict.get("reason", ""),
    }


def exact_binomial_two_sided_p(wins: int, losses: int) -> float:
    """Compute exact two-sided binomial test p-value against H0: p = 0.5 on decisive trials."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize_judge_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate win/tie/loss, binomial p-value, rubric averages, and position-bias diagnostics."""
    valid = [r for r in rows if r.get("outcome") in ("cand_win", "base_win", "tie")]
    cand_wins = sum(1 for r in valid if r["outcome"] == "cand_win")
    base_wins = sum(1 for r in valid if r["outcome"] == "base_win")
    ties = sum(1 for r in valid if r["outcome"] == "tie")
    n = len(valid)
    decisive = cand_wins + base_wins
    non_tie_wr = (cand_wins / decisive) if decisive else None
    win_half_tie = ((cand_wins + 0.5 * ties) / n) if n else None
    ci_lo, ci_hi = wilson_ci95(cand_wins, decisive) if decisive else (0.0, 1.0)
    p_val = exact_binomial_two_sided_p(cand_wins, base_wins)

    def _mean(key: str) -> float | None:
        vals = [float(r[key]) for r in valid if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    slot_a_picks = sum(1 for r in valid if r.get("winner_ab") == "A")
    slot_b_picks = sum(1 for r in valid if r.get("winner_ab") == "B")
    as_a = [r for r in valid if r.get("cand_position") == "A"]
    as_b = [r for r in valid if r.get("cand_position") == "B"]
    as_a_wr = (
        round((sum(1 for r in as_a if r["outcome"] == "cand_win") + 0.5 * sum(1 for r in as_a if r["outcome"] == "tie")) / len(as_a), 4)
        if as_a
        else None
    )
    as_b_wr = (
        round((sum(1 for r in as_b if r["outcome"] == "cand_win") + 0.5 * sum(1 for r in as_b if r["outcome"] == "tie")) / len(as_b), 4)
        if as_b
        else None
    )

    by_idx: dict[int, list[str]] = {}
    for r in valid:
        by_idx.setdefault(int(r["item_index"]), []).append(str(r["outcome"]))
    dual_items = [outs for outs in by_idx.values() if len(outs) == 2]
    order_consistency = (
        round(sum(1 for outs in dual_items if outs[0] == outs[1]) / len(dual_items), 4)
        if dual_items
        else None
    )

    return {
        "judgments_completed": n,
        "cand_wins": cand_wins,
        "base_wins": base_wins,
        "ties": ties,
        "decisive_count": decisive,
        "cand_non_tie_win_rate": round(non_tie_wr, 4) if non_tie_wr is not None else None,
        "cand_non_tie_wilson_ci95": [round(ci_lo, 4), round(ci_hi, 4)] if decisive else None,
        "cand_win_plus_half_tie_rate": round(win_half_tie, 4) if win_half_tie is not None else None,
        "binomial_two_sided_p": round(p_val, 6),
        "cand_mean_helpfulness": _mean("cand_helpfulness"),
        "base_mean_helpfulness": _mean("base_helpfulness"),
        "cand_mean_coherence": _mean("cand_coherence"),
        "base_mean_coherence": _mean("base_coherence"),
        "cand_domain_leaks_flagged": sum(1 for r in valid if r.get("cand_domain_leak")),
        "base_domain_leaks_flagged": sum(1 for r in valid if r.get("base_domain_leak")),
        "position_diagnostics": {
            "slot_a_picks": slot_a_picks,
            "slot_b_picks": slot_b_picks,
            "cand_score_when_slot_a": as_a_wr,
            "cand_score_when_slot_b": as_b_wr,
            "dual_order_items": len(dual_items),
            "dual_order_consistency_rate": order_consistency,
        },
        "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in valid),
        "total_completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in valid),
        "total_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in valid), 6),
    }


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def call_openrouter_judge(
    *,
    base_url: str,
    api_key: str,
    model: str,
    task: JudgeTask,
    max_tokens: int,
    timeout: float,
    max_retries: int,
    pricing: tuple[float, float],
    budget: JudgeBudget,
) -> dict[str, Any]:
    """Call OpenRouter for one blinded pairwise judgment with retries, JSON validation, and budget gating."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/whitecircle/halo",
        "X-Title": "SpaceBench-Dock-OpenRouter-Chat-Judge",
    }
    user_prompt = format_judge_user_prompt(task)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }

    last_err: Exception | None = None
    parse_attempts = 0
    for attempt in range(max_retries + 1):
        budget.require_headroom()
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError(f"empty choices from {url}: {str(body)[:300]}")
            content = str((choices[0].get("message") or {}).get("content") or "")
            usage = body.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            reported_cost = usage.get("cost")
            cost_usd = (
                float(reported_cost)
                if reported_cost is not None
                else estimate_judge_cost(prompt_tokens, completion_tokens, pricing)
            )
            budget.record(prompt_tokens, completion_tokens, cost_usd)
            try:
                verdict = parse_judge_json(content)
            except ValueError as parse_exc:
                parse_attempts += 1
                last_err = parse_exc
                if parse_attempts >= 2:
                    raise RuntimeError(f"judge returned malformed JSON twice: {parse_exc}") from parse_exc
                continue
            unblinded = unblind_verdict(verdict, task.cand_position)
            return {
                "judge_model": model,
                "item_index": task.item_index,
                "cand_position": task.cand_position,
                "prompt_included": task.prompt is not None,
                **unblinded,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": round(cost_usd, 6),
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except OSError:
                err_body = ""
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            retry_after = _parse_retry_after(exc.headers)
            delay = retry_after if retry_after is not None else min(60.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"request failed after {attempt + 1} attempts: {exc}") from exc
            last_err = exc
            delay = min(60.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            time.sleep(delay)
    raise RuntimeError(f"judge call exhausted retries: {last_err}")


def load_judge_checkpoint(path: Path) -> tuple[dict[tuple[int, str], dict[str, Any]], float]:
    """Load completed judge verdicts and cumulative prior USD spend from a checkpoint JSONL."""
    completed: dict[tuple[int, str], dict[str, Any]] = {}
    prior_usd = 0.0
    if not path.is_file():
        return completed, prior_usd
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            prior_usd += float(row.get("cost_usd", 0.0))
            if row.get("outcome") in ("cand_win", "base_win", "tie"):
                completed[(int(row["item_index"]), str(row["cand_position"]))] = row
    return completed, prior_usd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blind randomized A/B pairwise chat judge via OpenRouter for Base vs dagger_r2_100."
    )
    parser.add_argument("--base_json", default=None, help="Local gencap JSON path for base model.")
    parser.add_argument("--cand_json", default=None, help="Local gencap JSON path for fine-tuned candidate model.")
    parser.add_argument(
        "--section",
        choices=SUPPORTED_SECTIONS,
        default="plain_chat",
        help="gencap JSON section to judge: plain_chat (needs --base_json with items), gsm8k_unseen, or gsm8k.",
    )
    parser.add_argument("--prompts_json", default=None, help="Optional JSON file containing list of 100 chat prompts.")
    parser.add_argument("--hf_repo", default=DEFAULT_HF_REPO, help="HF dataset repo for archived gencap JSONs.")
    parser.add_argument("--hf_revision", default=DEFAULT_HF_REVISION, help="Pinned HF revision SHA.")
    parser.add_argument("--base_hf_file", default=DEFAULT_BASE_HF_FILE)
    parser.add_argument("--cand_hf_file", default=DEFAULT_CAND_HF_FILE)
    parser.add_argument("--cache_dir", default="/tmp/spacebench_judge_cache")
    parser.add_argument("--no_ultrachat_prompts", action="store_true", help="Skip datasets UltraChat prompt rebuild.")
    parser.add_argument("--base_url", default=DEFAULT_OPENROUTER_BASE_URL)
    parser.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    parser.add_argument("--judge_models", default=DEFAULT_JUDGE_MODELS, help="Comma-separated OpenRouter judge models.")
    parser.add_argument("--max_usd", type=float, default=DEFAULT_MAX_USD, help="Hard cumulative USD cap.")
    parser.add_argument("--price_in_per_1m", type=float, default=None)
    parser.add_argument("--price_out_per_1m", type=float, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of chat pairs to judge.")
    parser.add_argument("--both_orders", action="store_true", help="Judge every item in both A/B and B/A orders.")
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--request_timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT)
    parser.add_argument("--max_retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--output_dir", default="/tmp/spacebench_openrouter_chat_judge")
    parser.add_argument(
        "--allow_unverified_ordinal",
        action="store_true",
        help="Allow pairing legacy reports that lack prompt_id/index and prompt_sha256 by ordinal position.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Verify config, keys, debiasing and cost with no calls.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    judge_models = [m.strip() for m in args.judge_models.split(",") if m.strip()]
    if not judge_models:
        raise SystemExit("At least one judge model must be passed via --judge_models.")

    api_key = os.environ.get(args.api_key_env, "")
    cache_dir = Path(args.cache_dir)

    base_model_name = "Qwen/Qwen3-4B-Instruct-2507"
    cand_model_name = "dagger_r2_100"
    base_items: list[dict[str, Any]] = []
    cand_items: list[dict[str, Any]] = []
    loaded_source = "synthetic_dry_run"

    if args.base_json and args.cand_json:
        base_model_name, base_items = load_section_items(Path(args.base_json), args.section)
        cand_model_name, cand_items = load_section_items(Path(args.cand_json), args.section)
        loaded_source = "local_json"
    elif not args.dry_run:
        base_path = (
            Path(args.base_json)
            if args.base_json
            else download_hf_dataset_file(
                repo_id=args.hf_repo,
                revision=args.hf_revision,
                filename=args.base_hf_file,
                cache_dir=cache_dir,
            )
        )
        cand_path = (
            Path(args.cand_json)
            if args.cand_json
            else download_hf_dataset_file(
                repo_id=args.hf_repo,
                revision=args.hf_revision,
                filename=args.cand_hf_file,
                cache_dir=cache_dir,
            )
        )
        base_model_name, base_items = load_section_items(base_path, args.section)
        cand_model_name, cand_items = load_section_items(cand_path, args.section)
        loaded_source = f"hf:{args.hf_repo}@{args.hf_revision[:8]}"
    else:
        n_syn = args.limit if args.limit is not None else 100
        base_items = [
            {
                "prompt_id": f"synthetic:{i}",
                "prompt": f"Synthetic prompt {i}",
                "prompt_sha256": hashlib.sha256(f"Synthetic prompt {i}".encode("utf-8")).hexdigest(),
                "reply": f"Base synthetic answer {i}." * 25,
            }
            for i in range(n_syn)
        ]
        cand_items = [
            {
                "prompt_id": f"synthetic:{i}",
                "prompt": f"Synthetic prompt {i}",
                "prompt_sha256": hashlib.sha256(f"Synthetic prompt {i}".encode("utf-8")).hexdigest(),
                "reply": f"Candidate synthetic answer {i}." * 25,
            }
            for i in range(n_syn)
        ]

    prompts: list[str] | None = None
    if args.prompts_json:
        prompts = [str(x) for x in json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))]
    elif not args.dry_run and args.section == "plain_chat" and not args.no_ultrachat_prompts:
        prompts = reconstruct_ultrachat_prompts(min(len(base_items), len(cand_items)), args.seed)

    tasks = build_balanced_assignments(
        base_items,
        cand_items,
        prompts=prompts,
        seed=args.seed,
        both_orders=args.both_orders,
        limit=args.limit,
        allow_unverified_ordinal=args.allow_unverified_ordinal,
    )

    if args.dry_run:
        avg_chars = sum(len(format_judge_user_prompt(t)) + len(JUDGE_SYSTEM_PROMPT) for t in tasks) / max(1, len(tasks))
        est_in_toks = int(len(tasks) * (avg_chars / 4.0))
        est_out_toks = len(tasks) * 110
        model_estimates = []
        total_est = 0.0
        for jm in judge_models:
            pricing = resolve_judge_pricing(
                jm,
                price_in_override=args.price_in_per_1m,
                price_out_override=args.price_out_per_1m,
            )
            est = estimate_judge_cost(est_in_toks, est_out_toks, pricing)
            total_est += est
            model_estimates.append(
                {
                    "judge_model": jm,
                    "pricing_per_1m_in_out": list(pricing),
                    "estimated_usd": round(est, 4),
                }
            )
        summary = {
            "dry_run": True,
            "api_key_env": args.api_key_env,
            "api_key_set": bool(api_key),
            "source": loaded_source,
            "section": args.section,
            "base_model": base_model_name,
            "cand_model": cand_model_name,
            "tasks_per_judge": len(tasks),
            "cand_in_slot_a": sum(1 for t in tasks if t.cand_position == "A"),
            "cand_in_slot_b": sum(1 for t in tasks if t.cand_position == "B"),
            "both_orders": args.both_orders,
            "max_usd": args.max_usd,
            "estimated_total_usd": round(total_est, 4),
            "within_budget": total_est <= args.max_usd,
            "judges": model_estimates,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not api_key:
        raise SystemExit(f"Missing required environment variable {args.api_key_env}.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded_by_judge: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    prior_usd_total = 0.0
    for jm in judge_models:
        ckpt = out_dir / f"judge_{sanitize_slug(jm)}.jsonl"
        completed, prior_usd = load_judge_checkpoint(ckpt)
        loaded_by_judge[jm] = completed
        prior_usd_total += prior_usd

    budget = JudgeBudget(args.max_usd, initial_usd=prior_usd_total)
    judge_reports: dict[str, Any] = {}

    for jm in judge_models:
        pricing = resolve_judge_pricing(
            jm,
            price_in_override=args.price_in_per_1m,
            price_out_override=args.price_out_per_1m,
        )
        ckpt_path = out_dir / f"judge_{sanitize_slug(jm)}.jsonl"
        completed = loaded_by_judge[jm]
        pending = [t for t in tasks if (t.item_index, t.cand_position) not in completed]
        write_lock = threading.Lock()
        budget_stopped = False

        def _judge_one(task: JudgeTask) -> dict[str, Any]:
            if not budget.has_headroom():
                return {
                    "judge_model": jm,
                    "item_index": task.item_index,
                    "cand_position": task.cand_position,
                    "outcome": None,
                    "cost_usd": 0.0,
                    "error": "budget_exceeded",
                    "budget_exceeded": True,
                }
            try:
                row = call_openrouter_judge(
                    base_url=args.base_url,
                    api_key=api_key,
                    model=jm,
                    task=task,
                    max_tokens=args.max_tokens,
                    timeout=args.request_timeout,
                    max_retries=args.max_retries,
                    pricing=pricing,
                    budget=budget,
                )
            except BudgetExceededError as exc:
                return {
                    "judge_model": jm,
                    "item_index": task.item_index,
                    "cand_position": task.cand_position,
                    "outcome": None,
                    "cost_usd": 0.0,
                    "error": str(exc),
                    "budget_exceeded": True,
                }
            except Exception as exc:
                return {
                    "judge_model": jm,
                    "item_index": task.item_index,
                    "cand_position": task.cand_position,
                    "outcome": None,
                    "cost_usd": 0.0,
                    "error": str(exc),
                }
            with write_lock:
                with open(ckpt_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
            return row

        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
                futs = [pool.submit(_judge_one, task) for task in pending]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    if row.get("budget_exceeded"):
                        budget_stopped = True
                        continue
                    if row.get("outcome") in ("cand_win", "base_win", "tie"):
                        completed[(int(row["item_index"]), str(row["cand_position"]))] = row

        ordered_rows = [
            completed[(t.item_index, t.cand_position)]
            for t in tasks
            if (t.item_index, t.cand_position) in completed
        ]
        judge_reports[jm] = {
            "checkpoint_jsonl": str(ckpt_path),
            "tasks_requested": len(tasks),
            "budget_stopped": budget_stopped,
            "summary": summarize_judge_rows(ordered_rows),
        }

    report = {
        "source": loaded_source,
        "section": args.section,
        "base_model": base_model_name,
        "cand_model": cand_model_name,
        "prompts_included": any(t.prompt is not None for t in tasks),
        "seed": args.seed,
        "both_orders": args.both_orders,
        "budget": budget.snapshot(),
        "judges": judge_reports,
    }
    report_path = out_dir / "openrouter_chat_judge_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
