#!/usr/bin/env python3
"""Evaluate zero-shot frontier models on frozen SpaceBench Dock FFI with hard USD caps and resume."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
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

from spacebench_dock import ffi  # noqa: E402
from spacebench_dock.scoring import (  # noqa: E402
    OUTCOME_NAMES,
    FlightRecord,
    format_summary_table,
    run_baseline_suite,
    summarize_records,
)
from spacebench_dock.window import (  # noqa: E402
    DEFAULT_HISTORY_TURNS,
    DEFAULT_MAX_INVALID_ACTIONS,
    TIERS,
    encoding_code,
    format_invalid_action_feedback,
    format_system_prompt,
    resolve_library_path,
    resolve_system_instruction,
    slice_conversation,
    verify_library_sha256,
)

DEFAULT_MAX_TURNS = 600
DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES = 8
DEFAULT_SEED_START = 3000
DEFAULT_SEED_COUNT = 6
DEFAULT_MAX_TOKENS = 128
DEFAULT_REASONING_MAX_TOKENS = 1024
DEFAULT_REQUEST_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 6

ENGINE_CUT_FINISH_REASONS = frozenset({"length", "max_tokens"})
LENGTH_CUTOFF_NUDGE = "Your previous reply hit the output token limit. Reply with one valid action line only."
EMPTY_TURN_NUDGE = "Your previous reply was empty. Reply with one valid action line only."

DEFAULT_PROVIDER_CAPS_USD: dict[str, float] = {
    "openai": 40.0,
    "mistral": 25.0,
    "openrouter": 10.0,
    "custom": 25.0,
}

_AUTO_PROVIDERS = ("openai", "mistral", "openrouter")

PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "default_models": ["gpt-4o", "o4-mini"],
        "extra_headers": {},
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "default_models": ["mistral-large-latest"],
        "extra_headers": {},
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_models": ["anthropic/claude-sonnet-4", "google/gemini-2.5-pro"],
        "extra_headers": {
            "HTTP-Referer": "https://github.com/whitecircle/halo",
            "X-Title": "SpaceBench-Dock-Frontier-Baseline",
        },
    },
    "custom": {
        "base_url": "",
        "api_key_env": "CUSTOM_API_KEY",
        "default_models": [],
        "extra_headers": {},
    },
}

# Conservative USD per 1M tokens: (input_per_1m, cached_input_per_1m, output_per_1m).
# Used when the API response does not report exact usage.cost (OpenRouter returns usage.cost directly).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-5": (1.25, 0.125, 10.00),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "o4-mini": (1.10, 0.275, 4.40),
    "o3": (2.00, 0.50, 8.00),
    "o3-mini": (1.10, 0.55, 4.40),
    "mistral-large-4": (0.70, 0.07, 2.10),
    "mistral-large-latest": (0.70, 0.07, 2.10),
    "mistral-medium-latest": (0.40, 0.40, 2.00),
    "mistral-small-latest": (0.10, 0.10, 0.30),
    "ministral-8b-latest": (0.10, 0.10, 0.10),
    "anthropic/claude-haiku-5.5": (0.10, 0.01, 0.50),
    "anthropic/claude-sonnet-4": (3.00, 0.30, 15.00),
    "anthropic/claude-3.7-sonnet": (3.00, 0.30, 15.00),
    "anthropic/claude-3.5-sonnet": (3.00, 0.30, 15.00),
    "google/gemini-2.5-pro": (1.25, 0.3125, 10.00),
    "google/gemini-2.5-flash": (0.30, 0.075, 2.50),
    "qwen/qwen4-35b-a3b": (0.06, 0.006, 0.36),
    "deepseek/deepseek-v4.1-flash-1017": (0.02, 0.002, 0.20),
    "deepseek/deepseek-r1": (0.55, 0.14, 2.19),
    "deepseek/deepseek-chat": (0.27, 0.07, 1.10),
    "openai/gpt-4o": (2.50, 1.25, 10.00),
    "openai/o4-mini": (1.10, 0.275, 4.40),
}
FALLBACK_PRICING_PER_1M: tuple[float, float, float] = (5.00, 5.00, 15.00)

_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")
_MISTRAL_REASONING_PREFIXES = (
    "mistral-large-4",
    "mistral-large-latest",
    "mistral-medium-3.5",
    "mistral-small-2603",
)
_RETRYABLE_HTTP_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


class BudgetExceededError(RuntimeError):
    """Raised before an API request when cumulative provider spend reaches its hard USD cap."""


@dataclass(frozen=True)
class CompletionResult:
    """Normalized chat completion payload and token/cost accounting for one turn."""

    content: str
    finish_reason: str | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cost_usd: float


def sanitize_slug(value: str) -> str:
    """Convert a provider or model identifier into a filesystem-safe filename slug."""
    return _SAFE_SLUG_RE.sub("_", value.strip()).strip("_") or "model"


def _matches_model_prefix(model: str, prefixes: tuple[str, ...]) -> bool:
    lower = model.strip().lower()
    return any(lower == p or lower.startswith(p + "-") or lower.startswith(p + ".") for p in prefixes)


def is_openai_reasoning_model(provider: str, model: str) -> bool:
    """Return True for OpenAI reasoning models that use max_completion_tokens and omit temperature."""
    if provider != "openai":
        return False
    return _matches_model_prefix(model, _OPENAI_REASONING_PREFIXES)


def is_mistral_reasoning_model(provider: str, model: str) -> bool:
    """Return True for Mistral reasoning models that support reasoning_effort and larger output caps."""
    if provider != "mistral":
        return False
    return _matches_model_prefix(model, _MISTRAL_REASONING_PREFIXES)


def build_chat_completion_payload(
    *,
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_max_tokens: int,
    reasoning_effort: str | None,
) -> tuple[dict[str, Any], int]:
    """Build Chat Completions JSON payload and return (payload, effective_max_output_tokens)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if is_openai_reasoning_model(provider, model):
        payload["max_completion_tokens"] = reasoning_max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        return payload, reasoning_max_tokens
    if is_mistral_reasoning_model(provider, model):
        payload["temperature"] = temperature
        payload["max_tokens"] = reasoning_max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        return payload, reasoning_max_tokens
    payload["temperature"] = temperature
    effective_max = reasoning_max_tokens if (provider == "custom" and reasoning_effort) else max_tokens
    payload["max_tokens"] = effective_max
    if provider == "custom" and reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if provider == "openrouter":
        payload["usage"] = {"include": True}
    return payload, effective_max


def sanitize_error_text(text: str, *, base_url: str = "", redact_base_url: bool = False) -> str:
    """Redact custom endpoint URLs from error strings when redact_base_url is enabled."""
    if not redact_base_url or not base_url:
        return text
    cleaned = base_url.rstrip("/")
    out = text.replace(cleaned, "<redacted-base-url>")
    if "://" in cleaned:
        host_part = cleaned.split("://", 1)[1].split("/", 1)[0]
        if host_part:
            out = out.replace(host_part, "<redacted-host>")
    return out


def resolve_pricing(
    model: str,
    *,
    price_in_override: float | None = None,
    price_out_override: float | None = None,
) -> tuple[float, float, float]:
    """Resolve (input, cached_input, output) USD per 1M tokens for ``model``."""
    if price_in_override is not None and price_out_override is not None:
        return (price_in_override, price_in_override, price_out_override)
    key = model.strip().lower()
    if key in MODEL_PRICING_PER_1M:
        base = MODEL_PRICING_PER_1M[key]
    else:
        matched_keys = [k for k in MODEL_PRICING_PER_1M if key.startswith(k + "-") or key.startswith(k + ".")]
        best = max(matched_keys, key=len) if matched_keys else None
        base = MODEL_PRICING_PER_1M[best] if best is not None else FALLBACK_PRICING_PER_1M
    in_p = price_in_override if price_in_override is not None else base[0]
    cached_p = min(in_p, base[1]) if price_in_override is not None else base[1]
    out_p = price_out_override if price_out_override is not None else base[2]
    return (in_p, cached_p, out_p)


def estimate_cost_usd(
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    pricing: tuple[float, float, float],
) -> float:
    """Compute estimated USD cost from token counts and per-1M pricing."""
    in_p, cached_p, out_p = pricing
    uncached = max(0, prompt_tokens - cached_tokens)
    return (uncached * in_p + cached_tokens * cached_p + completion_tokens * out_p) / 1_000_000.0


def estimate_worst_case_request_usd(
    messages: list[dict[str, str]],
    max_output_tokens: int,
    pricing: tuple[float, float, float],
) -> float:
    """Compute a conservative upper-bound USD reservation before dispatching an API request."""
    char_count = sum(len(str(m.get("content") or "")) for m in messages)
    # 3 chars/token + 32 overhead tokens/message avoids under-reserving dense numeric telemetry.
    est_prompt_tokens = max(1, (char_count + 2) // 3 + 32 * len(messages))
    return estimate_cost_usd(est_prompt_tokens, 0, max(0, int(max_output_tokens)), pricing)


class ProviderBudget:
    """Thread-safe cumulative USD spend tracker enforcing a hard per-provider cap via pre-request reservation."""

    def __init__(self, provider: str, max_usd: float, initial_usd: float = 0.0) -> None:
        if max_usd < 0.0:
            raise ValueError(f"max_usd must be >= 0, got {max_usd}")
        self.provider = provider
        self.max_usd = float(max_usd)
        self._lock = threading.Lock()
        self._spent_usd = float(initial_usd)
        self._reserved_usd = 0.0
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._completion_tokens = 0
        self._requests = 0

    def has_headroom(self, min_reserve_usd: float = 0.0) -> bool:
        """Return True while spent + reserved + min_reserve stays within max_usd."""
        need = max(0.0, float(min_reserve_usd))
        with self._lock:
            committed = self._spent_usd + self._reserved_usd
            if need == 0.0:
                return committed < self.max_usd
            return (committed + need) <= self.max_usd

    def require_headroom(self) -> None:
        """Raise BudgetExceededError if spent + reserved has reached or exceeded max_usd."""
        with self._lock:
            committed = self._spent_usd + self._reserved_usd
            if committed >= self.max_usd:
                raise BudgetExceededError(
                    f"provider={self.provider} reached hard cap ${self.max_usd:.4f} "
                    f"(spent ${self._spent_usd:.4f}, reserved ${self._reserved_usd:.4f})"
                )

    def reserve(self, estimated_max_usd: float) -> float:
        """Atomically reserve worst-case USD before a request or raise BudgetExceededError."""
        amt = max(0.0, float(estimated_max_usd))
        with self._lock:
            committed = self._spent_usd + self._reserved_usd
            if committed >= self.max_usd or (committed + amt) > self.max_usd:
                raise BudgetExceededError(
                    f"provider={self.provider} cannot reserve ${amt:.6f} under hard cap ${self.max_usd:.4f} "
                    f"(spent ${self._spent_usd:.4f}, reserved ${self._reserved_usd:.4f})"
                )
            self._reserved_usd += amt
            return amt

    def release(self, reserved_usd: float) -> None:
        """Release a prior pre-request reservation after an unbilled error."""
        amt = max(0.0, float(reserved_usd))
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - amt)

    def reconcile(
        self,
        reserved_usd: float,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> float:
        """Release a reservation and record actual request usage and USD cost."""
        amt = max(0.0, float(reserved_usd))
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - amt)
            self._prompt_tokens += max(0, prompt_tokens)
            self._cached_tokens += max(0, cached_tokens)
            self._completion_tokens += max(0, completion_tokens)
            self._requests += 1
            self._spent_usd += max(0.0, cost_usd)
            return self._spent_usd

    def record(self, prompt_tokens: int, cached_tokens: int, completion_tokens: int, cost_usd: float) -> float:
        """Add one request's usage without a prior reservation and return updated cumulative spend."""
        return self.reconcile(0.0, prompt_tokens, cached_tokens, completion_tokens, cost_usd)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of spend, active reservations, and token totals."""
        with self._lock:
            return {
                "provider": self.provider,
                "max_usd": round(self.max_usd, 6),
                "spent_usd": round(self._spent_usd, 6),
                "reserved_usd": round(self._reserved_usd, 6),
                "remaining_usd": round(max(0.0, self.max_usd - self._spent_usd - self._reserved_usd), 6),
                "prompt_tokens": self._prompt_tokens,
                "cached_tokens": self._cached_tokens,
                "completion_tokens": self._completion_tokens,
                "requests": self._requests,
            }


def _extract_cached_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    return 0


def _extract_message_content(choice: dict[str, Any]) -> str:
    """Extract only final text content from a Chat Completions choice, ignoring thinking/reasoning blocks."""
    msg = choice.get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


def _append_recovery_nudge(messages: list[dict[str, str]], assistant_content: str, nudge_content: str) -> None:
    """Record a cutoff/empty-turn recovery nudge without inserting empty assistant turns or consecutive user turns."""
    if assistant_content.strip():
        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": nudge_content})
    elif messages and messages[-1].get("role") == "user":
        messages[-1] = {"role": "user", "content": nudge_content}
    else:
        messages.append({"role": "user", "content": nudge_content})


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


def chat_completion_request(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_max_tokens: int,
    reasoning_effort: str | None,
    timeout: float,
    max_retries: int,
    pricing: tuple[float, float, float],
    extra_headers: dict[str, str],
    budget: ProviderBudget,
    redact_base_url: bool = False,
) -> CompletionResult:
    """Send one OpenAI-compatible Chat Completions request with retries, backoff and budget gating."""
    budget.require_headroom()
    url = base_url.rstrip("/") + "/chat/completions"
    display_url = "<redacted-base-url>/chat/completions" if redact_base_url else url
    payload, max_out_tokens = build_chat_completion_payload(
        provider=provider,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_max_tokens=reasoning_max_tokens,
        reasoning_effort=reasoning_effort,
    )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        **extra_headers,
    }

    worst_case_usd = estimate_worst_case_request_usd(messages, max_out_tokens, pricing)

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        reserved_usd = budget.reserve(worst_case_usd)
        reconciled = False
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
                raise RuntimeError(f"empty choices in response: {str(body)[:300]}")
            choice = choices[0]
            content = _extract_message_content(choice)
            finish_reason = choice.get("finish_reason")
            usage = body.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            cached_tokens = _extract_cached_tokens(usage)
            reported_cost = usage.get("cost")
            if reported_cost is not None:
                cost_usd = float(reported_cost)
            else:
                cost_usd = estimate_cost_usd(prompt_tokens, cached_tokens, completion_tokens, pricing)
            budget.reconcile(reserved_usd, prompt_tokens, cached_tokens, completion_tokens, cost_usd)
            reconciled = True
            return CompletionResult(
                content=content,
                finish_reason=(str(finish_reason) if finish_reason is not None else None),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
            )
        except urllib.error.HTTPError as exc:
            if not reconciled:
                budget.release(reserved_usd)
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except OSError:
                err_body = ""
            # Handle models that reject max_tokens, temperature=0, or reasoning_effort by adapting once.
            if exc.code == 400 and "max_completion_tokens" in err_body and "max_tokens" in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                payload.pop("temperature", None)
                continue
            if exc.code == 400 and "temperature" in err_body and "temperature" in payload:
                payload.pop("temperature", None)
                continue
            if exc.code == 400 and "reasoning_effort" in err_body and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                continue
            safe_err = sanitize_error_text(err_body, base_url=base_url, redact_base_url=redact_base_url)
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise RuntimeError(f"HTTP {exc.code} from {display_url}: {safe_err}") from exc
            last_err = RuntimeError(f"HTTP {exc.code}: {safe_err}")
            retry_after = _parse_retry_after(exc.headers)
            delay = retry_after if retry_after is not None else min(60.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            if not reconciled:
                budget.release(reserved_usd)
            safe_exc = sanitize_error_text(str(exc), base_url=base_url, redact_base_url=redact_base_url)
            if attempt >= max_retries:
                raise RuntimeError(f"request failed after {attempt + 1} attempts: {safe_exc}") from exc
            last_err = RuntimeError(safe_exc)
            delay = min(60.0, (2.0**attempt) + random.uniform(0.1, 0.8))
            time.sleep(delay)
        except Exception:
            if not reconciled:
                budget.release(reserved_usd)
            raise
    raise RuntimeError(f"chat completion exhausted retries: {last_err}")


def hashes_to_dict(hashes: ffi.SbHashes) -> dict[str, str]:
    """Format the 5 canonical 64-bit FFI hashes as fixed-width lowercase hex strings."""
    return {
        "config": f"{hashes.config:016x}",
        "truth": f"{hashes.truth:016x}",
        "display": f"{hashes.display:016x}",
        "command": f"{hashes.command:016x}",
        "outcome": f"{hashes.outcome:016x}",
    }


def verify_replay_hashes(
    *,
    lib: Any,
    tier: int,
    seed: int,
    enc_code: int,
    executed_actions: list[str],
    expected_hashes: dict[str, str],
    expected_outcome: int,
    expected_strict: bool,
) -> None:
    """Replay executed actions on a fresh FFI Flight and raise RuntimeError on any hash or outcome mismatch."""
    replay = ffi.Flight(tier, seed, teacher=False, lib=lib)
    try:
        for idx, action in enumerate(executed_actions):
            turn = replay.step(action, encoding=enc_code)
            if turn.outcome != 0 and idx != len(executed_actions) - 1:
                raise RuntimeError(f"replay ended early at action {idx} on tier={tier} seed={seed}")
        got_hashes = hashes_to_dict(replay.hashes())
        got_metrics = replay.metrics()
        if got_hashes != expected_hashes:
            raise RuntimeError(
                f"FFI replay hash mismatch on tier={tier} seed={seed}: live={expected_hashes} replay={got_hashes}"
            )
        if int(got_metrics.outcome) != expected_outcome or bool(got_metrics.strict_success) != expected_strict:
            raise RuntimeError(
                f"FFI replay outcome mismatch on tier={tier} seed={seed}: "
                f"live=({expected_outcome}, {expected_strict}) "
                f"replay=({int(got_metrics.outcome)}, {bool(got_metrics.strict_success)})"
            )
    finally:
        replay.close()


def run_single_episode(
    *,
    lib: Any,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    tier: int,
    seed: int,
    encoding_name: str,
    enc_code: int,
    instruction: str | None,
    history_turns: int,
    max_turns: int,
    max_invalid_actions: int,
    max_length_cutoff_recoveries: int,
    temperature: float,
    max_tokens: int,
    reasoning_max_tokens: int,
    reasoning_effort: str | None,
    timeout: float,
    max_retries: int,
    pricing: tuple[float, float, float],
    extra_headers: dict[str, str],
    budget: ProviderBudget,
    redact_base_url: bool = False,
) -> dict[str, Any]:
    """Fly one closed-loop episode against the frozen Rust FFI and verify all 5 canonical hashes."""
    t0 = time.monotonic()
    flight = ffi.Flight(tier, seed, teacher=False, lib=lib)
    messages: list[dict[str, str]] = []
    executed_actions: list[str] = []
    invalid_actions = 0
    length_cutoff_turns = 0
    empty_turns = 0
    completions = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0
    termination_reason: str | None = None
    generation_error: str | None = None

    try:
        brief = flight.brief(enc_code)
        system_prompt = format_system_prompt(brief, instruction)
        messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": flight.display()})

        for _ in range(max_turns):
            view = slice_conversation(messages, history_turns)
            try:
                res = chat_completion_request(
                    provider=provider,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=view,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_max_tokens=reasoning_max_tokens,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                    max_retries=max_retries,
                    pricing=pricing,
                    extra_headers=extra_headers,
                    budget=budget,
                    redact_base_url=redact_base_url,
                )
            except BudgetExceededError as exc:
                termination_reason = "budget_exceeded"
                generation_error = sanitize_error_text(str(exc), base_url=base_url, redact_base_url=redact_base_url)
                break
            except Exception as exc:
                termination_reason = "generation_error"
                generation_error = sanitize_error_text(str(exc), base_url=base_url, redact_base_url=redact_base_url)
                break

            completions += 1
            prompt_tokens += res.prompt_tokens
            cached_tokens += res.cached_tokens
            completion_tokens += res.completion_tokens
            cost_usd += res.cost_usd

            if res.finish_reason in ENGINE_CUT_FINISH_REASONS:
                length_cutoff_turns += 1
                if length_cutoff_turns > max_length_cutoff_recoveries:
                    termination_reason = "length_cutoff_limit"
                    break
                _append_recovery_nudge(messages, res.content, f"{LENGTH_CUTOFF_NUDGE}\n{flight.display()}")
                continue

            action_text = res.content.strip()
            if not action_text:
                empty_turns += 1
                if empty_turns > max_length_cutoff_recoveries:
                    termination_reason = "empty_turn_limit"
                    break
                _append_recovery_nudge(messages, res.content, f"{EMPTY_TURN_NUDGE}\n{flight.display()}")
                continue

            messages.append({"role": "assistant", "content": res.content})

            try:
                turn = flight.step(action_text, encoding=enc_code)
            except ffi.SpaceBenchError as exc:
                if exc.status not in (ffi.SB_ERR_ACTION_PARSE, ffi.SB_ERR_COMMAND):
                    raise
                invalid_actions += 1
                if invalid_actions > max_invalid_actions:
                    termination_reason = "invalid_action_limit"
                    break
                messages.append(
                    {"role": "user", "content": format_invalid_action_feedback(exc.message, flight.display())}
                )
                continue

            executed_actions.append(action_text)
            if turn.outcome != 0:
                outcome_name = OUTCOME_NAMES.get(int(turn.outcome), f"code_{turn.outcome}")
                termination_reason = f"sim_{outcome_name}"
                break

            messages.append({"role": "user", "content": flight.display()})

        if termination_reason is None:
            termination_reason = "truncated_max_turns"

        m = flight.metrics()
        h = hashes_to_dict(flight.hashes())
        holds = sum(1 for i in range(3) if m.holds_completed[i])
        outcome = int(m.outcome)
        strict = bool(m.strict_success)
    finally:
        flight.close()

    verify_replay_hashes(
        lib=lib,
        tier=tier,
        seed=seed,
        enc_code=enc_code,
        executed_actions=executed_actions,
        expected_hashes=h,
        expected_outcome=outcome,
        expected_strict=strict,
    )

    budget_aborted = termination_reason == "budget_exceeded"
    episode_status = (
        "budget_aborted"
        if budget_aborted
        else ("generation_error" if termination_reason == "generation_error" else "completed")
    )
    return {
        "provider": provider,
        "model": model,
        "encoding": encoding_name,
        "tier": tier,
        "seed": seed,
        "status": episode_status,
        "budget_aborted": budget_aborted,
        "strict_success": strict,
        "docked": outcome == 1,
        "outcome": outcome,
        "outcome_name": OUTCOME_NAMES.get(outcome, f"code_{outcome}"),
        "turns_taken": int(m.turns_taken),
        "elapsed_ticks": int(m.elapsed_ticks),
        "total_impulse_n_s": float(m.total_impulse_n_s),
        "remaining_impulse_n_s": float(m.remaining_impulse_n_s),
        "safety_violations": int(m.safety_violations),
        "holds_completed": holds,
        "invalid_actions": invalid_actions,
        "completions": completions,
        "length_cutoff_turns": length_cutoff_turns,
        "empty_turns": empty_turns,
        "termination_reason": termination_reason,
        "generation_error": generation_error,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "hashes": h,
        "replay_verified": True,
        "executed_actions": executed_actions,
    }


def _episode_to_record(row: dict[str, Any]) -> FlightRecord:
    return FlightRecord(
        tier=int(row["tier"]),
        seed=int(row["seed"]),
        strict_success=bool(row["strict_success"]),
        docked=bool(row["docked"]),
        outcome=int(row["outcome"]),
        turns_taken=int(row["turns_taken"]),
        elapsed_ticks=int(row["elapsed_ticks"]),
        total_impulse_n_s=float(row["total_impulse_n_s"]),
        safety_violations=int(row["safety_violations"]),
        holds_completed=int(row["holds_completed"]),
        invalid_actions=int(row.get("invalid_actions", 0)),
        completions=int(row.get("completions", 0)),
        length_cutoff_turns=int(row.get("length_cutoff_turns", 0)),
        empty_turns=int(row.get("empty_turns", 0)),
        termination_reason=str(row.get("termination_reason") or ""),
        generation_error=row.get("generation_error"),
    )


def load_checkpoint_jsonl(
    path: Path,
    *,
    keep_errors: bool = False,
) -> tuple[dict[tuple[int, int], dict[str, Any]], float]:
    """Load completed episodes and total prior USD spent from a checkpoint JSONL file."""
    completed: dict[tuple[int, int], dict[str, Any]] = {}
    total_usd = 0.0
    if not path.is_file():
        return completed, total_usd
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            total_usd += float(row.get("cost_usd", 0.0))
            reason = row.get("termination_reason")
            is_retryable_failure = reason in ("budget_exceeded", "generation_error")
            if is_retryable_failure and not keep_errors:
                continue
            completed[(int(row["tier"]), int(row["seed"]))] = row
    return completed, total_usd


def load_reference_model_records(
    report_path: Path,
    pair_set: set[tuple[int, int]],
) -> tuple[str, list[FlightRecord]] | None:
    """Extract paired FlightRecords for our fine-tuned model on ``pair_set`` if ``report_path`` exists."""
    if not report_path.is_file():
        return None
    data = json.loads(report_path.read_text(encoding="utf-8"))
    model_name = str(data.get("model") or report_path.stem)
    rows = (data.get("model_summary") or {}).get("records") or []
    records = [
        _episode_to_record(r)
        for r in rows
        if (int(r["tier"]), int(r["seed"])) in pair_set
    ]
    return (model_name, records) if records else None


def parse_tiers(spec: str) -> list[int]:
    """Parse 'all' or comma-separated tier numbers 1..6."""
    if spec.strip().lower() == "all":
        return list(TIERS)
    tiers = [int(p.strip()) for p in spec.split(",") if p.strip()]
    for t in tiers:
        if t not in TIERS:
            raise ValueError(f"tier must be in 1..6, got {t}")
    return tiers


def resolve_targets(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Resolve the list of (provider, model) pairs requested on the CLI."""
    if args.provider:
        prov = args.provider.strip().lower()
        if prov not in PROVIDER_SPECS:
            raise ValueError(f"unknown --provider {prov!r}; expected one of {sorted(PROVIDER_SPECS)}")
        models = (
            [m.strip() for m in args.models.split(",") if m.strip()]
            if args.models
            else list(PROVIDER_SPECS[prov]["default_models"])
        )
        if prov == "custom" and not models:
            raise ValueError("--provider custom requires --models <model_id,...>")
        return [(prov, m) for m in models]

    if args.providers.strip().lower() == "auto":
        providers = [p for p in _AUTO_PROVIDERS if os.environ.get(PROVIDER_SPECS[p]["api_key_env"])]
        if args.dry_run and not providers:
            providers = list(_AUTO_PROVIDERS)
    else:
        providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
        for p in providers:
            if p not in PROVIDER_SPECS:
                raise ValueError(f"unknown provider {p!r}; expected one of {sorted(PROVIDER_SPECS)}")

    explicit_models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else []
    if explicit_models and all(":" in m and m.split(":", 1)[0].lower() in PROVIDER_SPECS for m in explicit_models):
        targets = []
        for entry in explicit_models:
            p_raw, m_raw = entry.split(":", 1)
            targets.append((p_raw.strip().lower(), m_raw.strip()))
        return targets

    targets: list[tuple[str, str]] = []
    for p in providers:
        models = explicit_models if (explicit_models and len(providers) == 1) else PROVIDER_SPECS[p]["default_models"]
        for m in models:
            targets.append((p, m))
    return targets


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot frontier baseline runner on the frozen SpaceBench Dock Rust FFI."
    )
    parser.add_argument(
        "--providers",
        default="auto",
        help="Comma-separated providers (openai,mistral,openrouter) or 'auto' (all with API keys set).",
    )
    parser.add_argument("--provider", default=None, help="Single provider override (openai, mistral, openrouter, custom).")
    parser.add_argument("--models", default=None, help="Comma-separated model IDs (for single-provider runs).")
    parser.add_argument("--base_url", default=None, help="Custom OpenAI-compatible base URL override (required for --provider custom).")
    parser.add_argument("--api_key_env", default=None, help="Custom env var name holding the API key.")
    parser.add_argument(
        "--redact_base_url",
        action="store_true",
        help="Redact custom endpoint base URLs from error strings and saved summaries (for embargoed endpoints).",
    )
    parser.add_argument("--tiers", default="all", help="Comma-separated tiers (1..6) or 'all'.")
    parser.add_argument("--seed_start", type=int, default=DEFAULT_SEED_START, help="First held-out test seed.")
    parser.add_argument("--seed_count", type=int, default=DEFAULT_SEED_COUNT, help="Number of seeds per tier.")
    parser.add_argument("--encoding", choices=("ticks", "ladder16"), default="ladder16")
    parser.add_argument("--history_turns", type=int, default=DEFAULT_HISTORY_TURNS)
    parser.add_argument("--system_instruction", default="concise")
    parser.add_argument("--max_turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--max_invalid_actions", type=int, default=DEFAULT_MAX_INVALID_ACTIONS)
    parser.add_argument("--max_length_cutoff_recoveries", type=int, default=DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--reasoning_max_tokens", type=int, default=DEFAULT_REASONING_MAX_TOKENS)
    parser.add_argument("--reasoning_effort", default=None, choices=("low", "medium", "high"))
    parser.add_argument("--max_usd_openai", type=float, default=DEFAULT_PROVIDER_CAPS_USD["openai"])
    parser.add_argument("--max_usd_mistral", type=float, default=DEFAULT_PROVIDER_CAPS_USD["mistral"])
    parser.add_argument("--max_usd_openrouter", type=float, default=DEFAULT_PROVIDER_CAPS_USD["openrouter"])
    parser.add_argument("--max_usd_custom", type=float, default=DEFAULT_PROVIDER_CAPS_USD["custom"])
    parser.add_argument("--price_in_per_1m", type=float, default=None, help="Optional input USD/1M override.")
    parser.add_argument("--price_out_per_1m", type=float, default=None, help="Optional output USD/1M override.")
    parser.add_argument("--max_workers", type=int, default=4, help="Concurrent episodes per model.")
    parser.add_argument("--request_timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT)
    parser.add_argument("--max_retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--output_dir", default="/tmp/spacebench_frontier_baselines")
    parser.add_argument(
        "--reference_report",
        default=str(Path(__file__).resolve().parent / "results" / "test180_draw1_custom.report.json"),
        help="Optional saved model report JSON for paired table comparison.",
    )
    parser.add_argument(
        "--lib_path",
        default=None,
        help="Optional explicit SpaceBench Dock shared library path (.so or Windows .dll; overrides SPACEBENCH_DOCK_LIB).",
    )
    parser.add_argument(
        "--skip_lib_sha",
        action="store_true",
        help="Skip BUILD_INFO.txt SHA-256 pinning check (for non-Linux builds such as a Windows .dll via SPACEBENCH_DOCK_LIB).",
    )
    parser.add_argument("--keep_errors", action="store_true", help="Do not retry prior budget/error episodes on resume.")
    parser.add_argument("--skip_baselines", action="store_true", help="Skip computing classical/rule4 simulator refs.")
    parser.add_argument("--dry_run", action="store_true", help="Verify FFI, prompts, keys and budgets with no API calls.")
    return parser.parse_args(argv)


def partition_episodes_by_status(
    episodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split episodes into (docking_episodes, budget_aborted_episodes) so budget aborts never corrupt docking denominators."""
    docking: list[dict[str, Any]] = []
    aborted: list[dict[str, Any]] = []
    for ep in episodes:
        is_aborted = bool(ep.get("budget_aborted")) or ep.get("status") == "budget_aborted" or ep.get("termination_reason") == "budget_exceeded"
        if is_aborted:
            aborted.append(ep)
        else:
            docking.append(ep)
    return docking, aborted


def resolve_and_verify_library(lib_path_override: str | None = None, *, skip_lib_sha: bool = False) -> tuple[str, str, bool]:
    """Resolve the FFI library path and verify its SHA-256 against BUILD_INFO.txt unless skip_lib_sha is True."""
    lib_path = resolve_library_path(lib_path_override)
    if skip_lib_sha:
        digest = hashlib.sha256(Path(lib_path).read_bytes()).hexdigest()
        return lib_path, digest, False
    digest = verify_library_sha256(lib_path)
    return lib_path, digest, True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lib_path, lib_sha256, lib_sha256_verified = resolve_and_verify_library(
        args.lib_path, skip_lib_sha=args.skip_lib_sha
    )
    lib = ffi.load_library(lib_path)
    enc_code = encoding_code(args.encoding)
    instruction = resolve_system_instruction(args.system_instruction)

    tiers = parse_tiers(args.tiers)
    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    pairs = [(t, s) for t in tiers for s in seeds]
    pair_set = set(pairs)

    provider_caps = {
        "openai": args.max_usd_openai,
        "mistral": args.max_usd_mistral,
        "openrouter": args.max_usd_openrouter,
        "custom": args.max_usd_custom,
    }
    targets = resolve_targets(args)
    if any(prov == "custom" for prov, _ in targets) and not args.base_url:
        raise SystemExit("--provider custom requires --base_url <https://.../v1>.")

    key_status = {
        prov: bool(os.environ.get(args.api_key_env or spec["api_key_env"]))
        for prov, spec in PROVIDER_SPECS.items()
        if prov in _AUTO_PROVIDERS or any(p == prov for p, _ in targets)
    }

    if args.dry_run:
        prompt_chars: list[int] = []
        for tier, seed in pairs:
            flight = ffi.Flight(tier, seed, teacher=False, lib=lib)
            try:
                sys_prompt = format_system_prompt(flight.brief(enc_code), instruction)
                disp = flight.display()
                prompt_chars.append(len(sys_prompt) + len(disp))
            finally:
                flight.close()
        avg_prompt_toks = (sum(prompt_chars) / len(prompt_chars)) / 4.0 if prompt_chars else 0.0
        # Assume ~200 turns/flight with 4-turn sliding window (~350 extra tokens) for rough upper estimate.
        est_turn_in_toks = avg_prompt_toks + 350.0
        est_flights_in_toks = len(pairs) * 200 * est_turn_in_toks
        est_flights_out_toks = len(pairs) * 200 * 16
        estimates: list[dict[str, Any]] = []
        for prov, model in targets:
            pricing = resolve_pricing(
                model,
                price_in_override=args.price_in_per_1m,
                price_out_override=args.price_out_per_1m,
            )
            est_usd = estimate_cost_usd(int(est_flights_in_toks), 0, int(est_flights_out_toks), pricing)
            estimates.append(
                {
                    "provider": prov,
                    "model": model,
                    "api_key_set": key_status.get(prov, False),
                    "provider_cap_usd": provider_caps[prov],
                    "pricing_per_1m_in_cached_out": list(pricing),
                    "rough_200turn_36flight_est_usd": round(est_usd, 2),
                }
            )
        summary = {
            "dry_run": True,
            "library_path": lib_path,
            "library_sha256": lib_sha256,
            "library_sha256_verified": lib_sha256_verified,
            "encoding": args.encoding,
            "history_turns": args.history_turns,
            "system_instruction": args.system_instruction,
            "flights": len(pairs),
            "tiers": tiers,
            "seeds": [seeds[0], seeds[-1]] if seeds else [],
            "avg_initial_prompt_chars": round(sum(prompt_chars) / len(prompt_chars), 1) if prompt_chars else 0.0,
            "api_keys_present": key_status,
            "targets": estimates,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not targets:
        raise SystemExit(
            "No runnable targets found (set OPENAI_API_KEY, MISTRAL_API_KEY, or OPENROUTER_API_KEY, "
            "or pass --dry_run to inspect configuration)."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute deterministic simulator reference baselines on the exact same pairs.
    baseline_records: dict[str, list[FlightRecord]] = {}
    if not args.skip_baselines:
        for teacher_name in ("classical", "rule4"):
            baseline_records[teacher_name] = run_baseline_suite(
                pairs,
                teacher=teacher_name,
                encoding=args.encoding,
                library_path=lib_path,
                threads=min(4, max(1, len(pairs))),
            )
    classical_ref = baseline_records.get("classical")

    # Initialize one shared hard-cap ProviderBudget per provider, seeded with prior checkpoint spend.
    prior_spend_by_provider: dict[str, float] = {p: 0.0 for p in PROVIDER_SPECS}
    loaded_by_target: dict[tuple[str, str], dict[tuple[int, int], dict[str, Any]]] = {}
    for prov, model in targets:
        ckpt = out_dir / f"{sanitize_slug(prov)}_{sanitize_slug(model)}.episodes.jsonl"
        completed, prior_usd = load_checkpoint_jsonl(ckpt, keep_errors=args.keep_errors)
        loaded_by_target[(prov, model)] = completed
        prior_spend_by_provider[prov] = prior_spend_by_provider.get(prov, 0.0) + prior_usd

    budgets = {
        prov: ProviderBudget(prov, provider_caps[prov], initial_usd=prior_spend_by_provider.get(prov, 0.0))
        for prov in PROVIDER_SPECS
    }

    model_reports: list[dict[str, Any]] = []
    named_summaries: list[tuple[str, dict[str, Any]]] = []
    if classical_ref:
        named_summaries.append(("classical", summarize_records(classical_ref, reference_records=classical_ref)))
    if "rule4" in baseline_records:
        named_summaries.append(("rule4", summarize_records(baseline_records["rule4"], reference_records=classical_ref)))

    ref_model = load_reference_model_records(Path(args.reference_report), pair_set)
    if ref_model is not None:
        ref_name, ref_recs = ref_model
        named_summaries.append((f"{ref_name} (ref)", summarize_records(ref_recs, reference_records=classical_ref)))

    for prov, model in targets:
        spec = PROVIDER_SPECS[prov]
        key_env = args.api_key_env or spec["api_key_env"]
        api_key = os.environ.get(key_env, "")
        if not api_key:
            raise SystemExit(f"Missing required environment variable {key_env} for provider {prov!r}.")
        base_url = (args.base_url or spec["base_url"]).rstrip("/")
        if not base_url:
            raise SystemExit(f"Missing --base_url for provider {prov!r}.")
        pricing = resolve_pricing(
            model,
            price_in_override=args.price_in_per_1m,
            price_out_override=args.price_out_per_1m,
        )
        budget = budgets[prov]
        ckpt_path = out_dir / f"{sanitize_slug(prov)}_{sanitize_slug(model)}.episodes.jsonl"
        completed = loaded_by_target[(prov, model)]
        pending = [pair for pair in pairs if pair not in completed]
        write_lock = threading.Lock()

        def _run_and_checkpoint(pair: tuple[int, int]) -> dict[str, Any] | None:
            if not budget.has_headroom():
                return None
            tier, seed = pair
            ep = run_single_episode(
                lib=lib,
                provider=prov,
                base_url=base_url,
                api_key=api_key,
                model=model,
                tier=tier,
                seed=seed,
                encoding_name=args.encoding,
                enc_code=enc_code,
                instruction=instruction,
                history_turns=args.history_turns,
                max_turns=args.max_turns,
                max_invalid_actions=args.max_invalid_actions,
                max_length_cutoff_recoveries=args.max_length_cutoff_recoveries,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                reasoning_max_tokens=args.reasoning_max_tokens,
                reasoning_effort=args.reasoning_effort,
                timeout=args.request_timeout,
                max_retries=args.max_retries,
                pricing=pricing,
                extra_headers=spec["extra_headers"],
                budget=budget,
                redact_base_url=args.redact_base_url,
            )
            with write_lock:
                with open(ckpt_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ep) + "\n")
                    fh.flush()
            return ep

        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
                futs = [pool.submit(_run_and_checkpoint, pair) for pair in pending]
                for fut in concurrent.futures.as_completed(futs):
                    ep = fut.result()
                    if ep is None:
                        continue
                    completed[(int(ep["tier"]), int(ep["seed"]))] = ep

        ordered_eps = [completed[p] for p in pairs if p in completed]
        docking_eps, budget_aborted_eps = partition_episodes_by_status(ordered_eps)
        records = [_episode_to_record(ep) for ep in docking_eps]
        summary = summarize_records(records, reference_records=classical_ref)
        model_cost = sum(float(ep.get("cost_usd", 0.0)) for ep in ordered_eps)
        model_prompt_toks = sum(int(ep.get("prompt_tokens", 0)) for ep in ordered_eps)
        model_comp_toks = sum(int(ep.get("completion_tokens", 0)) for ep in ordered_eps)
        all_verified = all(bool(ep.get("replay_verified", False)) for ep in ordered_eps)

        label = f"{prov}:{model}"
        named_summaries.append((label[:24], summary))
        model_reports.append(
            {
                "provider": prov,
                "model": model,
                "checkpoint_jsonl": str(ckpt_path),
                "episodes_completed": len(docking_eps),
                "episodes_budget_aborted": len(budget_aborted_eps),
                "budget_aborted_pairs": [[int(ep["tier"]), int(ep["seed"])] for ep in budget_aborted_eps],
                "episodes_requested": len(pairs),
                "all_replay_hashes_verified": all_verified,
                "total_prompt_tokens": model_prompt_toks,
                "total_completion_tokens": model_comp_toks,
                "total_cost_usd": round(model_cost, 6),
                "summary": summary,
            }
        )

    table = format_summary_table(named_summaries)
    print(table)

    full_report = {
        "library_path": lib_path,
        "library_sha256": lib_sha256,
        "library_sha256_verified": lib_sha256_verified,
        "encoding": args.encoding,
        "history_turns": args.history_turns,
        "system_instruction": args.system_instruction,
        "max_turns": args.max_turns,
        "max_invalid_actions": args.max_invalid_actions,
        "max_length_cutoff_recoveries": args.max_length_cutoff_recoveries,
        "temperature": args.temperature,
        "tiers": tiers,
        "seed_start": args.seed_start,
        "seed_count": args.seed_count,
        "provider_budgets": {
            p: b.snapshot()
            for p, b in budgets.items()
            if p in _AUTO_PROVIDERS or any(t[0] == p for t in targets)
        },
        "models": model_reports,
        "summary_table": table,
    }
    report_path = out_dir / "frontier_baselines_report.json"
    report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
