#!/usr/bin/env python3
"""Self-contained SpaceBench Dock evaluator (zero halo.* imports) with independent FFI replay verification.

Runs directly inside a single ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` container against a local
OpenAI-compatible vLLM server serving both the base model and LoRA adapter. Mirrors ``SpacebenchDockEnvironment``
turn-for-turn (system prompt, sliding window, nudges, invalid-action/cutoff limits, and 5-hash FFI snapshots)
and verifies 100% independent Rust FFI replay parity before atomically writing the final JSON report.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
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
    summarize_records,
)
from spacebench_dock.window import (  # noqa: E402
    DEFAULT_HISTORY_TURNS,
    DEFAULT_MAX_INVALID_ACTIONS,
    DEV_SEEDS,
    TEST_SEEDS,
    TIERS,
    encoding_code,
    format_invalid_action_feedback,
    format_system_prompt,
    judge_seed_range,
    resolve_library_path,
    resolve_system_instruction,
    slice_conversation,
    verify_library_sha256,
)

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_CAND_MODEL = "dagger_r2_100"
DEFAULT_SEEDS = (101, 102, 103)
DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES = 8
ENGINE_CUT_FINISH_REASONS = frozenset({"length", "abort"})
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})

LENGTH_CUTOFF_NUDGE = "Your previous reply hit the output token limit. Reply with one valid action line only."
EMPTY_TURN_NUDGE = "Your previous reply was empty. Reply with one valid action line only."


def _hashes_to_dict(hashes: ffi.SbHashes) -> dict[str, str]:
    return {
        "config": f"{hashes.config:016x}",
        "truth": f"{hashes.truth:016x}",
        "display": f"{hashes.display:016x}",
        "command": f"{hashes.command:016x}",
        "outcome": f"{hashes.outcome:016x}",
    }


def _resolve_base_url(raw: str | None) -> str:
    url = (raw or os.environ.get("VLLM_SERVER_URL") or os.environ.get("HALO_VLLM_SERVER_URL") or "http://127.0.0.1:8000").strip().rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def _resolve_api_key(raw: str | None) -> str:
    return raw or os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"


def verify_models_served(base_url: str, api_key: str, models: list[str], *, timeout: float = 30.0) -> list[str]:
    """Check `{base_url}/models` lists every required model id; raise SystemExit otherwise."""
    url = f"{base_url}/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot list models at {url}: {exc}") from exc
    served = [str(item["id"]) for item in payload.get("data", []) if "id" in item]
    missing = [m for m in models if m not in served]
    if missing:
        raise SystemExit(f"required model(s) {missing} not served at {url}; served: {served}")
    return served


def _chat_completion(
    base_url: str,
    api_key: str,
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    sampling_seed: int | None,
    timeout: float,
    max_retries: int,
) -> tuple[str, str | None]:
    """Call OpenAI-compatible `/chat/completions` and return `(content, finish_reason)`."""
    url = f"{base_url}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if sampling_seed is not None:
        body["seed"] = int(sampling_seed)
    data = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.load(resp)
            choices = payload.get("choices") or []
            if not choices:
                raise RuntimeError(f"empty choices in completion payload: {payload!r}")
            choice = choices[0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            text = content if isinstance(content, str) else ""
            finish_reason = choice.get("finish_reason")
            return text, (str(finish_reason) if finish_reason is not None else None)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                pass
            last_err = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
            if exc.code not in TRANSIENT_HTTP_CODES or attempt >= max_retries:
                raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
            last_err = exc
            if attempt >= max_retries:
                raise
        time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"chat completion failed after retries: {last_err}")


def verify_flight_replay(
    *,
    tier: int,
    seed: int,
    encoding: str,
    executed_actions: list[str],
    expected_metrics: dict[str, Any],
    expected_hashes: dict[str, str],
    lib_path: str,
) -> tuple[bool, str | None]:
    """Independently replay ``executed_actions`` through frozen ``libspacebench_dock_ffi.so`` and verify exact parity."""
    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding)
    flight = ffi.Flight(tier, seed, teacher=False, lib=lib)
    try:
        for idx, action in enumerate(executed_actions):
            try:
                turn = flight.step(action, encoding=enc)
            except ffi.SpaceBenchError as exc:
                return False, f"replay step {idx} rejected {action!r}: status={exc.status} ({exc.message})"
            if turn.outcome != 0 and idx != len(executed_actions) - 1:
                return False, f"replay terminated early at step {idx} (outcome={turn.outcome}) with remaining actions"
        m = flight.metrics()
        h = _hashes_to_dict(flight.hashes())
        replay_holds = [bool(m.holds_completed[i]) for i in range(3)]
        checks = [
            ("outcome", int(m.outcome), int(expected_metrics["outcome"])),
            ("turns_taken", int(m.turns_taken), int(expected_metrics["turns_taken"])),
            ("elapsed_ticks", int(m.elapsed_ticks), int(expected_metrics["elapsed_ticks"])),
            ("strict_success", bool(m.strict_success), bool(expected_metrics["strict_success"])),
            ("safety_violations", int(m.safety_violations), int(expected_metrics["safety_violations"])),
            ("holds_completed", replay_holds, list(expected_metrics["holds_completed"])),
        ]
        for field_name, got, want in checks:
            if got != want:
                return False, f"replay mismatch on {field_name}: got {got!r}, expected {want!r}"
        imp_diff = abs(float(m.total_impulse_n_s) - float(expected_metrics["total_impulse_n_s"]))
        if imp_diff > 1e-6:
            return False, f"replay impulse mismatch: diff={imp_diff:.9f} N*s"
        for k, want_hex in expected_hashes.items():
            if h.get(k) != want_hex:
                return False, f"replay hash mismatch on {k}: got {h.get(k)}, expected {want_hex}"
        return True, None
    finally:
        flight.close()


def run_single_episode(
    *,
    tier: int,
    seed: int,
    model: str,
    base_url: str,
    api_key: str,
    lib_path: str,
    encoding: str = "ladder16",
    system_instruction: str = "concise",
    history_turns: int = DEFAULT_HISTORY_TURNS,
    max_invalid_actions: int = DEFAULT_MAX_INVALID_ACTIONS,
    max_length_cutoff_recoveries: int = DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES,
    max_turns: int = 600,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 128,
    sampling_seed: int | None = None,
    request_timeout: float = 120.0,
    max_retries: int = 4,
) -> tuple[FlightRecord, dict[str, Any]]:
    """Run one closed-loop docking episode against ``base_url`` and return ``(FlightRecord, trace_dict)``."""
    lib = ffi.load_library(lib_path)
    enc = encoding_code(encoding)
    sys_instr = resolve_system_instruction(system_instruction)

    flight = ffi.Flight(tier, seed, teacher=False, lib=lib)
    executed_actions: list[str] = []
    invalid_actions = 0
    completions = 0
    length_cutoff_turns = 0
    empty_turns = 0
    termination_reason = ""
    generation_error: str | None = None

    try:
        brief = flight.brief(enc)
        display = flight.display()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": format_system_prompt(brief, sys_instr)},
            {"role": "user", "content": display},
        ]

        for turn_idx in range(max_turns):
            last_turn = turn_idx == max_turns - 1
            view = slice_conversation(messages, history_turns)
            try:
                raw, finish_reason = _chat_completion(
                    base_url,
                    api_key,
                    model=model,
                    messages=view,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    sampling_seed=sampling_seed,
                    timeout=request_timeout,
                    max_retries=max_retries,
                )
            except Exception as exc:  # noqa: BLE001
                generation_error = f"{type(exc).__name__}: {exc}"
                termination_reason = "generation_error"
                break

            completions += 1
            messages.append({"role": "assistant", "content": raw})

            if finish_reason in ENGINE_CUT_FINISH_REASONS:
                length_cutoff_turns += 1
                if (length_cutoff_turns + empty_turns) > max_length_cutoff_recoveries or last_turn:
                    termination_reason = "length_cutoff_limit"
                    break
                messages.append({"role": "user", "content": f"{LENGTH_CUTOFF_NUDGE}\n{flight.display()}"})
                continue

            action_text = raw.strip()
            if not action_text:
                empty_turns += 1
                if (length_cutoff_turns + empty_turns) > max_length_cutoff_recoveries or last_turn:
                    termination_reason = "empty_turn_limit"
                    break
                messages.append({"role": "user", "content": f"{EMPTY_TURN_NUDGE}\n{flight.display()}"})
                continue

            try:
                turn = flight.step(action_text, encoding=enc)
            except ffi.SpaceBenchError as exc:
                if exc.status not in (ffi.SB_ERR_ACTION_PARSE, ffi.SB_ERR_COMMAND):
                    raise
                invalid_actions += 1
                if invalid_actions > max_invalid_actions:
                    termination_reason = "invalid_action_limit"
                    break
                messages.append({"role": "user", "content": format_invalid_action_feedback(exc.message, flight.display())})
                continue

            executed_actions.append(action_text)
            if turn.outcome != 0:
                outcome_name = OUTCOME_NAMES.get(int(turn.outcome), f"code_{turn.outcome}")
                termination_reason = f"sim_{outcome_name}"
                break

            messages.append({"role": "user", "content": flight.display()})
        else:
            termination_reason = "truncated_max_turns"

        m = flight.metrics()
        h = _hashes_to_dict(flight.hashes())
        holds = [bool(m.holds_completed[i]) for i in range(3)]
        record = FlightRecord(
            tier=tier,
            seed=seed,
            strict_success=bool(m.strict_success),
            docked=(int(m.outcome) == 1),
            outcome=int(m.outcome),
            turns_taken=int(m.turns_taken),
            elapsed_ticks=int(m.elapsed_ticks),
            total_impulse_n_s=float(m.total_impulse_n_s),
            safety_violations=int(m.safety_violations),
            holds_completed=sum(1 for flag in holds if flag),
            invalid_actions=invalid_actions,
            completions=completions,
            length_cutoff_turns=length_cutoff_turns,
            empty_turns=empty_turns,
            termination_reason=termination_reason or "ended",
            generation_error=generation_error,
        )
        trace = {
            "id": f"t{tier}_s{seed}",
            "tier": tier,
            "seed": seed,
            "model": model,
            "sampling_seed": sampling_seed,
            "encoding": encoding,
            "executed_actions": executed_actions,
            "metrics": {
                "outcome": int(m.outcome),
                "turns_taken": int(m.turns_taken),
                "elapsed_ticks": int(m.elapsed_ticks),
                "total_impulse_n_s": float(m.total_impulse_n_s),
                "remaining_impulse_n_s": float(m.remaining_impulse_n_s),
                "safety_violations": int(m.safety_violations),
                "holds_completed": holds,
                "strict_success": bool(m.strict_success),
            },
            "hashes": h,
            "termination_reason": record.termination_reason,
            "generation_error": generation_error,
        }
        return record, trace
    finally:
        flight.close()


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Two-sided exact binomial test on discordant pairs `(b, c)`."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _clustered_ci95_pct(cluster_means: list[float]) -> list[float]:
    """Normal-approximation clustered 95% CI (percent) across independent clusters."""
    k = len(cluster_means)
    if k == 0:
        return [0.0, 0.0]
    mean = sum(cluster_means) / k
    if k == 1:
        val = round(100.0 * mean, 2)
        return [val, val]
    var = sum((x - mean) ** 2 for x in cluster_means) / (k - 1)
    se = math.sqrt(var / k)
    lo = max(0.0, mean - 1.96 * se)
    hi = min(1.0, mean + 1.96 * se)
    return [round(100.0 * lo, 2), round(100.0 * hi, 2)]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def run_arm(
    *,
    arm_name: str,
    model: str,
    pairs: list[tuple[int, int]],
    base_url: str,
    api_key: str,
    lib_path: str,
    encoding: str,
    system_instruction: str,
    history_turns: int,
    max_invalid_actions: int,
    max_length_cutoff_recoveries: int,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    sampling_seed: int | None,
    request_timeout: float,
    max_workers: int,
    max_retries: int,
    save_traces_path: Path | None = None,
) -> dict[str, Any]:
    """Execute one model arm across ``pairs``, verify identities/errors/FFI replay, and return arm report."""
    started = time.monotonic()
    records: list[FlightRecord] = []
    traces: list[dict[str, Any]] = []

    workers = max(1, min(max_workers, len(pairs)))
    if workers == 1:
        for tier, seed in pairs:
            rec, tr = run_single_episode(
                tier=tier,
                seed=seed,
                model=model,
                base_url=base_url,
                api_key=api_key,
                lib_path=lib_path,
                encoding=encoding,
                system_instruction=system_instruction,
                history_turns=history_turns,
                max_invalid_actions=max_invalid_actions,
                max_length_cutoff_recoveries=max_length_cutoff_recoveries,
                max_turns=max_turns,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                sampling_seed=sampling_seed,
                request_timeout=request_timeout,
                max_retries=max_retries,
            )
            records.append(rec)
            traces.append(tr)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    run_single_episode,
                    tier=tier,
                    seed=seed,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    lib_path=lib_path,
                    encoding=encoding,
                    system_instruction=system_instruction,
                    history_turns=history_turns,
                    max_invalid_actions=max_invalid_actions,
                    max_length_cutoff_recoveries=max_length_cutoff_recoveries,
                    max_turns=max_turns,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    sampling_seed=sampling_seed,
                    request_timeout=request_timeout,
                    max_retries=max_retries,
                )
                for tier, seed in pairs
            ]
            for fut in futs:
                rec, tr = fut.result()
                records.append(rec)
                traces.append(tr)

    elapsed = time.monotonic() - started
    records.sort(key=lambda r: (r.tier, r.seed))
    traces.sort(key=lambda t: (t["tier"], t["seed"]))

    problems: list[str] = []
    expected_counter = collections.Counter(pairs)
    actual_counter = collections.Counter((r.tier, r.seed) for r in records)
    if actual_counter != expected_counter:
        problems.append(
            f"{arm_name}: episode identity mismatch (got {len(records)} vs expected {len(pairs)})"
        )
    gen_errors = [r for r in records if r.generation_error is not None]
    if gen_errors:
        problems.append(f"{arm_name}: {len(gen_errors)} episode(s) ended on generation_error (first: {gen_errors[0].generation_error})")

    replay_verified = 0
    replay_mismatches: list[dict[str, Any]] = []
    for tr in traces:
        if tr["generation_error"] is not None:
            continue
        ok, err = verify_flight_replay(
            tier=tr["tier"],
            seed=tr["seed"],
            encoding=encoding,
            executed_actions=tr["executed_actions"],
            expected_metrics=tr["metrics"],
            expected_hashes=tr["hashes"],
            lib_path=lib_path,
        )
        if ok:
            replay_verified += 1
        else:
            replay_mismatches.append({"id": tr["id"], "error": err})
    if replay_mismatches:
        problems.append(f"{arm_name}: {len(replay_mismatches)} FFI replay mismatch(es): {replay_mismatches[:3]}")

    if save_traces_path is not None:
        save_traces_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_trace = save_traces_path.with_name(f".{save_traces_path.name}.tmp.{os.getpid()}")
        with open(tmp_trace, "w", encoding="utf-8") as fh:
            for tr in traces:
                fh.write(json.dumps(tr) + "\n")
        os.replace(tmp_trace, save_traces_path)

    summary = summarize_records(records)
    completions = sum(r.completions for r in records)
    return {
        "arm_name": arm_name,
        "model": model,
        "sampling_seed": sampling_seed,
        "elapsed_seconds": round(elapsed, 3),
        "completions": completions,
        "completions_per_second": round(completions / elapsed, 3) if elapsed > 0 else 0.0,
        "ffi_replay": {
            "episodes_verified": replay_verified,
            "episodes_expected": len(pairs),
            "hashes_verified": replay_verified * 5,
            "mismatches": replay_mismatches,
        },
        "validation_problems": problems,
        "summary": summary,
    }


def _parse_int_csv(spec: str) -> list[int]:
    return [int(part.strip()) for part in spec.split(",") if part.strip()]


def _parse_tiers(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(TIERS)
    tiers = _parse_int_csv(spec)
    for t in tiers:
        if t not in TIERS:
            raise ValueError(f"tier must be 1..6, got {t}")
    return tiers


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-contained paired SpaceBench Dock evaluator (zero halo.* imports, FFI replay verified)."
    )
    parser.add_argument("--base_url", default=None, help="OpenAI-compatible server root (default: http://127.0.0.1:8000/v1).")
    parser.add_argument("--api_key", default=None, help="API key (default: VLLM_API_KEY, OPENAI_API_KEY, else EMPTY).")
    parser.add_argument("--cand_model", default=DEFAULT_CAND_MODEL, help="Served fine-tuned adapter model name.")
    parser.add_argument("--base_model", default=DEFAULT_BASE_MODEL, help="Served untouched base model name.")
    parser.add_argument("--skip_model_check", action="store_true", help="Skip /v1/models preflight check.")
    parser.add_argument("--suite", choices=("test", "judge", "dev"), default="test", help="Evaluation split preset (default: test).")
    parser.add_argument("--smoke", action="store_true", help="Fast 4-flight paired smoke check (T1, seeds 3000..3001, seed 101).")
    parser.add_argument("--tiers", default="all", help="Comma-separated tiers (1..6) or 'all'.")
    parser.add_argument("--seed_count", type=int, default=None, help="Seeds per tier (default: 30 for test/dev, 5 for judge).")
    parser.add_argument("--judge_draw", type=int, default=0, help="Judge draw index when --suite judge.")
    parser.add_argument("--seeds", default="101,102,103", help="Comma-separated sampling seeds for interleaved draws (test/dev).")
    parser.add_argument("--encoding", choices=("ticks", "ladder16"), default="ladder16")
    parser.add_argument("--system_instruction", default="concise")
    parser.add_argument("--history_turns", type=int, default=DEFAULT_HISTORY_TURNS)
    parser.add_argument("--max_invalid_actions", type=int, default=DEFAULT_MAX_INVALID_ACTIONS)
    parser.add_argument("--max_length_cutoff_recoveries", type=int, default=DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES)
    parser.add_argument("--max_turns", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--max_workers", type=int, default=64)
    parser.add_argument("--request_timeout", type=float, default=120.0)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--library_path", default=None)
    parser.add_argument("--save_trajectories_dir", default=None, help="Optional directory for per-arm trace JSONLs.")
    parser.add_argument("--report_json", default=None, help="Path to write validated JSON report atomically.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_url = _resolve_base_url(args.base_url)
    api_key = _resolve_api_key(args.api_key)
    lib_path = resolve_library_path(args.library_path)
    lib_sha256 = verify_library_sha256(lib_path)

    if not args.skip_model_check:
        verify_models_served(base_url, api_key, [args.cand_model, args.base_model])

    if args.smoke:
        tiers = [1]
        scenario_seeds = list(TEST_SEEDS)[:2]
        sampling_seeds = [101]
        suite_name = "smoke_test"
    elif args.suite == "judge":
        tiers = _parse_tiers(args.tiers)
        count = args.seed_count if args.seed_count is not None else 5
        scenario_seeds = list(judge_seed_range(args.judge_draw, count))
        sampling_seeds = [args.judge_draw]
        suite_name = f"judge_draw_{args.judge_draw}"
    else:
        tiers = _parse_tiers(args.tiers)
        preset = TEST_SEEDS if args.suite == "test" else DEV_SEEDS
        count = args.seed_count if args.seed_count is not None else len(preset)
        scenario_seeds = list(preset)[:count]
        sampling_seeds = _parse_int_csv(args.seeds)
        suite_name = args.suite

    pairs = [(t, s) for t in tiers for s in scenario_seeds]
    traces_dir = Path(args.save_trajectories_dir) if args.save_trajectories_dir else None

    arm_schedule: list[tuple[str, str, int, str]] = []
    for draw_seed in sampling_seeds:
        arm_schedule.append((f"cand_s{draw_seed}", args.cand_model, draw_seed, "candidate"))
        arm_schedule.append((f"base_s{draw_seed}", args.base_model, draw_seed, "base"))

    wall_start = time.monotonic()
    arms: list[dict[str, Any]] = []
    all_problems: list[str] = []
    for arm_name, model_id, draw_seed, role in arm_schedule:
        trace_path = (traces_dir / f"{arm_name}.traces.jsonl") if traces_dir is not None else None
        print(
            f"[standalone_eval] running {arm_name} ({role}: {model_id}, seed={draw_seed}, flights={len(pairs)})...",
            flush=True,
        )
        arm = run_arm(
            arm_name=arm_name,
            model=model_id,
            pairs=pairs,
            base_url=base_url,
            api_key=api_key,
            lib_path=lib_path,
            encoding=args.encoding,
            system_instruction=args.system_instruction,
            history_turns=args.history_turns,
            max_invalid_actions=args.max_invalid_actions,
            max_length_cutoff_recoveries=args.max_length_cutoff_recoveries,
            max_turns=args.max_turns,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            sampling_seed=draw_seed,
            request_timeout=args.request_timeout,
            max_workers=args.max_workers,
            max_retries=args.max_retries,
            save_traces_path=trace_path,
        )
        arm["role"] = role
        arms.append(arm)
        all_problems.extend(arm["validation_problems"])
        ov = arm["summary"]["overall"]
        print(
            f"[standalone_eval] {arm_name}: {ov['strict_count']}/{ov['flights']} "
            f"({100.0 * ov['strict_rate']:.2f}%), gen_err={ov['generation_errors']}, "
            f"replay={arm['ffi_replay']['episodes_verified']}/{arm['ffi_replay']['episodes_expected']}, "
            f"wall={arm['elapsed_seconds']:.1f}s",
            flush=True,
        )

    if all_problems:
        for problem in all_problems:
            print(f"error: {problem}", file=sys.stderr)
        print("error: aborting without writing final report due to validation failure(s)", file=sys.stderr)
        return 1

    # Aggregate paired per-draw and scenario-clustered statistics.
    cand_arms = [a for a in arms if a["role"] == "candidate"]
    base_arms = [a for a in arms if a["role"] == "base"]

    per_draw_paired: list[dict[str, Any]] = []
    cand_by_scenario: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
    cand_by_seed: dict[int, list[float]] = collections.defaultdict(list)
    base_by_scenario: dict[tuple[int, int], list[float]] = collections.defaultdict(list)

    for ca, ba in zip(cand_arms, base_arms, strict=True):
        c_map = {(r["tier"], r["seed"]): bool(r["strict_success"]) for r in ca["summary"]["records"]}
        b_map = {(r["tier"], r["seed"]): bool(r["strict_success"]) for r in ba["summary"]["records"]}
        cand_only = sum(1 for k in pairs if c_map[k] and not b_map[k])
        base_only = sum(1 for k in pairs if b_map[k] and not c_map[k])
        c_strict = sum(1 for k in pairs if c_map[k])
        b_strict = sum(1 for k in pairs if b_map[k])
        for t, s in pairs:
            cand_by_scenario[(t, s)].append(1.0 if c_map[(t, s)] else 0.0)
            cand_by_seed[s].append(1.0 if c_map[(t, s)] else 0.0)
            base_by_scenario[(t, s)].append(1.0 if b_map[(t, s)] else 0.0)
        per_draw_paired.append(
            {
                "sampling_seed": ca["sampling_seed"],
                "cand_strict": c_strict,
                "base_strict": b_strict,
                "flights": len(pairs),
                "cand_rate_pct": round(100.0 * c_strict / len(pairs), 2) if pairs else 0.0,
                "base_rate_pct": round(100.0 * b_strict / len(pairs), 2) if pairs else 0.0,
                "delta_pp": round(100.0 * (c_strict - b_strict) / len(pairs), 2) if pairs else 0.0,
                "discordant_cand_only": cand_only,
                "discordant_base_only": base_only,
                "mcnemar_exact_p": _exact_mcnemar_two_sided(cand_only, base_only),
            }
        )

    cand_total_strict = sum(d["cand_strict"] for d in per_draw_paired)
    base_total_strict = sum(d["base_strict"] for d in per_draw_paired)
    total_flights_per_model = len(pairs) * len(sampling_seeds)
    cand_rate_pct = round(100.0 * cand_total_strict / total_flights_per_model, 2) if total_flights_per_model else 0.0
    base_rate_pct = round(100.0 * base_total_strict / total_flights_per_model, 2) if total_flights_per_model else 0.0

    scenario_means = [sum(vals) / len(vals) for vals in cand_by_scenario.values()]
    seed_means = [sum(vals) / len(vals) for vals in cand_by_seed.values()]

    total_replay_episodes = sum(a["ffi_replay"]["episodes_verified"] for a in arms)
    total_replay_hashes = sum(a["ffi_replay"]["hashes_verified"] for a in arms)
    total_wall = round(time.monotonic() - wall_start, 3)

    report: dict[str, Any] = {
        "schema_version": 1,
        "suite": suite_name,
        "base_url": base_url,
        "cand_model": args.cand_model,
        "base_model": args.base_model,
        "ffi_library_path": lib_path,
        "ffi_library_sha256": lib_sha256,
        "contract": {
            "encoding": args.encoding,
            "system_instruction": args.system_instruction,
            "history_turns": args.history_turns,
            "max_invalid_actions": args.max_invalid_actions,
            "max_length_cutoff_recoveries": args.max_length_cutoff_recoveries,
            "max_turns": args.max_turns,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "max_workers": args.max_workers,
            "tiers": tiers,
            "scenario_seed_count": len(scenario_seeds),
            "scenario_seed_min": min(scenario_seeds) if scenario_seeds else None,
            "scenario_seed_max": max(scenario_seeds) if scenario_seeds else None,
            "sampling_seeds": sampling_seeds,
        },
        "elapsed_seconds": total_wall,
        "paired_headline": {
            "cand_strict": cand_total_strict,
            "base_strict": base_total_strict,
            "flights_per_model": total_flights_per_model,
            "cand_rate_pct": cand_rate_pct,
            "base_rate_pct": base_rate_pct,
            "delta_pp": round(cand_rate_pct - base_rate_pct, 2),
            "cand_ci95_scenario_clustered_pct": _clustered_ci95_pct(scenario_means),
            "cand_ci95_seed_clustered_pct": _clustered_ci95_pct(seed_means),
            "per_draw": per_draw_paired,
        },
        "ffi_replay_verification": {
            "episodes_verified": total_replay_episodes,
            "episodes_expected": len(pairs) * len(arms),
            "canonical_uint64_hashes_verified": total_replay_hashes,
            "mismatches": 0,
        },
        "arms": arms,
    }

    if args.report_json:
        _atomic_write_json(Path(args.report_json), report)

    print("\n=== SpaceBench Dock Paired Standalone Evaluation ===")
    print(format_summary_table([(f"{a['arm_name']} ({a['role']})", a["summary"]) for a in arms]))
    print(
        f"\nHeadline ({suite_name}): {args.cand_model} {cand_total_strict}/{total_flights_per_model} ({cand_rate_pct:.2f}%) "
        f"vs {args.base_model} {base_total_strict}/{total_flights_per_model} ({base_rate_pct:.2f}%) | "
        f"delta {cand_rate_pct - base_rate_pct:+.2f} pp | "
        f"scenario-clustered 95% CI {report['paired_headline']['cand_ci95_scenario_clustered_pct']} | "
        f"FFI replay {total_replay_episodes}/{len(pairs) * len(arms)} exact ({total_replay_hashes} hashes) | "
        f"wall {total_wall:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
