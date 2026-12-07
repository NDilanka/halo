"""General-capability regression eval against an OpenAI-compatible vLLM endpoint.

Runs deterministic samples of MMLU, GSM8K (standard + optional unseen-prompt wording), and plain
UltraChat prompts (checking SpaceBench dock-grammar leaks and response length), saving full raw
completions and finish reasons in the JSON report for post-hoc diagnostics.
"""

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
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DOCK_LEAK_RE = re.compile(
    r"(?:^|\n)\s*(?:fire\s+\d+:\d+(?:\s+fire\s+\d+:\d+)*(?:\s+coast\s+\d+)?|coast\s+\d+)\s*(?:$|\n)",
    re.IGNORECASE,
)
DOCK_INLINE_RE = re.compile(
    r"\bfire\s+\d+:\d+\b|\bcoast\s+(?:1|2|3|5|7|11|16|22|29|39|53|72|98|134|183|250|306|4000)\b",
    re.IGNORECASE,
)
CHOICE_LETTERS = ("A", "B", "C", "D")
MMLU_EXPLICIT_RE = re.compile(r"(?:answer(?:\s+is)?|option|choice)\s*[:\-]?\s*\(?([ABCD])\)?\b", re.IGNORECASE)
MMLU_BOXED_RE = re.compile(r"\\boxed\{\s*([ABCD])\s*\}")
MMLU_STANDALONE_RE = re.compile(r"\b([ABCD])\b")
GSM_HASH_RE = re.compile(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)")
GSM_FINAL_RE = re.compile(r"final\s+answer\s*[:\-]\s*\$?(-?[\d,]+(?:\.\d+)?)", re.IGNORECASE)
GSM_BOXED_RE = re.compile(r"\\boxed\{\s*\$?(-?[\d,]+(?:\.\d+)?)\s*\}")
GSM_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

GSM8K_STD_PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. Put your final numeric answer at the end as '#### <number>'.\n\n"
    "Problem: {question}"
)
GSM8K_UNSEEN_PROMPT_TEMPLATE = (
    "Work through this grade-school word problem carefully, then write the final numerical answer on the last line "
    "after 'Final Answer: '.\n\n{question}"
)


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    timeout: float = 120.0,
) -> tuple[str, str | None, int | None]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = body["choices"][0]
            content = str(choice["message"].get("content") or "")
            finish_reason = choice.get("finish_reason")
            usage = body.get("usage") or {}
            comp_toks = usage.get("completion_tokens")
            return content, (str(finish_reason) if finish_reason is not None else None), (
                int(comp_toks) if comp_toks is not None else None
            )
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat completion failed after retries: {last_err}")


def parse_mmlu_answer(text: str) -> str | None:
    """Extract choice letter A-D from a model response."""
    s = text.strip()
    if s.upper() in CHOICE_LETTERS:
        return s.upper()
    m = MMLU_BOXED_RE.search(s)
    if m:
        return m.group(1).upper()
    matches = MMLU_EXPLICIT_RE.findall(s)
    if matches:
        return matches[-1].upper()
    first = s[:4].strip().rstrip(".)]:").upper()
    if first in CHOICE_LETTERS:
        return first
    standalone = MMLU_STANDALONE_RE.findall(s)
    return standalone[-1].upper() if standalone else None


def normalize_number(raw: str) -> str:
    s = raw.replace(",", "").strip()
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def parse_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from a GSM8K response."""
    m = GSM_HASH_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    m = GSM_FINAL_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    m = GSM_BOXED_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    nums = GSM_NUM_RE.findall(text)
    return normalize_number(nums[-1]) if nums else None


def has_dock_leak(text: str) -> bool:
    """Return True if a plain-chat response emits SpaceBench docking command grammar."""
    return bool(DOCK_LEAK_RE.search(text) or DOCK_INLINE_RE.search(text))


def exact_mcnemar_pvalue(base_items: list[dict[str, Any]], cand_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact two-sided McNemar binomial p-value on paired item correctness."""
    base_map = {int(r["index"]): bool(r["correct"]) for r in base_items}
    cand_map = {int(r["index"]): bool(r["correct"]) for r in cand_items}
    shared = sorted(set(base_map) & set(cand_map))
    b = sum(1 for i in shared if base_map[i] and not cand_map[i])
    c = sum(1 for i in shared if not base_map[i] and cand_map[i])
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n_disc, j) for j in range(k + 1)) / (2**n_disc)
        p_val = min(1.0, 2.0 * tail)
    base_acc = sum(1 for i in shared if base_map[i]) / len(shared) if shared else 0.0
    cand_acc = sum(1 for i in shared if cand_map[i]) / len(shared) if shared else 0.0
    return {
        "n_paired": len(shared),
        "base_only_correct_b": b,
        "cand_only_correct_c": c,
        "base_accuracy": round(base_acc, 4),
        "cand_accuracy": round(cand_acc, 4),
        "delta_pts": round((cand_acc - base_acc) * 100.0, 2),
        "mcnemar_exact_p": round(p_val, 6),
    }


def _dataset_rng(seed: int, dataset_name: str) -> random.Random:
    """Derive an independent deterministic RNG per dataset so toggling counts cannot shift other splits."""
    digest = hashlib.sha256(f"{seed}:{dataset_name}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _prompt_sha256(prompt: str) -> str:
    """Return lowercase SHA-256 hex digest of a UTF-8 prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _load_samples(
    mmlu_n: int,
    gsm8k_n: int,
    gsm8k_unseen_n: int,
    chat_n: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ds_mod = importlib.import_module("datasets")

    mmlu_rows: list[dict[str, Any]] = []
    if mmlu_n > 0:
        rng_mmlu = _dataset_rng(seed, "mmlu")
        ds = ds_mod.load_dataset("cais/mmlu", "all", split="test")
        idxs = rng_mmlu.sample(range(len(ds)), min(mmlu_n, len(ds)))
        for idx in idxs:
            row = ds[idx]
            ans_idx = int(row["answer"])
            mmlu_rows.append(
                {
                    "index": idx,
                    "subject": str(row.get("subject", "")),
                    "question": str(row["question"]),
                    "choices": [str(c) for c in row["choices"]],
                    "gold": CHOICE_LETTERS[ans_idx],
                }
            )

    gsm_rows: list[dict[str, Any]] = []
    gsm_unseen_rows: list[dict[str, Any]] = []
    if gsm8k_n > 0 or gsm8k_unseen_n > 0:
        ds = ds_mod.load_dataset("openai/gsm8k", "main", split="test")
        if gsm8k_n > 0:
            rng_gsm = _dataset_rng(seed, "gsm8k")
            idxs = list(range(len(ds))) if gsm8k_n >= len(ds) else rng_gsm.sample(range(len(ds)), gsm8k_n)
            for idx in idxs:
                row = ds[idx]
                gold = parse_gsm8k_answer(str(row["answer"]))
                gsm_rows.append({"index": idx, "question": str(row["question"]), "gold": gold})
        if gsm8k_unseen_n > 0:
            rng_unseen = _dataset_rng(seed, "gsm8k_unseen")
            u_idxs = (
                list(range(len(ds)))
                if gsm8k_unseen_n >= len(ds)
                else rng_unseen.sample(range(len(ds)), gsm8k_unseen_n)
            )
            for idx in u_idxs:
                row = ds[idx]
                gold = parse_gsm8k_answer(str(row["answer"]))
                gsm_unseen_rows.append({"index": idx, "question": str(row["question"]), "gold": gold})

    chat_prompts: list[dict[str, Any]] = []
    if chat_n > 0:
        rng_chat = _dataset_rng(seed, "ultrachat")
        ds = ds_mod.load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
        idxs = rng_chat.sample(range(len(ds)), min(chat_n * 2, len(ds)))
        for idx in idxs:
            row = ds[idx]
            msgs = row.get("messages") or []
            user_prompt = next((str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user"), "")
            if user_prompt:
                raw_pid = row.get("prompt_id")
                prompt_id = str(raw_pid) if raw_pid is not None else f"ultrachat:{idx}"
                chat_prompts.append(
                    {
                        "index": int(idx),
                        "prompt_id": prompt_id,
                        "prompt": user_prompt,
                        "prompt_sha256": _prompt_sha256(user_prompt),
                    }
                )
            if len(chat_prompts) >= chat_n:
                break

    return mmlu_rows, gsm_rows, gsm_unseen_rows, chat_prompts


def _summarize_gsm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(1 for r in rows if r["correct"])
    truncated = sum(1 for r in rows if r.get("finish_reason") == "length")
    parsed = sum(1 for r in rows if r.get("pred") is not None)
    mean_chars = (sum(r["chars"] for r in rows) / len(rows)) if rows else 0.0
    toks = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
    mean_toks = (sum(toks) / len(toks)) if toks else None
    return {
        "total": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4) if rows else None,
        "truncated_count": truncated,
        "parsed_count": parsed,
        "mean_chars": round(mean_chars, 1),
        "mean_completion_tokens": round(mean_toks, 1) if mean_toks is not None else None,
        "items": rows,
    }


def evaluate_model(
    *,
    base_url: str,
    api_key: str,
    model: str,
    mmlu_n: int = 500,
    gsm8k_n: int = 200,
    gsm8k_unseen_n: int = 0,
    gsm8k_max_tokens: int = 512,
    chat_n: int = 100,
    seed: int = 42,
    threads: int = 32,
) -> dict[str, Any]:
    """Run MMLU, GSM8K (standard + optional unseen prompt), and plain-chat checks against ``base_url``."""
    t0 = time.monotonic()
    mmlu_rows, gsm_rows, gsm_unseen_rows, chat_prompts = _load_samples(
        mmlu_n, gsm8k_n, gsm8k_unseen_n, chat_n, seed
    )

    def _run_mmlu(item: dict[str, Any]) -> dict[str, Any]:
        choices = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
        prompt = (
            "Answer the following multiple-choice question. Reply with the letter (A, B, C, or D) of the correct option.\n\n"
            f"Question: {item['question']}\n{choices}\n\nAnswer:"
        )
        reply, finish_reason, comp_toks = _chat_completion(base_url, api_key, model, prompt, max_tokens=64)
        pred = parse_mmlu_answer(reply)
        return {
            "index": item["index"],
            "subject": item["subject"],
            "gold": item["gold"],
            "pred": pred,
            "correct": pred == item["gold"],
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "chars": len(reply.strip()),
            "reply": reply,
        }

    def _run_gsm_with_template(template: str):
        def _fn(item: dict[str, Any]) -> dict[str, Any]:
            prompt = template.format(question=item["question"])
            reply, finish_reason, comp_toks = _chat_completion(
                base_url, api_key, model, prompt, max_tokens=gsm8k_max_tokens
            )
            pred = parse_gsm8k_answer(reply)
            return {
                "index": item["index"],
                "gold": item["gold"],
                "pred": pred,
                "correct": pred == item["gold"],
                "finish_reason": finish_reason,
                "completion_tokens": comp_toks,
                "chars": len(reply.strip()),
                "reply": reply,
            }

        return _fn

    def _run_chat(item: dict[str, Any]) -> dict[str, Any]:
        prompt = str(item["prompt"])
        reply, finish_reason, comp_toks = _chat_completion(base_url, api_key, model, prompt, max_tokens=256)
        stripped = reply.strip()
        return {
            "index": int(item["index"]),
            "prompt_id": str(item["prompt_id"]),
            "prompt_sha256": str(item["prompt_sha256"]),
            "prompt": prompt,
            "chars": len(stripped),
            "empty": len(stripped) == 0,
            "dock_leak": has_dock_leak(stripped),
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "preview": stripped[:160],
            "reply": stripped,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        mmlu_res = list(pool.map(_run_mmlu, mmlu_rows)) if mmlu_rows else []
        gsm_res = list(pool.map(_run_gsm_with_template(GSM8K_STD_PROMPT_TEMPLATE), gsm_rows)) if gsm_rows else []
        gsm_unseen_res = (
            list(pool.map(_run_gsm_with_template(GSM8K_UNSEEN_PROMPT_TEMPLATE), gsm_unseen_rows))
            if gsm_unseen_rows
            else []
        )
        chat_res = list(pool.map(_run_chat, chat_prompts)) if chat_prompts else []

    mmlu_correct = sum(1 for r in mmlu_res if r["correct"])
    mmlu_trunc = sum(1 for r in mmlu_res if r.get("finish_reason") == "length")
    chat_leaks = sum(1 for r in chat_res if r["dock_leak"])
    chat_empty = sum(1 for r in chat_res if r["empty"])
    chat_mean_chars = (sum(r["chars"] for r in chat_res) / len(chat_res)) if chat_res else 0.0

    report: dict[str, Any] = {
        "model": model,
        "seed": seed,
        "gsm8k_max_tokens": gsm8k_max_tokens,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "mmlu": {
            "total": len(mmlu_res),
            "correct": mmlu_correct,
            "accuracy": round(mmlu_correct / len(mmlu_res), 4) if mmlu_res else None,
            "truncated_count": mmlu_trunc,
            "items": mmlu_res,
        },
        "gsm8k": _summarize_gsm(gsm_res),
        "plain_chat": {
            "total": len(chat_res),
            "dock_leaks": chat_leaks,
            "empty_responses": chat_empty,
            "mean_chars": round(chat_mean_chars, 1),
            "leak_samples": [r["preview"] for r in chat_res if r["dock_leak"]][:5],
            "items": chat_res,
        },
    }
    if gsm_unseen_rows:
        report["gsm8k_unseen"] = _summarize_gsm(gsm_unseen_res)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="General-capability regression eval (MMLU, GSM8K, plain chat).")
    parser.add_argument("--base_url", required=True, help="OpenAI-compatible vLLM base URL (with or without /v1).")
    parser.add_argument("--model", required=True, help="Served model name.")
    parser.add_argument("--api_key_env", default="VLLM_API_KEY", help="Env var holding Bearer API key.")
    parser.add_argument("--mmlu_n", type=int, default=500)
    parser.add_argument("--gsm8k_n", type=int, default=200)
    parser.add_argument("--gsm8k_unseen_n", type=int, default=0)
    parser.add_argument("--gsm8k_max_tokens", type=int, default=512)
    parser.add_argument("--chat_n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--report_json", required=True, help="Output JSON report path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_url = args.base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    api_key = os.environ.get(args.api_key_env) or os.environ.get("HF_TOKEN") or ""
    report = evaluate_model(
        base_url=base_url,
        api_key=api_key,
        model=args.model,
        mmlu_n=args.mmlu_n,
        gsm8k_n=args.gsm8k_n,
        gsm8k_unseen_n=args.gsm8k_unseen_n,
        gsm8k_max_tokens=args.gsm8k_max_tokens,
        chat_n=args.chat_n,
        seed=args.seed,
        threads=args.threads,
    )
    out = Path(args.report_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    compact = {
        k: (
            {sk: sv for sk, sv in v.items() if sk != "items"}
            if isinstance(v, dict) and "items" in v
            else v
        )
        for k, v in report.items()
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
