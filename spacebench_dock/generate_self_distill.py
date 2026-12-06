"""Generate Base-model self-distilled GSM8K CoT, chat, and MMLU replay rows via vLLM.

Queries the Base model (temperature=0.0, max_tokens=1024 for GSM8K/chat and 512 for MMLU)
with strict 0-overlap deduplication against all evaluation splits, varied natural math prompts
(<=15% matching eval_general_cap.py and 0% matching the unseen eval wording), and filters to
finished (finish_reason == "stop"), verified-correct, leak-free completions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from spacebench_dock.eval_general_cap import (
    CHOICE_LETTERS,
    GSM8K_STD_PROMPT_TEMPLATE,
    _chat_completion,
    has_dock_leak,
    parse_gsm8k_answer,
    parse_mmlu_answer,
)

# 7 distinct natural math prompt phrasings: exactly 1/7 (14.3% <= 15%) matches eval_general_cap.py,
# and 0% matches GSM8K_UNSEEN_PROMPT_TEMPLATE.
GSM8K_PROMPT_VARIANTS: tuple[tuple[str, str], ...] = (
    ("std_hash", GSM8K_STD_PROMPT_TEMPLATE),
    (
        "explain_boxed",
        "Solve this math word problem step by step and show your reasoning clearly. Put the final number in \\boxed{{...}}.\n\n{question}",
    ),
    (
        "plain_steps",
        "Please solve the following math question step by step and state the final numerical answer clearly at the end.\n\n{question}",
    ),
    (
        "direct_question",
        "{question}\n\nShow your step-by-step calculation and conclude with the final answer.",
    ),
    (
        "tutor_style",
        "Walk through the arithmetic step by step to answer the question below.\n\nQuestion: {question}",
    ),
    (
        "concise_hash",
        "Solve this math problem step by step and end with '#### <number>'.\n\n{question}",
    ),
    (
        "natural_problem",
        "Here is a math problem:\n{question}\n\nReason carefully through each step and give the final number.",
    ),
)

MMLU_PROMPT_VARIANTS: tuple[tuple[str, str], ...] = (
    (
        "reason_then_letter",
        "Think through this multiple-choice question briefly, then state the correct option letter (A, B, C, or D).\n\n"
        "Question: {question}\n{choices}",
    ),
    (
        "direct_explain",
        "Choose the best option (A, B, C, or D) and briefly explain why.\n\n{question}\n{choices}",
    ),
    (
        "letter_only",
        "Answer the following multiple-choice question. Reply with the letter (A, B, C, or D) of the correct option.\n\n"
        "Question: {question}\n{choices}\n\nAnswer:",
    ),
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def generate_self_distill(
    *,
    base_url: str,
    api_key: str,
    model: str,
    output_dir: Path,
    gsm8k_train_n: int = 1800,
    chat_train_n: int = 600,
    mmlu_train_n: int = 300,
    max_tokens: int = 1024,
    mmlu_max_tokens: int = 512,
    seed: int = 20261206,
    threads: int = 64,
) -> dict[str, Any]:
    """Generate and filter Base self-distilled GSM8K, UltraChat, and MMLU replay datasets."""
    t0 = time.monotonic()
    ds_mod = importlib.import_module("datasets")
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & strictly deduplicate GSM8K train against all 1,319 GSM8K test questions
    gsm_candidates: list[dict[str, Any]] = []
    if gsm8k_train_n > 0:
        gsm_test = ds_mod.load_dataset("openai/gsm8k", "main", split="test")
        test_q_norms = {_norm_text(str(r["question"])) for r in gsm_test}
        gsm_train = ds_mod.load_dataset("openai/gsm8k", "main", split="train")
        valid_idxs = [
            i for i, r in enumerate(gsm_train) if _norm_text(str(r["question"])) not in test_q_norms
        ]
        chosen = rng.sample(valid_idxs, min(gsm8k_train_n, len(valid_idxs)))
        for k, idx in enumerate(chosen):
            row = gsm_train[idx]
            vname, tmpl = GSM8K_PROMPT_VARIANTS[k % len(GSM8K_PROMPT_VARIANTS)]
            q = str(row["question"]).strip()
            gold = parse_gsm8k_answer(str(row["answer"]))
            gsm_candidates.append(
                {
                    "train_index": idx,
                    "prompt_variant": vname,
                    "prompt": tmpl.format(question=q),
                    "gold": gold,
                }
            )

    # 2. Load & strictly deduplicate UltraChat train_sft against test_sft
    chat_candidates: list[dict[str, Any]] = []
    if chat_train_n > 0:
        uc_test = ds_mod.load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
        test_prompts: set[str] = set()
        for r in uc_test:
            msgs = r.get("messages") or []
            u0 = next((str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user"), "")
            if u0:
                test_prompts.add(_norm_text(u0))
        uc_train = ds_mod.load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
        pool_idxs = rng.sample(range(len(uc_train)), min(chat_train_n * 4, len(uc_train)))
        seen_train: set[str] = set()
        for idx in pool_idxs:
            msgs = uc_train[idx].get("messages") or []
            u0 = next((str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user"), "")
            nu = _norm_text(u0)
            if not u0 or len(u0) < 16 or len(u0) > 1500 or nu in test_prompts or nu in seen_train:
                continue
            seen_train.add(nu)
            chat_candidates.append({"train_index": idx, "prompt": u0})
            if len(chat_candidates) >= chat_train_n:
                break

    # 3. Load & strictly deduplicate MMLU auxiliary_train against cais/mmlu test
    mmlu_candidates: list[dict[str, Any]] = []
    if mmlu_train_n > 0:
        mmlu_test = ds_mod.load_dataset("cais/mmlu", "all", split="test")
        test_mmlu_norms = {_norm_text(str(r["question"])) for r in mmlu_test}
        mmlu_aux = ds_mod.load_dataset("cais/mmlu", "all", split="auxiliary_train")
        pool_idxs = rng.sample(range(len(mmlu_aux)), min(mmlu_train_n * 3, len(mmlu_aux)))
        seen_m: set[str] = set()
        for idx in pool_idxs:
            row = mmlu_aux[idx]
            q = str(row["question"]).strip()
            nq = _norm_text(q)
            if not q or nq in test_mmlu_norms or nq in seen_m:
                continue
            choices = [str(c) for c in row["choices"]]
            if len(choices) != 4:
                continue
            seen_m.add(nq)
            vname, tmpl = MMLU_PROMPT_VARIANTS[len(mmlu_candidates) % len(MMLU_PROMPT_VARIANTS)]
            ch_str = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(choices))
            mmlu_candidates.append(
                {
                    "train_index": idx,
                    "prompt_variant": vname,
                    "prompt": tmpl.format(question=q, choices=ch_str),
                    "gold": CHOICE_LETTERS[int(row["answer"])],
                }
            )
            if len(mmlu_candidates) >= mmlu_train_n:
                break

    def _run_gsm(item: dict[str, Any]) -> dict[str, Any] | None:
        reply, finish_reason, comp_toks = _chat_completion(
            base_url, api_key, model, item["prompt"], max_tokens=max_tokens
        )
        stripped = reply.strip()
        pred = parse_gsm8k_answer(stripped)
        if finish_reason != "stop" or pred != item["gold"] or len(stripped) < 20 or has_dock_leak(stripped):
            return None
        return {
            "messages": [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": stripped},
            ],
            "source": "replay_gsm8k_self_distill",
            "train_index": item["train_index"],
            "prompt_variant": item["prompt_variant"],
            "gold": item["gold"],
            "pred": pred,
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "chars": len(stripped),
        }

    def _run_chat(item: dict[str, Any]) -> dict[str, Any] | None:
        reply, finish_reason, comp_toks = _chat_completion(
            base_url, api_key, model, item["prompt"], max_tokens=max_tokens
        )
        stripped = reply.strip()
        if finish_reason != "stop" or len(stripped) < 80 or has_dock_leak(stripped):
            return None
        return {
            "messages": [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": stripped},
            ],
            "source": "replay_chat_self_distill",
            "train_index": item["train_index"],
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "chars": len(stripped),
        }

    def _run_mmlu(item: dict[str, Any]) -> dict[str, Any] | None:
        reply, finish_reason, comp_toks = _chat_completion(
            base_url, api_key, model, item["prompt"], max_tokens=mmlu_max_tokens
        )
        stripped = reply.strip()
        pred = parse_mmlu_answer(stripped)
        if finish_reason != "stop" or pred != item["gold"] or not stripped or has_dock_leak(stripped):
            return None
        return {
            "messages": [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": stripped},
            ],
            "source": "replay_mmlu_self_distill",
            "train_index": item["train_index"],
            "prompt_variant": item["prompt_variant"],
            "gold": item["gold"],
            "pred": pred,
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "chars": len(stripped),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        gsm_kept = [r for r in pool.map(_run_gsm, gsm_candidates) if r is not None]
        chat_kept = [r for r in pool.map(_run_chat, chat_candidates) if r is not None]
        mmlu_kept = [r for r in pool.map(_run_mmlu, mmlu_candidates) if r is not None]

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(output_dir / "gsm8k_self_distill.jsonl", gsm_kept)
    _write_jsonl(output_dir / "chat_self_distill.jsonl", chat_kept)
    _write_jsonl(output_dir / "mmlu_self_distill.jsonl", mmlu_kept)

    def _stats(rows: list[dict[str, Any]], attempted: int) -> dict[str, Any]:
        toks = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
        chars = [r["chars"] for r in rows]
        return {
            "attempted": attempted,
            "kept": len(rows),
            "keep_rate": round(len(rows) / max(1, attempted), 4),
            "mean_chars": round(sum(chars) / len(chars), 1) if chars else 0.0,
            "mean_completion_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "prompt_variants": dict(Counter(r["prompt_variant"] for r in rows if "prompt_variant" in r)),
        }

    meta = {
        "model": model,
        "seed": seed,
        "max_tokens": max_tokens,
        "mmlu_max_tokens": mmlu_max_tokens,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "gsm8k": _stats(gsm_kept, len(gsm_candidates)),
        "chat": _stats(chat_kept, len(chat_candidates)),
        "mmlu": _stats(mmlu_kept, len(mmlu_candidates)),
    }
    (output_dir / "self_distill_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("self_distill_summary:", json.dumps(meta, sort_keys=True), flush=True)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Base self-distilled GSM8K/chat/MMLU replay rows via vLLM.")
    p.add_argument("--base_url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api_key_env", default="VLLM_API_KEY")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--gsm8k_train_n", type=int, default=1800)
    p.add_argument("--chat_train_n", type=int, default=600)
    p.add_argument("--mmlu_train_n", type=int, default=300)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--mmlu_max_tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--threads", type=int, default=64)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_url = args.base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    api_key = os.environ.get(args.api_key_env) or os.environ.get("HF_TOKEN") or ""
    generate_self_distill(
        base_url=base_url,
        api_key=api_key,
        model=args.model,
        output_dir=Path(args.output_dir),
        gsm8k_train_n=args.gsm8k_train_n,
        chat_train_n=args.chat_train_n,
        mmlu_train_n=args.mmlu_train_n,
        max_tokens=args.max_tokens,
        mmlu_max_tokens=args.mmlu_max_tokens,
        seed=args.seed,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
