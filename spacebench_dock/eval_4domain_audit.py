"""4-domain general-capability audit against an OpenAI-compatible vLLM endpoint.

Evaluates a model or LoRA adapter deterministically (temperature=0.0) on:
  1. Google IFEval (google/IFEval, full n=541 prompts / 834 instructions): all 25 official
     deterministic verifiers, strict & loose prompt-level and instruction-level accuracy.
  2. BFCL v3 tool-use (gorilla-llm/Berkeley-Function-Calling-Leaderboard, simple + multiple):
     exact AST/JSON schema match against official possible_answer ground truth.
  3. MMLU max_tokens=256 diagnostic (cais/mmlu all/test, exact seed=42 n=500 slice matching
     spacebench_dock.eval_general_cap) to separate truncation verbosity from capability loss.

Full raw completions, finish reasons, token counts, and per-item verdicts are saved to JSON
for exact McNemar paired testing and post-hoc canonical verification.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import importlib
import json
import math
import os
import random
import re
import string
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from spacebench_dock.eval_general_cap import (
    CHOICE_LETTERS,
    exact_mcnemar_pvalue,
    has_dock_leak,
    parse_mmlu_answer,
)

# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client (supports optional system prompt)
# ---------------------------------------------------------------------------


def _chat_completion_messages(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    timeout: float = 120.0,
) -> tuple[str, str | None, int | None]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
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
            return (
                content,
                (str(finish_reason) if finish_reason is not None else None),
                (int(comp_toks) if comp_toks is not None else None),
            )
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat completion failed after retries: {last_err}")


# ---------------------------------------------------------------------------
# Official Google IFEval (25 deterministic verifiers, strict + loose)
# ---------------------------------------------------------------------------

_CONSTRAINED_RESPONSE_OPTIONS = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)

_SCRIPT_LANG_MAP: dict[str, tuple[int, int]] = {
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "te": (0x0C00, 0x0C7F),  # Telugu
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "bn": (0x0980, 0x09FF),  # Bengali
    "th": (0x0E00, 0x0E7F),  # Thai
    "ko": (0xAC00, 0xD7AF),  # Hangul
}

_DEVANAGARI_LANGS = {"hi", "mr", "ne"}
_ARABIC_SCRIPT_LANGS = {"ar", "fa", "ur"}
_CYRILLIC_LANGS = {"ru", "bg"}

_LATIN_STOPWORDS: dict[str, set[str]] = {
    "de": {"der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "für", "auf", "den", "sich", "zu"},
    "it": {"il", "la", "di", "che", "e", "per", "un", "una", "non", "con", "sono", "del", "della", "gli", "le"},
    "pt": {"de", "que", "o", "a", "e", "do", "da", "em", "um", "uma", "para", "com", "não", "os", "as", "por"},
    "fi": {"ja", "on", "ei", "se", "että", "oli", "kun", "mutta", "niin", "ovat", "hän", "myös", "tai", "vain"},
    "vi": {"của", "và", "là", "có", "trong", "cho", "không", "được", "với", "một", "những", "người", "này"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "za", "la", "au", "kama", "lakini", "pia", "hivyo", "hii"},
}

try:
    import langdetect as _langdetect_mod  # type: ignore[import-not-found]
    from langdetect import DetectorFactory as _LangdetectFactory  # type: ignore[import-not-found]

    _LangdetectFactory.seed = 0
except ImportError:
    _langdetect_mod = None
    _LangdetectFactory = None

try:
    import nltk.tokenize as _nltk_tok  # type: ignore[import-not-found]
except ImportError:
    _nltk_tok = None


def _ensure_langdetect_ready(*, allow_fallback: bool = False) -> bool:
    """Verify langdetect is importable and seeded deterministically (seed=0)."""
    if _langdetect_mod is not None:
        if _LangdetectFactory is not None:
            _LangdetectFactory.seed = 0
        return True
    if not allow_fallback:
        raise RuntimeError(
            "langdetect is required for official IFEval scoring; install langdetect "
            "or pass allow_fallback=True for non-official scoring."
        )
    return False


def _nltk_punkt_available() -> bool:
    """Return True only if nltk.tokenize.sent_tokenize actually executes with punkt data."""
    if _nltk_tok is None:
        return False
    try:
        _nltk_tok.sent_tokenize("Hello world.")
        return True
    except LookupError:
        return False


def _count_words(text: str) -> int:
    # Matches official IFEval RegexpTokenizer(r"\w+")
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def _count_sentences(text: str, *, allow_fallback: bool = False) -> int:
    """Count sentences using official NLTK punkt; fail loud if missing unless allow_fallback=True."""
    if _nltk_tok is not None:
        try:
            return len(_nltk_tok.sent_tokenize(text))
        except LookupError as exc:
            if not allow_fallback:
                raise RuntimeError(
                    "NLTK punkt/punkt_tab data is missing for official IFEval sentence counting; "
                    "download nltk punkt_tab and punkt or pass allow_fallback=True."
                ) from exc
    elif not allow_fallback:
        raise RuntimeError(
            "nltk is required for official IFEval sentence counting; install nltk with punkt_tab/punkt "
            "or pass allow_fallback=True."
        )
    cleaned = text.strip()
    if not cleaned:
        return 0
    abbrev_safe = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", r"\1<DOT>", cleaned)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[\*]|$)", abbrev_safe) if p.strip()]
    return max(1, len(parts))


def _check_relation(actual: int, relation: str, target: int) -> bool:
    rel = (relation or "").strip().lower()
    if rel == "less than":
        return actual < target
    if rel == "at least":
        return actual >= target
    raise ValueError(f"Unsupported IFEval relation: {relation!r}")


def _detect_language(text: str, expected: str, *, allow_fallback: bool = False) -> bool:
    s = text.strip()
    if not s:
        return False
    if _ensure_langdetect_ready(allow_fallback=allow_fallback):
        try:
            return str(_langdetect_mod.detect(s)).lower() == expected.lower()
        except Exception:
            return False
    # Deterministic script/stopword fallback when explicitly enabled via allow_fallback=True.
    exp = expected.lower()
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return False
    if exp in _SCRIPT_LANG_MAP:
        lo, hi = _SCRIPT_LANG_MAP[exp]
        hits = sum(1 for ch in letters if lo <= ord(ch) <= hi)
        return (hits / len(letters)) >= 0.4
    if exp in _DEVANAGARI_LANGS:
        hits = sum(1 for ch in letters if 0x0900 <= ord(ch) <= 0x097F)
        return (hits / len(letters)) >= 0.4
    if exp in _ARABIC_SCRIPT_LANGS:
        hits = sum(1 for ch in letters if (0x0600 <= ord(ch) <= 0x06FF) or (0x0750 <= ord(ch) <= 0x077F))
        return (hits / len(letters)) >= 0.4
    if exp in _CYRILLIC_LANGS:
        hits = sum(1 for ch in letters if 0x0400 <= ord(ch) <= 0x04FF)
        return (hits / len(letters)) >= 0.4
    if exp in _LATIN_STOPWORDS:
        words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿĐđ]+", s)]
        if not words:
            return False
        hits = sum(1 for w in words if w in _LATIN_STOPWORDS[exp])
        return hits >= max(2, int(0.04 * len(words)))
    return False


def _ifeval_check_single(
    response: str,
    instruction_id: str,
    kwargs: dict[str, Any],
    *,
    allow_fallback: bool = False,
) -> bool:
    """Official Google IFEval deterministic verifier for one instruction_id."""
    kw = {k: v for k, v in kwargs.items() if v is not None}

    if instruction_id == "keywords:existence":
        low = response.lower()
        return all(bool(re.search(re.escape(str(w).lower()), low)) for w in kw.get("keywords", []))

    if instruction_id == "keywords:frequency":
        keyword = str(kw["keyword"]).strip().lower()
        actual = len(re.findall(re.escape(keyword), response.lower()))
        return _check_relation(actual, str(kw["relation"]), int(kw["frequency"]))

    if instruction_id == "keywords:forbidden_words":
        low = response.lower()
        return all(not re.search(r"\b" + re.escape(str(w).lower()) + r"\b", low) for w in kw.get("forbidden_words", []))

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw["letter"]).lower()
        actual = Counter(response.lower())[letter]
        return _check_relation(actual, str(kw["let_relation"]), int(kw["let_frequency"]))

    if instruction_id == "language:response_language":
        return _detect_language(response, str(kw["language"]), allow_fallback=allow_fallback)

    if instruction_id == "length_constraints:number_sentences":
        actual = _count_sentences(response, allow_fallback=allow_fallback)
        return _check_relation(actual, str(kw["relation"]), int(kw["num_sentences"]))

    if instruction_id == "length_constraints:number_paragraphs":
        paragraphs = re.split(r"\s?\*\*\*\s?", response)
        num_paragraphs = len(paragraphs)
        for index, para in enumerate(paragraphs):
            if not para.strip():
                if index in (0, len(paragraphs) - 1):
                    num_paragraphs -= 1
                else:
                    return False
        return num_paragraphs == int(kw["num_paragraphs"])

    if instruction_id == "length_constraints:number_words":
        actual = _count_words(response)
        return _check_relation(actual, str(kw["relation"]), int(kw["num_words"]))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        # Matches google-research/instruction_following_eval ParagraphFirstWordCheck.check_following
        paragraphs = re.split(r"\n\n", response)
        num_paragraphs = sum(1 for p in paragraphs if p.strip())
        target_num = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        first_word_expected = str(kw["first_word"]).lower()
        if nth < 1 or nth > num_paragraphs or nth > len(paragraphs):
            return False
        target_para = paragraphs[nth - 1].strip()
        if not target_para:
            return False
        raw_word = target_para.split()[0].strip().lstrip("'").lstrip('"')
        first_word = ""
        for ch in raw_word:
            if ch in {".", ",", "?", "!", "'", '"'}:
                break
            first_word += ch.lower()
        return num_paragraphs == target_num and first_word == first_word_expected

    if instruction_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[.*?\]", response)
        return len(placeholders) >= int(kw["num_placeholders"])

    if instruction_id == "detectable_content:postscript":
        marker = str(kw["postscript_marker"])
        if marker == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pat, response.lower(), flags=re.MULTILINE))

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets_star = re.findall(r"^\s*\*[^\*].*$", response, flags=re.MULTILINE)
        bullets_dash = re.findall(r"^\s*-.*$", response, flags=re.MULTILINE)
        return (len(bullets_star) + len(bullets_dash)) == int(kw["num_bullets"])

    if instruction_id == "detectable_format:constrained_response":
        s = response.strip()
        return any(opt in s for opt in _CONSTRAINED_RESPONSE_OPTIONS)

    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"\*[^\n\*]*\*", response)
        double_highlights = re.findall(r"\*\*[^\n\*]*\*\*", response)
        num_highlights = 0
        for h in highlights:
            if h.strip("*").strip():
                num_highlights += 1
        for h in double_highlights:
            if h.strip("*").strip():
                num_highlights += 1
        return num_highlights >= int(kw["num_highlights"])

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw["section_spliter"])
        pat = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
        sections = re.split(pat, response)
        return (len(sections) - 1) >= int(kw["num_sections"])

    if instruction_id == "detectable_format:json_format":
        val = (
            response.strip()
            .removeprefix("```json")
            .removeprefix("```Json")
            .removeprefix("```JSON")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        try:
            json.loads(val)
            return True
        except ValueError:
            return False

    if instruction_id == "detectable_format:title":
        for match in re.findall(r"<<[^\n]+>>", response):
            if match.lstrip("<").rstrip(">").strip():
                return True
        return False

    if instruction_id == "combination:repeat_prompt":
        target = str(kw["prompt_to_repeat"]).strip().lower()
        return response.strip().lower().startswith(target)

    if instruction_id == "combination:two_responses":
        valid = [r.strip() for r in response.split("******") if r.strip()]
        return len(valid) == 2 and valid[0] != valid[1]

    if instruction_id == "startend:end_checker":
        end_phrase = str(kw["end_phrase"]).strip().strip('"').lower()
        val = response.strip().strip('"').lower()
        return val.endswith(end_phrase)

    if instruction_id == "startend:quotation":
        val = response.strip()
        return len(val) > 1 and val[0] == '"' and val[-1] == '"'

    if instruction_id == "change_case:capital_word_frequency":
        # Matches google-research/instruction_following_eval CapitalWordFrequencyChecker.check_following
        if _nltk_tok is not None:
            try:
                words = _nltk_tok.word_tokenize(response)
            except LookupError as exc:
                if not allow_fallback:
                    raise RuntimeError(
                        "NLTK punkt/punkt_tab data is missing for official IFEval word tokenization."
                    ) from exc
                words = re.findall(r"\b\w+\b", response, flags=re.UNICODE)
        elif not allow_fallback:
            raise RuntimeError("nltk is required for official IFEval capital_word_frequency scoring.")
        else:
            words = re.findall(r"\b\w+\b", response, flags=re.UNICODE)
        cap_words = sum(1 for w in words if w.isupper())
        return _check_relation(cap_words, str(kw["capital_relation"]), int(kw["capital_frequency"]))

    if instruction_id == "change_case:english_capital":
        return response.isupper() and _detect_english_like(response, allow_fallback=allow_fallback)

    if instruction_id == "change_case:english_lowercase":
        return response.islower() and _detect_english_like(response, allow_fallback=allow_fallback)

    if instruction_id == "punctuation:no_comma":
        return "," not in response

    raise ValueError(f"Unknown IFEval instruction_id: {instruction_id!r}")


def _detect_english_like(text: str, *, allow_fallback: bool = False) -> bool:
    if _ensure_langdetect_ready(allow_fallback=allow_fallback):
        try:
            return str(_langdetect_mod.detect(text)).lower() == "en"
        except Exception:
            return True
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    ascii_letters = sum(1 for ch in letters if ord(ch) < 128)
    return (ascii_letters / len(letters)) >= 0.85


def _ifeval_loose_variants(response: str) -> list[str]:
    """Official Google IFEval 8 loose response variants (evaluation_lib.py:124-137)."""
    lines = response.split("\n")
    rm_first = "\n".join(lines[1:]).strip()
    rm_last = "\n".join(lines[:-1]).strip()
    rm_both = "\n".join(lines[1:-1]).strip()
    revised = response.replace("*", "")
    return [
        response,
        revised,
        rm_first,
        rm_last,
        rm_both,
        rm_first.replace("*", ""),
        rm_last.replace("*", ""),
        rm_both.replace("*", ""),
    ]


def score_ifeval_item(
    response: str,
    instruction_ids: list[str],
    kwargs_list: list[dict[str, Any]],
    *,
    allow_fallback: bool = False,
) -> dict[str, Any]:
    """Score one IFEval prompt under official strict and loose rules (evaluation_lib.py:93,143-146).

    Matches Google's official evaluation_lib.py: both strict responses and every loose variant must
    be non-empty after ``.strip()`` before ``check_following`` is evaluated.
    """
    has_strict_text = bool(response.strip())
    strict_list = [
        has_strict_text and _ifeval_check_single(response, iid, kw, allow_fallback=allow_fallback)
        for iid, kw in zip(instruction_ids, kwargs_list, strict=True)
    ]
    variants = _ifeval_loose_variants(response)
    loose_list = [
        any(bool(v.strip()) and _ifeval_check_single(v, iid, kw, allow_fallback=allow_fallback) for v in variants)
        for iid, kw in zip(instruction_ids, kwargs_list, strict=True)
    ]
    return {
        "follow_strict_list": strict_list,
        "follow_loose_list": loose_list,
        "prompt_strict": all(strict_list),
        "prompt_loose": all(loose_list),
    }


def summarize_ifeval(items: list[dict[str, Any]], *, allow_fallback: bool = False) -> dict[str, Any]:
    n = len(items)
    p_strict = sum(1 for r in items if r["prompt_strict"])
    p_loose = sum(1 for r in items if r["prompt_loose"])
    inst_total = sum(len(r["follow_strict_list"]) for r in items)
    inst_strict = sum(sum(1 for x in r["follow_strict_list"] if x) for r in items)
    inst_loose = sum(sum(1 for x in r["follow_loose_list"] if x) for r in items)
    cat_stats: dict[str, dict[str, int]] = {}
    for r in items:
        for iid, s_ok, l_ok in zip(r["instruction_id_list"], r["follow_strict_list"], r["follow_loose_list"]):
            cat = iid.split(":")[0]
            st = cat_stats.setdefault(cat, {"total": 0, "strict": 0, "loose": 0})
            st["total"] += 1
            st["strict"] += int(bool(s_ok))
            st["loose"] += int(bool(l_ok))
    per_category = {
        cat: {
            "total": st["total"],
            "strict_count": st["strict"],
            "strict_acc": round(st["strict"] / st["total"], 4) if st["total"] else 0.0,
            "loose_count": st["loose"],
            "loose_acc": round(st["loose"] / st["total"], 4) if st["total"] else 0.0,
        }
        for cat, st in sorted(cat_stats.items())
    }
    truncated = sum(1 for r in items if r.get("finish_reason") == "length")
    leaks = sum(1 for r in items if r.get("dock_leak"))
    toks = [r["completion_tokens"] for r in items if r.get("completion_tokens") is not None]
    nltk_ok = _nltk_punkt_available()
    if not allow_fallback and not nltk_ok:
        raise RuntimeError("NLTK punkt/punkt_tab tokenizer is not available; cannot report official nltk backend.")
    lang_ok = _ensure_langdetect_ready(allow_fallback=allow_fallback)
    return {
        "total_prompts": n,
        "prompt_strict_count": p_strict,
        "prompt_strict_acc": round(p_strict / n, 4) if n else None,
        "prompt_loose_count": p_loose,
        "prompt_loose_acc": round(p_loose / n, 4) if n else None,
        "total_instructions": inst_total,
        "instruction_strict_count": inst_strict,
        "instruction_strict_acc": round(inst_strict / inst_total, 4) if inst_total else None,
        "instruction_loose_count": inst_loose,
        "instruction_loose_acc": round(inst_loose / inst_total, 4) if inst_total else None,
        "truncated_count": truncated,
        "dock_leak_count": leaks,
        "mean_completion_tokens": round(sum(toks) / len(toks), 1) if toks else None,
        "langdetect_backend": "langdetect" if lang_ok else "script_fallback",
        "langdetect_seed": 0 if lang_ok else None,
        "sentence_backend": "nltk" if nltk_ok else "regex_fallback",
        "per_category": per_category,
    }


# ---------------------------------------------------------------------------
# BFCL v3 Tool-Use (simple + multiple, AST/JSON schema verification)
# ---------------------------------------------------------------------------

BFCL_SYSTEM_PROMPT = (
    "You are a precise function-calling assistant. You have access to the following functions (JSON schema):\n\n"
    "{functions_json}\n\n"
    "Select the single best function to answer the user's request and extract its arguments with exact types.\n"
    "Respond ONLY with a single JSON object of the form:\n"
    '{{"name": "<function_name>", "arguments": {{...}}}}\n'
    "Do not include any explanation or extra text outside the JSON object."
)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json|python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_objects(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    objs: list[Any] = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in "{[":
            try:
                obj, end = decoder.raw_decode(text, idx)
                objs.append(obj)
                idx = end
                continue
            except json.JSONDecodeError:
                pass
        idx += 1
    return objs


def _coerce_call_obj(obj: Any) -> tuple[str, dict[str, Any]] | None:
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    if not isinstance(obj, dict):
        return None
    if "name" in obj and isinstance(obj["name"], str):
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if isinstance(args, dict):
            return obj["name"].strip(), args
    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        if isinstance(k, str) and isinstance(v, dict):
            return k.strip(), v
    return None


def _parse_python_call(text: str) -> tuple[str, dict[str, Any]] | None:
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None
    # Resolve dotted or simple function name
    parts: list[str] = []
    cur = node.func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return None
    fn_name = ".".join(reversed(parts))
    args: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            return None
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            return None
    return fn_name, args


def parse_bfcl_call(response: str) -> tuple[tuple[str, dict[str, Any]] | None, str]:
    """Parse model response into (func_name, arguments_dict) and return format tag."""
    s = response.strip()
    if not s:
        return None, "empty"
    # 1. Exact bare JSON
    try:
        parsed = json.loads(s)
        coerced = _coerce_call_obj(parsed)
        if coerced is not None:
            return coerced, "bare_json"
    except ValueError:
        pass
    # 2. <tool_call>...</tool_call>
    m = _TOOL_CALL_TAG_RE.search(s)
    if m:
        inner = m.group(1).strip()
        try:
            coerced = _coerce_call_obj(json.loads(inner))
            if coerced is not None:
                return coerced, "tool_call_tag"
        except ValueError:
            pass
    # 3. Fenced JSON/code block
    for m in _FENCED_JSON_RE.finditer(s):
        inner = m.group(1).strip()
        try:
            coerced = _coerce_call_obj(json.loads(inner))
            if coerced is not None:
                return coerced, "fenced_json"
        except ValueError:
            py_call = _parse_python_call(inner)
            if py_call is not None:
                return py_call, "fenced_python"
    # 4. Embedded JSON object anywhere in response
    for obj in _extract_json_objects(s):
        coerced = _coerce_call_obj(obj)
        if coerced is not None:
            return coerced, "embedded_json"
    # 5. Python call expression fallback
    py_call = _parse_python_call(s)
    if py_call is not None:
        return py_call, "python_call"
    return None, "unparsed"


def _bfcl_standardize_str(val: str) -> str:
    # Matches official BFCL standardize_string: lowercase, remove punctuation/spaces/slashes/dashes
    regex_pat = r"[ \,\./\-_\*]"
    return re.sub(regex_pat, "", val).lower().replace("'", '"')


def _bfcl_val_matches(pred: Any, target: Any) -> bool:
    if isinstance(target, bool):
        return isinstance(pred, bool) and pred == target
    if isinstance(pred, bool):
        return False
    if isinstance(target, (int, float)) and isinstance(pred, (int, float)):
        return math.isclose(float(pred), float(target), rel_tol=1e-4, abs_tol=1e-4)
    if isinstance(target, str) and isinstance(pred, str):
        return _bfcl_standardize_str(pred) == _bfcl_standardize_str(target)
    if isinstance(target, list) and isinstance(pred, list):
        if len(pred) != len(target):
            return False
        return all(_bfcl_val_matches(p, t) for p, t in zip(pred, target, strict=True))
    if isinstance(target, dict) and isinstance(pred, dict):
        if set(pred.keys()) != set(target.keys()):
            return False
        return all(_bfcl_val_matches(pred[k], target[k]) for k in target)
    return pred == target


def verify_bfcl_call(
    parsed: tuple[str, dict[str, Any]] | None,
    ground_truth: list[dict[str, dict[str, list[Any]]]],
) -> tuple[bool, str]:
    """Verify parsed (func_name, arguments) against official BFCL possible_answer ground truth."""
    if parsed is None:
        return False, "parse_error"
    pred_fn, pred_args = parsed
    # Ground truth is a 1-element list [{expected_fn: {arg_name: [allowed_vals...]}}]
    best_reason = "wrong_function"
    for gt_entry in ground_truth:
        for exp_fn, exp_params in gt_entry.items():
            if pred_fn != exp_fn:
                continue
            # Check unexpected arguments (ignore None or empty string optional placeholders)
            unexpected = [
                k for k, v in pred_args.items() if k not in exp_params and v not in (None, "")
            ]
            if unexpected:
                best_reason = f"unexpected_arg:{unexpected[0]}"
                continue
            # Check all ground-truth parameters
            all_ok = True
            for param_name, allowed in exp_params.items():
                is_optional = "" in allowed
                if param_name not in pred_args or pred_args[param_name] is None or pred_args[param_name] == "":
                    if is_optional:
                        continue
                    best_reason = f"missing_arg:{param_name}"
                    all_ok = False
                    break
                pred_val = pred_args[param_name]
                non_empty_allowed = [a for a in allowed if a != ""]
                if not any(_bfcl_val_matches(pred_val, a) for a in non_empty_allowed):
                    best_reason = f"wrong_arg_value:{param_name}"
                    all_ok = False
                    break
            if all_ok:
                return True, "ok"
    return False, best_reason


def _load_bfcl_items(simple_n: int, multiple_n: int) -> list[dict[str, Any]]:
    hub_mod = importlib.import_module("huggingface_hub")
    items: list[dict[str, Any]] = []
    splits = [
        ("simple", "BFCL_v3_simple.json", simple_n),
        ("multiple", "BFCL_v3_multiple.json", multiple_n),
    ]
    for split_name, fname, limit in splits:
        if limit <= 0:
            continue
        pq = hub_mod.hf_hub_download(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard", fname, repo_type="dataset"
        )
        pa = hub_mod.hf_hub_download(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard", f"possible_answer/{fname}", repo_type="dataset"
        )
        qs = [json.loads(line) for line in Path(pq).read_text(encoding="utf-8").splitlines() if line.strip()]
        ans_map = {
            r["id"]: r["ground_truth"]
            for r in (json.loads(line) for line in Path(pa).read_text(encoding="utf-8").splitlines() if line.strip())
        }
        for row in qs[:limit]:
            items.append(
                {
                    "index": len(items),
                    "id": str(row["id"]),
                    "split": split_name,
                    "user_prompt": str(row["question"][0][0]["content"]),
                    "functions": row["function"],
                    "ground_truth": ans_map[row["id"]],
                }
            )
    return items


# ---------------------------------------------------------------------------
# MMLU max_tokens=256 loader (identical seed=42 sample to eval_general_cap.py)
# ---------------------------------------------------------------------------


def _load_mmlu_items(mmlu_n: int, seed: int) -> list[dict[str, Any]]:
    if mmlu_n <= 0:
        return []
    ds_mod = importlib.import_module("datasets")
    rng = random.Random(seed)
    ds = ds_mod.load_dataset("cais/mmlu", "all", split="test")
    idxs = rng.sample(range(len(ds)), min(mmlu_n, len(ds)))
    rows: list[dict[str, Any]] = []
    for idx in idxs:
        row = ds[idx]
        rows.append(
            {
                "index": idx,
                "subject": str(row.get("subject", "")),
                "question": str(row["question"]),
                "choices": [str(c) for c in row["choices"]],
                "gold": CHOICE_LETTERS[int(row["answer"])],
            }
        )
    return rows


def _load_ifeval_items(ifeval_n: int) -> list[dict[str, Any]]:
    if ifeval_n <= 0:
        return []
    ds_mod = importlib.import_module("datasets")
    ds = ds_mod.load_dataset("google/IFEval", split="train")
    rows: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= ifeval_n:
            break
        clean_kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]]
        rows.append(
            {
                "index": i,
                "key": int(row["key"]),
                "prompt": str(row["prompt"]),
                "instruction_id_list": [str(x) for x in row["instruction_id_list"]],
                "kwargs": clean_kwargs,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def evaluate_model(
    *,
    base_url: str,
    api_key: str,
    model: str,
    ifeval_n: int = 541,
    ifeval_max_tokens: int = 1024,
    bfcl_simple_n: int = 200,
    bfcl_multiple_n: int = 200,
    bfcl_max_tokens: int = 256,
    mmlu_n: int = 500,
    mmlu_max_tokens: int = 256,
    seed: int = 42,
    threads: int = 64,
) -> dict[str, Any]:
    """Run IFEval, BFCL v3 tool-use, and MMLU-256 against ``base_url``."""
    t0 = time.monotonic()
    ifeval_items = _load_ifeval_items(ifeval_n)
    bfcl_items = _load_bfcl_items(bfcl_simple_n, bfcl_multiple_n)
    mmlu_items = _load_mmlu_items(mmlu_n, seed)

    # 1. IFEval
    def _run_ifeval(item: dict[str, Any]) -> dict[str, Any]:
        reply, finish_reason, comp_toks = _chat_completion_messages(
            base_url,
            api_key,
            model,
            [{"role": "user", "content": item["prompt"]}],
            max_tokens=ifeval_max_tokens,
        )
        scored = score_ifeval_item(reply, item["instruction_id_list"], item["kwargs"])
        return {
            "index": item["index"],
            "key": item["key"],
            "prompt": item["prompt"],
            "instruction_id_list": item["instruction_id_list"],
            "kwargs": item["kwargs"],
            "reply": reply,
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "dock_leak": has_dock_leak(reply),
            "correct": scored["prompt_strict"],
            **scored,
        }

    # 2. BFCL v3
    def _run_bfcl(item: dict[str, Any]) -> dict[str, Any]:
        sys_prompt = BFCL_SYSTEM_PROMPT.format(
            functions_json=json.dumps(item["functions"], ensure_ascii=False)
        )
        reply, finish_reason, comp_toks = _chat_completion_messages(
            base_url,
            api_key,
            model,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": item["user_prompt"]},
            ],
            max_tokens=bfcl_max_tokens,
        )
        parsed, fmt = parse_bfcl_call(reply)
        ok, reason = verify_bfcl_call(parsed, item["ground_truth"])
        return {
            "index": item["index"],
            "id": item["id"],
            "split": item["split"],
            "reply": reply,
            "parsed_fn": parsed[0] if parsed else None,
            "parsed_args": parsed[1] if parsed else None,
            "format_tag": fmt,
            "correct": ok,
            "reason": reason,
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "dock_leak": has_dock_leak(reply),
        }

    # 3. MMLU max_tokens=256
    def _run_mmlu(item: dict[str, Any]) -> dict[str, Any]:
        choices = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
        prompt = (
            "Answer the following multiple-choice question. Reply with the letter (A, B, C, or D) of the correct option.\n\n"
            f"Question: {item['question']}\n{choices}\n\nAnswer:"
        )
        reply, finish_reason, comp_toks = _chat_completion_messages(
            base_url,
            api_key,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=mmlu_max_tokens,
        )
        pred = parse_mmlu_answer(reply)
        return {
            "index": item["index"],
            "subject": item["subject"],
            "gold": item["gold"],
            "pred": pred,
            "correct": pred == item["gold"],
            "finish_reason": finish_reason,
            "completion_tokens": comp_toks,
            "dock_leak": has_dock_leak(reply),
            "reply": reply,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        t_if = time.monotonic()
        ifeval_res = list(ex.map(_run_ifeval, ifeval_items))
        if_sec = time.monotonic() - t_if
        print(f"[audit_4domain] model={model} IFEval n={len(ifeval_res)} done in {if_sec:.1f}s", flush=True)

        t_bf = time.monotonic()
        bfcl_res = list(ex.map(_run_bfcl, bfcl_items))
        bf_sec = time.monotonic() - t_bf
        print(f"[audit_4domain] model={model} BFCL n={len(bfcl_res)} done in {bf_sec:.1f}s", flush=True)

        t_mm = time.monotonic()
        mmlu_res = list(ex.map(_run_mmlu, mmlu_items))
        mm_sec = time.monotonic() - t_mm
        print(f"[audit_4domain] model={model} MMLU-{mmlu_max_tokens} n={len(mmlu_res)} done in {mm_sec:.1f}s", flush=True)

    # Summarize BFCL
    def _bfcl_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tot = len(rows)
        corr = sum(1 for r in rows if r["correct"])
        parsed_ok = sum(1 for r in rows if r["parsed_fn"] is not None)
        reasons = Counter(r["reason"] for r in rows if not r["correct"])
        formats = Counter(r["format_tag"] for r in rows)
        return {
            "total": tot,
            "correct": corr,
            "accuracy": round(corr / tot, 4) if tot else None,
            "parsed_count": parsed_ok,
            "parse_rate": round(parsed_ok / tot, 4) if tot else None,
            "failure_reasons": dict(reasons.most_common(12)),
            "format_tags": dict(formats),
        }

    bfcl_simple_rows = [r for r in bfcl_res if r["split"] == "simple"]
    bfcl_multi_rows = [r for r in bfcl_res if r["split"] == "multiple"]
    bfcl_toks = [r["completion_tokens"] for r in bfcl_res if r.get("completion_tokens") is not None]

    # Summarize MMLU
    mmlu_corr = sum(1 for r in mmlu_res if r["correct"])
    mmlu_trunc = sum(1 for r in mmlu_res if r.get("finish_reason") == "length")
    mmlu_parsed = sum(1 for r in mmlu_res if r.get("pred") is not None)
    mmlu_leaks = sum(1 for r in mmlu_res if r.get("dock_leak"))
    mmlu_toks = [r["completion_tokens"] for r in mmlu_res if r.get("completion_tokens") is not None]

    ifeval_summary = summarize_ifeval(ifeval_res)
    report = {
        "model": model,
        "seed": seed,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "timings_sec": {
            "ifeval": round(if_sec, 1),
            "bfcl": round(bf_sec, 1),
            "mmlu": round(mm_sec, 1),
        },
        "ifeval": {
            "max_tokens": ifeval_max_tokens,
            **ifeval_summary,
            "items": ifeval_res,
        },
        "bfcl": {
            "max_tokens": bfcl_max_tokens,
            "overall": _bfcl_slice(bfcl_res),
            "simple": _bfcl_slice(bfcl_simple_rows),
            "multiple": _bfcl_slice(bfcl_multi_rows),
            "truncated_count": sum(1 for r in bfcl_res if r.get("finish_reason") == "length"),
            "dock_leak_count": sum(1 for r in bfcl_res if r.get("dock_leak")),
            "mean_completion_tokens": round(sum(bfcl_toks) / len(bfcl_toks), 1) if bfcl_toks else None,
            "items": bfcl_res,
        },
        "mmlu_256": {
            "max_tokens": mmlu_max_tokens,
            "total": len(mmlu_res),
            "correct": mmlu_corr,
            "accuracy": round(mmlu_corr / len(mmlu_res), 4) if mmlu_res else None,
            "truncated_count": mmlu_trunc,
            "parsed_count": mmlu_parsed,
            "dock_leak_count": mmlu_leaks,
            "mean_completion_tokens": round(sum(mmlu_toks) / len(mmlu_toks), 1) if mmlu_toks else None,
            "items": mmlu_res,
        },
    }
    return report


def rescore_ifeval_report(path: Path, *, allow_fallback: bool = False) -> dict[str, Any]:
    """Re-score saved IFEval raw completions using official langdetect(seed=0) + NLTK punkt."""
    _ensure_langdetect_ready(allow_fallback=allow_fallback)
    if not allow_fallback and not _nltk_punkt_available():
        raise RuntimeError(
            "NLTK punkt/punkt_tab data is required for official IFEval rescoring; "
            "download punkt_tab/punkt or pass allow_fallback=True."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["ifeval"]["items"]
    for r in items:
        scored = score_ifeval_item(
            r["reply"],
            r["instruction_id_list"],
            r["kwargs"],
            allow_fallback=allow_fallback,
        )
        r.update(scored)
        r["correct"] = scored["prompt_strict"]
    summary = summarize_ifeval(items, allow_fallback=allow_fallback)
    data["ifeval"].update(summary)
    return data


def verify_ifeval_pair_alignment(
    base_items: list[dict[str, Any]],
    cand_items: list[dict[str, Any]],
) -> tuple[int, int]:
    """Assert exact 1:1 prompt-ID, prompt-text, and instruction alignment between two IFEval sets."""
    if len(base_items) != len(cand_items):
        raise ValueError(f"IFEval prompt count mismatch: base={len(base_items)} vs cand={len(cand_items)}")
    base_by_idx = {int(r["index"]): r for r in base_items}
    cand_by_idx = {int(r["index"]): r for r in cand_items}
    if len(base_by_idx) != len(base_items) or len(cand_by_idx) != len(cand_items):
        raise ValueError("Duplicate prompt indices found in IFEval items")
    if set(base_by_idx) != set(cand_by_idx):
        raise ValueError("IFEval prompt index sets do not match between base and candidate")
    total_instructions = 0
    for idx in sorted(base_by_idx):
        b = base_by_idx[idx]
        c = cand_by_idx[idx]
        if b.get("key") != c.get("key"):
            raise ValueError(f"IFEval key mismatch at index {idx}: {b.get('key')!r} vs {c.get('key')!r}")
        if b.get("prompt") != c.get("prompt"):
            raise ValueError(f"IFEval prompt text mismatch at index {idx}")
        if b["instruction_id_list"] != c["instruction_id_list"]:
            raise ValueError(f"IFEval instruction_id_list mismatch at index {idx}")
        if b["kwargs"] != c["kwargs"]:
            raise ValueError(f"IFEval kwargs mismatch at index {idx}")
        total_instructions += len(b["instruction_id_list"])
    return len(base_items), total_instructions


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="4-domain GenCap audit (IFEval, BFCL v3, MMLU-256).")
    p.add_argument("--base_url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api_key", default=os.environ.get("VLLM_API_KEY", ""))
    p.add_argument("--model", required=False, default="")
    p.add_argument("--ifeval_n", type=int, default=541)
    p.add_argument("--ifeval_max_tokens", type=int, default=1024)
    p.add_argument("--bfcl_simple_n", type=int, default=200)
    p.add_argument("--bfcl_multiple_n", type=int, default=200)
    p.add_argument("--bfcl_max_tokens", type=int, default=256)
    p.add_argument("--mmlu_n", type=int, default=500)
    p.add_argument("--mmlu_max_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--report_json", required=False, default="")
    p.add_argument(
        "--compare_pair",
        nargs=2,
        metavar=("BASE_JSON", "CAND_JSON"),
        default=None,
        help="Offline mode: re-score IFEval (if langdetect/nltk installed) and print exact McNemar comparison.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.compare_pair:
        base_d = rescore_ifeval_report(Path(args.compare_pair[0]))
        cand_d = rescore_ifeval_report(Path(args.compare_pair[1]))
        n_prompts, n_insts = verify_ifeval_pair_alignment(base_d["ifeval"]["items"], cand_d["ifeval"]["items"])
        base_by_idx = {int(r["index"]): r for r in base_d["ifeval"]["items"]}
        cand_by_idx = {int(r["index"]): r for r in cand_d["ifeval"]["items"]}
        b_inst_strict, c_inst_strict = [], []
        b_inst_loose, c_inst_loose = [], []
        inst_seq = 0
        for idx in sorted(base_by_idx):
            br, cr = base_by_idx[idx], cand_by_idx[idx]
            for bs, cs, bl, cl in zip(
                br["follow_strict_list"],
                cr["follow_strict_list"],
                br["follow_loose_list"],
                cr["follow_loose_list"],
                strict=True,
            ):
                b_inst_strict.append({"index": inst_seq, "correct": bool(bs)})
                c_inst_strict.append({"index": inst_seq, "correct": bool(cs)})
                b_inst_loose.append({"index": inst_seq, "correct": bool(bl)})
                c_inst_loose.append({"index": inst_seq, "correct": bool(cl)})
                inst_seq += 1
        out = {
            "ifeval_alignment": {
                "prompts": n_prompts,
                "instructions": n_insts,
                "langdetect_seed": 0,
                "sentence_backend": base_d["ifeval"]["sentence_backend"],
                "note": "Instruction-level McNemar pairs all 834 instructions without prompt-cluster adjustment.",
            },
            "ifeval_prompt_strict": exact_mcnemar_pvalue(base_d["ifeval"]["items"], cand_d["ifeval"]["items"]),
            "ifeval_prompt_loose": exact_mcnemar_pvalue(
                [{"index": r["index"], "correct": r["prompt_loose"]} for r in base_d["ifeval"]["items"]],
                [{"index": r["index"], "correct": r["prompt_loose"]} for r in cand_d["ifeval"]["items"]],
            ),
            "ifeval_inst_strict": exact_mcnemar_pvalue(b_inst_strict, c_inst_strict),
            "ifeval_inst_loose": exact_mcnemar_pvalue(b_inst_loose, c_inst_loose),
            "bfcl_overall": exact_mcnemar_pvalue(base_d["bfcl"]["items"], cand_d["bfcl"]["items"]),
            "bfcl_simple": exact_mcnemar_pvalue(
                [r for r in base_d["bfcl"]["items"] if r["split"] == "simple"],
                [r for r in cand_d["bfcl"]["items"] if r["split"] == "simple"],
            ),
            "bfcl_multiple": exact_mcnemar_pvalue(
                [r for r in base_d["bfcl"]["items"] if r["split"] == "multiple"],
                [r for r in cand_d["bfcl"]["items"] if r["split"] == "multiple"],
            ),
            "mmlu_256": exact_mcnemar_pvalue(base_d["mmlu_256"]["items"], cand_d["mmlu_256"]["items"]),
        }
        print(json.dumps(out, indent=2))
        return 0

    if not args.model or not args.report_json:
        raise SystemExit("--model and --report_json are required unless --compare_pair is set")

    base_url = args.base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or os.environ.get("HF_TOKEN") or ""

    report = evaluate_model(
        base_url=base_url,
        api_key=api_key,
        model=args.model,
        ifeval_n=args.ifeval_n,
        ifeval_max_tokens=args.ifeval_max_tokens,
        bfcl_simple_n=args.bfcl_simple_n,
        bfcl_multiple_n=args.bfcl_multiple_n,
        bfcl_max_tokens=args.bfcl_max_tokens,
        mmlu_n=args.mmlu_n,
        mmlu_max_tokens=args.mmlu_max_tokens,
        seed=args.seed,
        threads=args.threads,
    )
    out = Path(args.report_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        "model": report["model"],
        "elapsed_sec": report["elapsed_sec"],
        "ifeval": {k: v for k, v in report["ifeval"].items() if k != "items"},
        "bfcl": {k: v for k, v in report["bfcl"].items() if k != "items"},
        "mmlu_256": {k: v for k, v in report["mmlu_256"].items() if k != "items"},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
