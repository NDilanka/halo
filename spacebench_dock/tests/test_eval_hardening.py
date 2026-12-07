"""CPU unit tests for SpaceBench Dock evaluation and hardening scripts."""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from spacebench_dock import (
    eval_4domain_audit,
    eval_frontier_baselines,
    eval_general_cap,
    eval_openrouter_chat_judge,
)


class TestIFEvalOfficialVerifier:
    """Verify A-B5 official Google IFEval loose-variant empty guard and fail-loud deps."""

    def test_single_line_comma_fails_loose_no_comma(self) -> None:
        res = eval_4domain_audit.score_ifeval_item("hello, world", ["punctuation:no_comma"], [{}])
        assert res["prompt_strict"] is False
        assert res["prompt_loose"] is False
        assert res["follow_strict_list"] == [False]
        assert res["follow_loose_list"] == [False]

    def test_single_line_fails_loose_less_than_one_word(self) -> None:
        res = eval_4domain_audit.score_ifeval_item(
            "hello, world",
            ["length_constraints:number_words"],
            [{"relation": "less than", "num_words": 1}],
        )
        assert res["prompt_strict"] is False
        assert res["prompt_loose"] is False

    def test_empty_and_whitespace_replies_fail_strict_and_loose(self) -> None:
        for reply in ("", "   \n\t  "):
            res = eval_4domain_audit.score_ifeval_item(reply, ["punctuation:no_comma"], [{}])
            assert res["prompt_strict"] is False
            assert res["prompt_loose"] is False

    def test_valid_two_line_intro_passes_loose_but_fails_strict(self) -> None:
        res = eval_4domain_audit.score_ifeval_item("Sure, here you go:\nHello world", ["punctuation:no_comma"], [{}])
        assert res["prompt_strict"] is False
        assert res["prompt_loose"] is True

    def test_missing_nltk_fails_loud_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(eval_4domain_audit, "_nltk_tok", None)
        with pytest.raises(RuntimeError, match="nltk"):
            eval_4domain_audit.score_ifeval_item(
                "One sentence. Two sentences.",
                ["length_constraints:number_sentences"],
                [{"relation": "at least", "num_sentences": 2}],
            )
        # Explicit opt-in fallback still works when requested.
        res = eval_4domain_audit.score_ifeval_item(
            "One sentence. Two sentences.",
            ["length_constraints:number_sentences"],
            [{"relation": "at least", "num_sentences": 2}],
            allow_fallback=True,
        )
        assert res["prompt_strict"] is True

    def test_missing_langdetect_fails_loud_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(eval_4domain_audit, "_langdetect_mod", None)
        with pytest.raises(RuntimeError, match="langdetect"):
            eval_4domain_audit.score_ifeval_item(
                "Hello world, this is English.",
                ["language:response_language"],
                [{"language": "en"}],
            )

    def test_paragraph_first_word_matches_google_punctuation_set(self) -> None:
        # Google ParagraphFirstWordCheck only strips . , ? ! ' " (not ':').
        reply = "First para.\n\nSummary: second para."
        res = eval_4domain_audit.score_ifeval_item(
            reply,
            ["length_constraints:nth_paragraph_first_word"],
            [{"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "summary"}],
        )
        assert res["prompt_strict"] is False
        reply_ok = "First para.\n\nSummary, second para."
        res_ok = eval_4domain_audit.score_ifeval_item(
            reply_ok,
            ["length_constraints:nth_paragraph_first_word"],
            [{"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "summary"}],
        )
        assert res_ok["prompt_strict"] is True

    def test_pair_alignment_rejects_mismatches(self) -> None:
        item_a = {
            "index": 0,
            "key": 101,
            "prompt": "Write without commas.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}],
        }
        item_b = {
            "index": 0,
            "key": 102,
            "prompt": "Write without commas.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}],
        }
        assert eval_4domain_audit.verify_ifeval_pair_alignment([item_a], [item_a]) == (1, 1)
        with pytest.raises(ValueError, match="key mismatch"):
            eval_4domain_audit.verify_ifeval_pair_alignment([item_a], [item_b])
        with pytest.raises(ValueError, match="count mismatch"):
            eval_4domain_audit.verify_ifeval_pair_alignment([item_a], [item_a, item_b])


class TestGeneralCapIndependentRNG:
    """Verify per-dataset RNG isolation and prompt_id / prompt_sha256 emission in eval_general_cap.py."""

    def test_ultrachat_and_gsm8k_samples_invariant_to_other_dataset_counts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_mmlu = [
            {"question": f"MMLU Q{i}", "choices": ["a", "b", "c", "d"], "answer": i % 4, "subject": "math"}
            for i in range(100)
        ]
        fake_gsm = [{"question": f"GSM Q{i}", "answer": f"steps #### {i}"} for i in range(100)]
        fake_chat = [
            {"prompt_id": f"uc-{i:04d}", "messages": [{"role": "user", "content": f"Chat prompt {i}"}]}
            for i in range(100)
        ]

        def _fake_load_dataset(name: str, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            if name == "cais/mmlu":
                return fake_mmlu
            if name == "openai/gsm8k":
                return fake_gsm
            if name == "HuggingFaceH4/ultrachat_200k":
                return fake_chat
            raise AssertionError(f"unexpected dataset {name}")

        fake_mod = SimpleNamespace(load_dataset=_fake_load_dataset)
        monkeypatch.setattr(eval_general_cap.importlib, "import_module", lambda name: fake_mod)

        _, gsm_full, _, chat_full = eval_general_cap._load_samples(50, 20, 10, 15, seed=42)
        _, gsm_only, _, chat_only = eval_general_cap._load_samples(0, 20, 0, 15, seed=42)
        _, _, _, chat_alone = eval_general_cap._load_samples(0, 0, 0, 15, seed=42)

        assert gsm_full == gsm_only
        assert chat_full == chat_only == chat_alone
        assert len(chat_full) == 15
        for item in chat_full:
            assert item["prompt_id"].startswith("uc-")
            assert item["prompt_sha256"] == hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()


class TestOpenRouterChatJudgeVerification:
    """Verify fail-loud prompt ID / SHA-256 / cardinality checks in eval_openrouter_chat_judge.py."""

    @staticmethod
    def _mk_item(pid: str, prompt: str, reply: str) -> dict[str, Any]:
        return {
            "prompt_id": pid,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "reply": reply,
        }

    def test_valid_paired_items_build_balanced_tasks(self) -> None:
        base = [self._mk_item(f"p{i}", f"Prompt {i}", f"Base {i}") for i in range(10)]
        cand = [self._mk_item(f"p{i}", f"Prompt {i}", f"Cand {i}") for i in range(10)]
        tasks = eval_openrouter_chat_judge.build_balanced_assignments(base, cand, prompts=None, seed=42)
        assert len(tasks) == 10
        assert sum(1 for t in tasks if t.cand_position == "A") == 5
        assert sum(1 for t in tasks if t.cand_position == "B") == 5

    def test_mismatched_count_fails_loud(self) -> None:
        base = [self._mk_item("p0", "Prompt 0", "Base 0"), self._mk_item("p1", "Prompt 1", "Base 1")]
        cand = [self._mk_item("p0", "Prompt 0", "Cand 0")]
        with pytest.raises(ValueError, match="count mismatch"):
            eval_openrouter_chat_judge.build_balanced_assignments(base, cand, prompts=None, seed=42)

    def test_mismatched_prompt_id_fails_loud(self) -> None:
        base = [self._mk_item("p0", "Prompt 0", "Base 0")]
        cand = [self._mk_item("p99", "Prompt 0", "Cand 0")]
        with pytest.raises(ValueError, match="Prompt ID mismatch"):
            eval_openrouter_chat_judge.build_balanced_assignments(base, cand, prompts=None, seed=42)

    def test_mismatched_prompt_sha256_fails_loud(self) -> None:
        base = [self._mk_item("p0", "Prompt 0", "Base 0")]
        cand = [self._mk_item("p0", "Different prompt", "Cand 0")]
        with pytest.raises(ValueError, match="Prompt SHA-256 mismatch"):
            eval_openrouter_chat_judge.build_balanced_assignments(base, cand, prompts=None, seed=42)

    def test_unverified_legacy_ordinal_requires_explicit_opt_in(self) -> None:
        base = [{"reply": "Base 0"}]
        cand = [{"reply": "Cand 0"}]
        with pytest.raises(ValueError, match="allow_unverified_ordinal"):
            eval_openrouter_chat_judge.build_balanced_assignments(base, cand, prompts=None, seed=42)
        tasks = eval_openrouter_chat_judge.build_balanced_assignments(
            base, cand, prompts=None, seed=42, allow_unverified_ordinal=True
        )
        assert len(tasks) == 1


class TestFrontierBaselinesHardening:
    """Verify thread-safe worst-case USD reservation, budget_aborted isolation, and --skip_lib_sha."""

    def test_concurrent_budget_reservations_never_exceed_cap(self) -> None:
        budget = eval_frontier_baselines.ProviderBudget("openai", max_usd=0.05)
        barrier = threading.Barrier(12)
        succeeded = 0
        rejected = 0
        lock = threading.Lock()

        def _worker() -> None:
            nonlocal succeeded, rejected
            barrier.wait()
            try:
                reserved = budget.reserve(0.015)
            except eval_frontier_baselines.BudgetExceededError:
                with lock:
                    rejected += 1
                return
            # Hold reservation briefly so concurrent threads contend against spent + reserved.
            time.sleep(0.02)
            snap = budget.snapshot()
            assert snap["spent_usd"] + snap["reserved_usd"] <= budget.max_usd + 1e-9
            budget.reconcile(reserved, prompt_tokens=100, cached_tokens=0, completion_tokens=20, cost_usd=0.012)
            with lock:
                succeeded += 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(_worker) for _ in range(12)]
            for f in futs:
                f.result()

        assert succeeded == 3
        assert rejected == 9
        final = budget.snapshot()
        assert final["reserved_usd"] == 0.0
        assert final["spent_usd"] == pytest.approx(0.036, abs=1e-6)
        assert final["spent_usd"] <= budget.max_usd

    def test_budget_release_restores_headroom_after_failed_request(self) -> None:
        budget = eval_frontier_baselines.ProviderBudget("openrouter", max_usd=0.05)
        r = budget.reserve(0.04)
        with pytest.raises(eval_frontier_baselines.BudgetExceededError):
            budget.reserve(0.02)
        budget.release(r)
        assert budget.snapshot()["reserved_usd"] == 0.0
        r2 = budget.reserve(0.04)
        budget.reconcile(r2, 50, 0, 10, 0.01)
        assert budget.snapshot()["remaining_usd"] == pytest.approx(0.04, abs=1e-6)

    def test_partition_episodes_excludes_budget_aborted_from_docking_denominator(self) -> None:
        eps = [
            {"tier": 1, "seed": 3000, "status": "completed", "budget_aborted": False, "termination_reason": "sim_docked"},
            {"tier": 1, "seed": 3001, "status": "completed", "budget_aborted": False, "termination_reason": "sim_timeout"},
            {"tier": 1, "seed": 3002, "status": "budget_aborted", "budget_aborted": True, "termination_reason": "budget_exceeded"},
            {"tier": 1, "seed": 3003, "termination_reason": "budget_exceeded"},
        ]
        docking, aborted = eval_frontier_baselines.partition_episodes_by_status(eps)
        assert len(docking) == 2
        assert len(aborted) == 2
        assert [e["seed"] for e in docking] == [3000, 3001]
        assert [e["seed"] for e in aborted] == [3002, 3003]

    def test_skip_lib_sha_allows_windows_dll_while_default_stays_strict(self, tmp_path: Path) -> None:
        dll = tmp_path / "spacebench_dock_ffi.dll"
        dll.write_bytes(b"fake-windows-dll-bytes")
        info = tmp_path / "BUILD_INFO.txt"
        info.write_text("sha256: " + ("0" * 64) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="sha256"):
            eval_frontier_baselines.resolve_and_verify_library(str(dll), skip_lib_sha=False)

        path, digest, verified = eval_frontier_baselines.resolve_and_verify_library(str(dll), skip_lib_sha=True)
        assert path == str(dll)
        assert digest == hashlib.sha256(b"fake-windows-dll-bytes").hexdigest()
        assert verified is False

    def test_openai_gpt6_reasoning_payload_and_dec2026_pricing(self) -> None:
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "obs"}]
        for model in ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-6.2-astra"):
            assert eval_frontier_baselines.is_openai_reasoning_model("openai", model)
            payload, max_out = eval_frontier_baselines.build_chat_completion_payload(
                provider="openai",
                model=model,
                messages=msgs,
                temperature=0.0,
                max_tokens=128,
                reasoning_max_tokens=1024,
                reasoning_effort="low",
            )
            assert payload["max_completion_tokens"] == 1024
            assert max_out == 1024
            assert "max_tokens" not in payload
            assert "temperature" not in payload
            assert payload["reasoning_effort"] == "low"

        expected_prices = {
            "gpt-6.2-sol": (2.00, 0.10, 10.00),
            "gpt-6.1-terra": (1.00, 0.05, 5.00),
            "gpt-6-luna": (0.10, 0.01, 0.50),
            "mistral-large-4": (0.70, 0.07, 2.10),
            "mistral-large-latest": (0.70, 0.07, 2.10),
            "anthropic/claude-haiku-5.5": (0.10, 0.01, 0.50),
            "qwen/qwen4-35b-a3b": (0.06, 0.006, 0.36),
            "deepseek/deepseek-v4.1-flash-1017": (0.02, 0.002, 0.20),
        }
        for model, expected in expected_prices.items():
            assert eval_frontier_baselines.resolve_pricing(model) == expected

    def test_mistral_reasoning_payload_and_thinking_block_extraction(self) -> None:
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "obs"}]
        for model in ("mistral-large-4", "mistral-large-latest", "mistral-medium-3.5", "mistral-small-2603"):
            assert eval_frontier_baselines.is_mistral_reasoning_model("mistral", model)
            payload, max_out = eval_frontier_baselines.build_chat_completion_payload(
                provider="mistral",
                model=model,
                messages=msgs,
                temperature=0.0,
                max_tokens=128,
                reasoning_max_tokens=1024,
                reasoning_effort="low",
            )
            assert payload["max_tokens"] == 1024
            assert max_out == 1024
            assert payload["reasoning_effort"] == "low"
            assert payload["temperature"] == 0.0

        choice_mixed = {
            "message": {
                "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "maybe coast 0 or x+ 8"}]},
                    {"type": "text", "text": "x+ 4"},
                ]
            }
        }
        assert eval_frontier_baselines._extract_message_content(choice_mixed) == "x+ 4"

        choice_thinking_only = {
            "message": {
                "content": [
                    {"type": "thinking", "text": "x+ 4"},
                ],
                "reasoning_content": "x+ 4",
            }
        }
        assert eval_frontier_baselines._extract_message_content(choice_thinking_only) == ""

    def test_empty_assistant_cutoff_never_appends_empty_assistant_message(self) -> None:
        # Direct helper test: empty assistant content replaces trailing user turn instead of adding empty assistant.
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "initial obs"},
        ]
        eval_frontier_baselines._append_recovery_nudge(messages, "", "NUDGE\ninitial obs")
        assert len(messages) == 2
        assert [m["role"] for m in messages] == ["system", "user"]
        assert all(m["content"].strip() for m in messages)

        # Non-empty truncated assistant content preserves alternating user/assistant history.
        eval_frontier_baselines._append_recovery_nudge(messages, "partial reply", "NUDGE2\ninitial obs")
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert all(m["content"].strip() for m in messages)

    def test_run_single_episode_cutoff_recovery_avoids_empty_assistant_history(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from spacebench_dock import ffi, window

        lib_path = window.resolve_library_path()
        lib = ffi.load_library(lib_path)
        seen_views: list[list[dict[str, str]]] = []

        responses = [
            eval_frontier_baselines.CompletionResult(
                content="",
                finish_reason="length",
                prompt_tokens=100,
                cached_tokens=0,
                completion_tokens=1024,
                cost_usd=0.001,
            ),
            eval_frontier_baselines.CompletionResult(
                content="0 0 0 0 0 0",
                finish_reason="stop",
                prompt_tokens=100,
                cached_tokens=0,
                completion_tokens=8,
                cost_usd=0.0001,
            ),
        ]

        def _fake_chat(**kwargs: object) -> eval_frontier_baselines.CompletionResult:
            view = list(kwargs["messages"])  # type: ignore[arg-type]
            seen_views.append(view)
            return responses.pop(0)

        monkeypatch.setattr(eval_frontier_baselines, "chat_completion_request", _fake_chat)
        budget = eval_frontier_baselines.ProviderBudget("mistral", max_usd=5.0)
        ep = eval_frontier_baselines.run_single_episode(
            lib=lib,
            provider="mistral",
            base_url="https://api.mistral.ai/v1",
            api_key="dummy",
            model="mistral-large-4",
            tier=1,
            seed=3000,
            encoding_name="ladder16",
            enc_code=window.encoding_code("ladder16"),
            instruction=window.resolve_system_instruction("concise"),
            history_turns=4,
            max_turns=2,
            max_invalid_actions=5,
            max_length_cutoff_recoveries=8,
            temperature=0.0,
            max_tokens=128,
            reasoning_max_tokens=1024,
            reasoning_effort="low",
            timeout=10.0,
            max_retries=0,
            pricing=(0.70, 0.07, 2.10),
            extra_headers={},
            budget=budget,
        )
        assert ep["length_cutoff_turns"] == 1
        assert len(seen_views) == 2
        second_view = seen_views[1]
        assert [m["role"] for m in second_view] == ["system", "user"]
        assert all(m["content"].strip() for m in second_view)
        assert eval_frontier_baselines.LENGTH_CUTOFF_NUDGE in second_view[-1]["content"]

    def test_custom_provider_target_resolution_and_url_redaction(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        secret_url = "https://embargoed.internal.example/v1"
        monkeypatch.setenv("CUSTOM_EMBARGO_KEY", "not-a-real-secret")

        args = eval_frontier_baselines.parse_args(
            [
                "--provider", "custom",
                "--base_url", secret_url,
                "--api_key_env", "CUSTOM_EMBARGO_KEY",
                "--models", "secret-model-1",
                "--tiers", "1",
                "--seed_count", "1",
                "--redact_base_url",
                "--dry_run",
            ]
        )
        assert eval_frontier_baselines.resolve_targets(args) == [("custom", "secret-model-1")]
        rc = eval_frontier_baselines.main(
            [
                "--provider", "custom",
                "--base_url", secret_url,
                "--api_key_env", "CUSTOM_EMBARGO_KEY",
                "--models", "secret-model-1",
                "--tiers", "1",
                "--seed_count", "1",
                "--redact_base_url",
                "--dry_run",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert secret_url not in out
        assert "embargoed.internal.example" not in out
        assert "not-a-real-secret" not in out

        redacted = eval_frontier_baselines.sanitize_error_text(
            f"HTTP 502 from {secret_url}/chat/completions (host embargoed.internal.example)",
            base_url=secret_url,
            redact_base_url=True,
        )
        assert secret_url not in redacted
        assert "embargoed.internal.example" not in redacted
        assert "<redacted-base-url>" in redacted
