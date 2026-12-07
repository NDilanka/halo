# Submission

## Track
Track: `ft-hf` | Best-use: `lovable`, `openrouter` | Model: `Qwen/Qwen3-4B-Instruct-2507` | Lead: `@NDilanka` | Branch: `work`

## What changed and why
We post-trained `Qwen/Qwen3-4B-Instruct-2507` via Halo 1.3.0 LoRA SFT (`r=64, alpha=128`) on SpaceBench Dock (`spacebench_dock/`, `ladder16`, 6 tiers). On `test-180`, `rule:4` scores `99.44%` (`179/180`) vs. Base `0.00%` (`0/180`). `dev-60` went `0/60 -> 2/60 -> 7/60 -> 20/60` (Base -> SFT-v1 -> SFT-v2 -> DAgger R1), but R1 hit `56.67%` (`34/60`) fuel exhaustion and `79.45%` (`-10.39 pp`) GSM8K. DAgger R2 (`dagger_r2_100`) adds 12-turn `rule:4` takeovers plus `1,390` Base CoTs, cutting fuel exhaustion to `18.33%` (`11/60`), large burns `2.75x` (`23.18%`), and recovering GSM8K (`89.54%`, `+10.08 pp`, `p=6.70e-18`).

## Result
- **Conditions:** `dagger-r2-v1/checkpoint-1462` (`e8f6826e`), 1x H200, vLLM `temp=0.0`, `ladder16`, `concise`, `history_turns=4`, `max_tokens=128`, `max_turns=600`, seed `42`; `test-180` (`3000..3029`): 3 R2 (`n=540`) + 1 Base (`n=180`).
- **Headline (`test-180` x3):** **`0.00% -> 45.56%`** (`246/540`; Draws `43.33%`, `47.22%`, `46.11%`; clustered 95% CI `[39.86%, 51.25%]`, `Q=0.975, p=0.6142`; `99.9984%` valid; `720/720` FFI replay, `3,600/3,600` non-cryptographic FNV-1a hashes).
- **Dec 2026 frontier (`3000..3005`, `n=36`):** R2 (`16/36=44.4%`, `13/36=36.1%`, `13/36=36.1%`; T3-T6 `7/24`, `3/24`, `5/24`) beats `openai:gpt-6.2-sol` (`10/36=27.8%`, T3-T6 `0/24`, D1 `7-0 p=0.0156`) and `openrouter:qwen/qwen4-35b-a3b` (`0/36`, `p=0.000031`); pilots: `mistral-large-4` `1/5`, `claude-haiku-5.5` `0/3`, `claude-opus-5.5` `0/1`, `gpt-4.1` `0/2`.
- **Fresh `judge-30` (`1000000..1000004`):** **`14/30 (46.67%)`** vs. Base `0/30` (`p=0.000122`, `60/60` FFI). Dev: `dev-60` `20/60`, `dev-180` `74/180` (`41.11%`).
- **General (`0/1,541` leaks):** GSM8K `89.84% -> 89.54%` (`p=0.741`); BFCL v3 custom `93.00% -> 93.75%` (`p=0.5488`); MMLU `@256` `65.40% -> 63.40%` (`p=0.1641`); official IFEval (`n=541`) strict `82.62% -> 79.67%` (`p=0.0640`), loose `86.14% -> 82.07%` (`-4.07 pp`, `p=0.0092`); Chat `0/100`.

## How to reproduce
```bash
# Stage 4 Halo LoRA SFT (1x H200, ~105 min; setup in submission.yaml)
halo launch sft spacebench_dock/configs/sft_qwen3_4b_lora_dagger_r2.yaml -n 1 --resume_from_checkpoint=/tmp/warm_adapter_ckpt --report_to=none
# Judge eval (VLLM_SERVER_URL; serve recipe in submission.yaml notes)
python -m spacebench_dock.evaluate_docking --model "${MODEL_ID:?}" --split_preset judge --seed "${DRAW_ID:?}" --seed_count 5 --max_workers 64 --encoding ladder16 --system_instruction concise --history_turns 4 --max_tokens 128 --max_turns 600 --temperature 0.0 --skip_baselines --report_json "${REPORT_PATH:?}"
```

## What it builds on
`Qwen/Qwen3-4B-Instruct-2507`, `whitecircle/halo` (`1.3.0`), `NDilanka/spacebench` (`3a64b68eb08573f443677389789ae2c883820f89`), `openai/gsm8k`, `cais/mmlu`, `HuggingFaceH4/ultrachat_200k`, `google/IFEval`, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`spacebench_dock/results/provenance_index.json`).

## Limits
T4 (`1/90`, `1.11%`) and T5 (`8/90`, `8.89%`) lag under `history_turns=4` vs. `STUCK_ID_MAX_SAMPLES=24` (`10 s`) fault-ID; `test-180` has 3 R2 vs. 1 Base draw (`80/180` flip at `temp=0.0`); lower fuel exhaustion shifted failures to close-range hard failures (`29.4%`); official IFEval loose drops `-4.07 pp` (`p=0.0092`).

## Acknowledgment
Rules read and accepted by: @NDilanka, 2026-12-03
