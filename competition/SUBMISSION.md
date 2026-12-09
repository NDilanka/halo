# Submission

## Track
Track: `ft-hf` | Best-use: `lovable`, `openrouter` | Model: `Qwen/Qwen3-4B-Instruct-2507` | Lead: `@NDilanka` | Public fork: `NDilanka/halo`, branch `work` | Writeup: https://orbital-flight-playground.lovable.app/research | Demo video: https://huggingface.co/datasets/ThecodebtwHGF/spacebench-evals/resolve/main/demo/spacebench-dock-demo.mp4

## What changed and why
We post-trained `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`) via Halo 1.3.0 LoRA SFT (`r=64, alpha=128`) on SpaceBench Dock (`spacebench_dock/`, `ladder16`, 6 tiers; `rule:4` teacher `99.44%` = `179/180`). `dev-60` rose `0/60 -> 2/60 -> 7/60 -> 20/60` (Base -> SFT-v1 -> SFT-v2 -> DAgger R1), but R1 hit `56.67%` (`34/60`) fuel exhaustion and `79.45%` (`-10.39 pp`) GSM8K. DAgger R2 (`dagger_r2_100`) adds 12-turn `rule:4` takeovers plus `1,390` Base CoTs, cutting fuel exhaustion to `18.33%` (`11/60`), large burns `2.75x` (`23.18%`), and recovering GSM8K (`89.54%`, `+10.08 pp`, `p=6.70e-18`). Total campaign HF spend: `$142.16 / $150.00` (Stage 4 retrain alone: `$8.78`; `$7.84` reserve, `0` orphans).

## Result
- **Certified `test-180` x3 paired (Branch B, `3000..3029`, 1x H200 vLLM `temp=0.0`, `ladder16`, `history_turns=4`):** **`+46.11 pp`** (**`249/540 = 46.11%`** locked R2 vs. paired Base **`0/540 = 0.00%`**; seeds `101/102/103`: `78, 88, 83 / 180` = `43.33%`, `48.89%`, `46.11%`, per-draw exact McNemar `p<=6.62e-24`; 180-scenario clustered 95% CI `[40.38%, 51.84%]`, 30-seed CI `[42.79%, 49.43%]`; leave-seed-3000-out `241/522 = 46.17%`, `+0.06 pp`; `99.9960%` valid; `1,080/1,080` FFI replay, `5,400/5,400` hashes, `0.000000 N*s`). Historical x3: `246/540 (45.56%)` (leave-3000-out `240/522 = 45.98%`); 6-draw stability `495/1,080 (45.83%)`. Cold Stage 4 retrain (`105.33 min`, `$8.78`) matched `global_step=1462`, `76,784,336` attended / `1,094,403` output tokens, `264,309,400`-byte size, and `train_loss=0.1301`; signed-out flight of cold-retrained `c49360f4` on `test-180` `seed=101` matched locked `seed=101` to the flight (`78/180 = 43.33%`, `165/180` `holds>=1`, `41,108/41,108 = 100.0000%` valid, `180/180` FFI exact).
- **Fresh `judge-30` (`1000000..1000004`) & Dec 2026 frontier (`n=36` & 8-model matched `n=12`):** `judge-30` `14/30 (46.67%)` vs. Base `0/30` (`p=0.000122`). On 36 flights (`3000..3005`, `history_turns=4`), R2 (`16, 13, 13 / 36`; T3-T6 `7, 3, 5 / 24`) outperforms `openai:gpt-6.2-sol` on hard tiers (`10/36=27.8%`, T1-T2 `10/12`, T3-T6 `0/24`; T3-T6 `p=0.0156/0.2500/0.0625`) and `openrouter:qwen/qwen4-35b-a3b` (`0/36`, `p=0.000031`). On the matched 12-flight slice (`3000..3001`, `48/48` new FFI replay exact), R2 Branch B (`15/36=41.7%`, draws `6,5,4/12`, Easy `9/12=75.0%`, Hard `6/24`, `history_turns=4`; Hist. `11/36=30.6%`) is behind `claude-fable-5.2` (`8/12=66.7%`, Droid CLI full-episode) and ahead of `gemini-4-neon` (`4/12=33.3%`, Droid CLI full-episode), `openai:gpt-6.2-astra` (`3/12=25.0%`, `$9.72`, `history_turns=4`), `openai:gpt-6.2-sol` (`3/12=25.0%`, Easy `3/4=75.0%`), `claude-opus-5-5` (`2/12=16.7%`, Droid CLI full-episode), `qwen4-35b-a3b` (`0/12`), and Base (`0/12`).
- **General retention (`0/1,541` leaks, `0/941` IFEval+BFCL dedup) & OpenRouter blind chat (`0/400` leaks, `$1.79`):** GSM8K `89.84% -> 89.54%` (`p=0.741`); BFCL v3 custom verifier `93.00% -> 93.75%` (`p=0.5488`); MMLU `@256` `65.40% -> 63.40%` (`p=0.1641`); official IFEval (`n=541`) shows a modest conciseness trade-off: strict `82.62% -> 79.67%` (`p=0.0640`), loose `86.14% -> 82.07%` (`-4.07 pp`, `p=0.0092`). Dual-order UltraChat-100 (`400/400` verdicts): neither judge detected a significant preference (`47.25%` half-tie = `189/400`, `57.5%` R2 vs. `63.0%` Base win+tie, `p=0.239`; `claude-sonnet-5.5` strict tie `22 vs 22` `p=1.000`, `gpt-4.1` `11 vs 16` `p=0.442`), while exposing strong Slot-B recency bias (`239/318 = 75.16%`, `p=7.60e-20`; `62/200` order flips, `60/62` always Slot B) neutralized by `--both_orders`.

## How to reproduce
```bash
# Stage 4 Halo LoRA SFT (halo:hopper-1.3.0, 1x H200, ~105 min; signed-out --max_steps=2 smoke verified exit 0 in 106s)
bash spacebench_dock/reproduce_stage4.sh
# Single-container paired eval (halo:vllm-0.32.0-1.3.0; signed-out --smoke verified exit 0 in 177s: 2/2 vs 0/2, 4/4 FFI exact)
bash spacebench_dock/judge_eval.sh
```

## What it builds on
`Qwen/Qwen3-4B-Instruct-2507`, `whitecircle/halo` (`1.3.0`), `NDilanka/spacebench` (`3a64b68eb08573f443677389789ae2c883820f89`), `openai/gsm8k`, `cais/mmlu`, `HuggingFaceH4/ultrachat_200k`, `google/IFEval`, `google-research/instruction_following_eval`, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`spacebench_dock/results/provenance_index.json`).

## Limits
T4 (`4/90 = 4.44%` clean-room, `1/90` hist.) and T5 (`5/90 = 5.56%`, `8/90` hist.) lag under `history_turns=4` vs. `STUCK_ID_MAX_SAMPLES=24` (`10 s`) teacher fault-ID; vLLM batching flips individual flights (`43.33%`–`48.89%`); cold retrain produces distinct bf16 safetensors bytes (empirically verified `78/180` exact match on `seed=101`); lower fuel exhaustion shifted failures to close-range hard failures (`29.4%`); official IFEval loose drops `-4.07 pp` (`p=0.0092`); BFCL uses a custom JSON verifier.

## Acknowledgment
Rules read and accepted by: @NDilanka, 2026-12-03
