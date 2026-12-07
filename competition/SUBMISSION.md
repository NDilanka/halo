# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: none
- Team lead: @NDilanka
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `Qwen/Qwen3-4B-Instruct-2507` with Halo 1.3.0 LoRA SFT (`r=64, alpha=128`, 7 linear projections) to perform deterministic 6-DOF closed-loop spacecraft docking across 6 escalating tiers in SpaceBench Dock (`spacebench_dock/`). On locked held-out `test-180`, the deterministic `rule:4` teacher reaches `99.44%` (`179/180`) and measured Base `Qwen/Qwen3-4B-Instruct-2507` scores `0.00%` (`0/180`, `0/30` across all 6 tiers); offline imitation suffered severe covariate shift (`2/60` strict on SFT-v1, `7/60` on dense multi-turn SFT-v2), while naive on-policy DAgger Round 1 (`20/60`) suffered mid-band thruster chatter (`63.76%` burns `>= 1,500 N·s`, `56.67%` fuel-exhaustion failures) and a `-10.39 pp` GSM8K drop caused by `3.0x` CoT compression (`270.3 -> 89.8` mean tokens) from terse human replay. Redesigned DAgger Round 2 (`dagger_r2_100`) supervises 12-turn verified strict-dockable `rule:4` takeover tails from impulse-waste states (cutting mid-band large burns `2.75x` same-split to `23.18%` on `dev-60`, and `20.01%` on `test-180` x3) and replaces human replay with Base-model self-distilled CoTs (`0` overlap across `38,295` holdout items and `78,338` `test-180` turn displays), recovering `+10.08 pp` on full GSM8K (`p=6.70e-18`).

## Result

- **Conditions:** `Qwen/Qwen3-4B-Instruct-2507` + LoRA `dagger-r2-v1/checkpoint-1462` (adapter revision `e8f6826e`), 1x NVIDIA H200, vLLM `temperature=0.0`, `max_workers=64`, `encoding=ladder16`, `system_instruction=concise`, `history_turns=4`, `max_tokens=128`, `max_turns=600`, training seed `42`, `repeats=3` (`n=540`) plus measured Base (`n=180`) on identical locked held-out `TEST_SEEDS 3000..3029` (180 flights/draw).
- **Headline (`test-180` x3 strict docking):** **`0.00% -> 45.56%`** (Base `0/180` vs. trained **`246/540`**, seed-clustered 95% CI `[39.86%, 51.25%]`, SD `2.00 pp`, Cochran's `Q=0.975, p=0.6142`; Draw 1: `78/180 = 43.33%`, Draw 2: `85/180 = 47.22%`, Draw 3: `83/180 = 46.11%`; `99.9984%` valid actions; `720/720` independent Rust FFI replay parity; `~40%` fewer turns than `classical` on solved flights; `rule:4` teacher ceiling `99.44%`).
- **`test-180` Per-Tier Pooled x3 (all Base = `0/30 = 0.0%`):** T1 `92.22%` (`83/90`: `27, 27, 29`), T2 `65.56%` (`59/90`: `20, 22, 17`), T3 `54.44%` (`49/90`: `15, 16, 18`), T4 `1.11%` (`1/90`: `0, 0, 1`), T5 `8.89%` (`8/90`: `2, 4, 2`), T6 `51.11%` (`46/90`: `14, 16, 16`).
- **Validation Splits:** `dev-60` (`2000..2009`): Base `0/60 (0.00%)` x2 runs vs. trained `20/60 (33.33%)`; `dev-180` (`2000..2029`, x1): `41.11%` (`74/180`, 95% CI `[33.85%, 48.67%]`); `unseen-120`: `42.50%` (`51/120`).
- **General Capabilities (paired vs. Base):** GSM8K Full (`n=1,319`): `89.84%` -> `89.54%` (`-0.30 pp`, `p=0.741`); GSM8K Unseen Prompt (`n=200`): `93.00%` -> `90.50%` (`-2.50 pp`, `p=0.302`); MMLU (`n=500`, `max_tokens=64`): `61.20%` -> `59.20%` (`-2.00 pp`, `p=0.154`); Plain Chat (`n=100`): `0/100` dock leaks.

## How to reproduce

```bash
# Exact run.command (Stage 4 training, 1x H200, ~105 min; stages pinned data + R1 warm-start)
python -c "from huggingface_hub import snapshot_download as d; d(repo_id='ThecodebtwHGF/spacebench-sft-rule4', repo_type='dataset', revision='91668f44c2c0d2a46ce7553bc108d949ba5a01b3', allow_patterns=['dagger_r2_v1/*'], local_dir='/tmp/sb_data'); d(repo_id='ThecodebtwHGF/qwen3-4b-spacebench-sft-rule4', revision='e8f6826e6e2a81507709bc50306bbead13182735', allow_patterns=['dagger-r1-v2/checkpoint-1566/*'], local_dir='/tmp/warm_adapter_raw')" && python -m spacebench_dock.prepare_sft_dataset --output_dir /tmp/sb_data/dagger_r2_v1 --materialize_arrow /tmp/data_arrow && python -m spacebench_dock.hf_jobs_runner prepare-warm-start --adapter_dir /tmp/warm_adapter_raw/dagger-r1-v2/checkpoint-1566 --output_dir /tmp/warm_adapter_ckpt --config spacebench_dock/configs/sft_qwen3_4b_lora_dagger_r2.yaml && halo launch sft spacebench_dock/configs/sft_qwen3_4b_lora_dagger_r2.yaml -n 1 --resume_from_checkpoint=/tmp/warm_adapter_ckpt --report_to=none

# Closed-loop evaluation against a served vLLM endpoint (see submission.yaml notes for vllm serve command)
VLLM_SERVER_URL=http://127.0.0.1:8000 python spacebench_dock/evaluate_docking.py --model dagger_r2_100 --split_preset test --seed 0 --max_workers 64 --encoding ladder16 --system_instruction concise --history_turns 4 --max_tokens 128 --max_turns 600 --temperature 0.0 --report_json /tmp/eval_report.json
```

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`, `whitecircle/halo` (1.3.0), `NDilanka/spacebench` (`3a64b68eb08573f443677389789ae2c883820f89`), `openai/gsm8k`, `cais/mmlu`, `HuggingFaceH4/ultrachat_200k`.

## Limits

- Tier 4 remains `1/90` (`1.11%`: `0/30`, `0/30`, `1/30` Draw 3 seed `3023`; `1/30` `dev-180`) and Tier 5 is `8/90` (`8.89%`); vLLM continuous batching at `temp=0.0` produces `80/180` (`44.4%`) flights flipping across the 3 draws (`43` pass `3/3`, `37` `2/3`, `43` `1/3`, `57` `0/3`; Cochran's `Q=0.975, p=0.6142`); cutting fuel exhaustion (`56.7% -> 21.7%`) shifted failures toward close-range contact/corridor/hull failures (`29.4%` pooled `test-180` x3); MMLU passed by 4 strict-inequality items at `max_tokens=64` (`73/500` truncated); `131/997` GSM8K and `88/227` MMLU train-split replay rows share the eval prompt wording (`0` test items overlap).

## Acknowledgment

- Rules read and accepted by: @NDilanka, 2026-12-03
