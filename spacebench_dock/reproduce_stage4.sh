#!/usr/bin/env bash
# Self-contained Stage 4 Halo LoRA SFT reproduction script (1x H200 / Blackwell, ~105 min).
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 (or :blackwell-1.3.0) with zero
# required environment variables, pinned anonymous HF downloads, strict Arrow split verification,
# and clean scratch outputs outside the repository tree.
#
# Examples:
#   bash spacebench_dock/reproduce_stage4.sh
#   bash spacebench_dock/reproduce_stage4.sh --max_steps=3 --save_strategy=no --eval_strategy=no

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
BASE_REV="cdbee75f17c01a7cc42f958dc650907174af0554"
DATASET_REPO="ThecodebtwHGF/spacebench-sft-rule4"
DATASET_REV="91668f44c2c0d2a46ce7553bc108d949ba5a01b3"
DATASET_SUBDIR="dagger_r2_v1"
WARM_REPO="ThecodebtwHGF/qwen3-4b-spacebench-sft-rule4"
WARM_REV="e8f6826e6e2a81507709bc50306bbead13182735"
WARM_SUBDIR="dagger-r1-v2/checkpoint-1566"
BASE_CONFIG="spacebench_dock/configs/sft_qwen3_4b_lora_dagger_r2.yaml"

WORK_DIR="${SPACEBENCH_WORK_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/spacebench_stage4_XXXXXX")}"
DATA_RAW="$WORK_DIR/sb_data"
DATA_DIR="$DATA_RAW/$DATASET_SUBDIR"
ARROW_DIR="$WORK_DIR/data_arrow"
WARM_RAW="$WORK_DIR/warm_adapter_raw"
WARM_SRC="$WARM_RAW/$WARM_SUBDIR"
WARM_CKPT="$WORK_DIR/warm_adapter_ckpt"
BASE_MODEL_DIR="$WORK_DIR/base_model"
RESOLVED_CFG="$WORK_DIR/sft_run.yaml"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out_stage4}"

mkdir -p "$WORK_DIR" "$DATA_RAW" "$WARM_RAW" "$BASE_MODEL_DIR"
echo "[reproduce_stage4] work_dir=$WORK_DIR output_dir=$OUTPUT_DIR"

# 1. Verify frozen FFI library SHA-256 against BUILD_INFO.txt.
python3 - <<'PY'
from spacebench_dock.window import resolve_library_path, verify_library_sha256
lib = resolve_library_path()
sha = verify_library_sha256(lib)
print(f"[reproduce_stage4] verified FFI library {lib} sha256={sha}", flush=True)
PY

# 2. Download pinned public dataset, Stage 3 warm-start adapter, and pinned Base model + tokenizer.
python3 - "$DATASET_REPO" "$DATASET_REV" "$DATASET_SUBDIR" "$DATA_RAW" \
          "$WARM_REPO" "$WARM_REV" "$WARM_SUBDIR" "$WARM_RAW" \
          "$BASE_MODEL" "$BASE_REV" "$BASE_MODEL_DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

(
    ds_repo, ds_rev, ds_sub, ds_dir,
    warm_repo, warm_rev, warm_sub, warm_dir,
    base_repo, base_rev, base_dir,
) = sys.argv[1:12]
token = os.environ.get("HF_TOKEN") or False

snapshot_download(
    repo_id=ds_repo, repo_type="dataset", revision=ds_rev,
    allow_patterns=[f"{ds_sub}/*"], local_dir=ds_dir, token=token,
)
snapshot_download(
    repo_id=warm_repo, repo_type="model", revision=warm_rev,
    allow_patterns=[f"{warm_sub}/*"], local_dir=warm_dir, token=token,
)
snapshot_download(
    repo_id=base_repo, repo_type="model", revision=base_rev,
    local_dir=base_dir, token=token,
)
print(
    f"[reproduce_stage4] downloaded pinned dataset={ds_repo}@{ds_rev[:8]}, "
    f"warm_start={warm_repo}@{warm_rev[:8]}, base={base_repo}@{base_rev[:8]}",
    flush=True,
)
PY

# 3. Verify dataset files and materialize Arrow splits (asserting both train and test exist).
python3 -m spacebench_dock.prepare_sft_dataset \
  --output_dir "$DATA_DIR" \
  --materialize_arrow "$ARROW_DIR"

if [ ! -d "$ARROW_DIR/train" ] || [ ! -d "$ARROW_DIR/test" ]; then
  echo "[reproduce_stage4] error: Arrow materialization missing train or test split under $ARROW_DIR" >&2
  exit 1
fi

# 4. Write resolved YAML (dataset is str|list[str] in HaloArgumentParser so it must live in YAML)
#    and verify warm-start adapter rank/alpha/targets match the Stage 4 recipe.
python3 - "$BASE_CONFIG" "$RESOLVED_CFG" "$BASE_MODEL_DIR" "$ARROW_DIR" "$OUTPUT_DIR" "$WARM_SRC" <<'PY'
import json, pathlib, sys, yaml

base_cfg_path, out_cfg_path, base_model_dir, arrow_dir, output_dir, warm_src = sys.argv[1:7]
cfg = yaml.safe_load(pathlib.Path(base_cfg_path).read_text(encoding="utf-8"))
cfg["model_name_or_path"] = base_model_dir
cfg["dataset"] = arrow_dir
cfg["output_dir"] = output_dir
cfg["report_to"] = "none"

warm_cfg_file = pathlib.Path(warm_src) / "adapter_config.json"
if not warm_cfg_file.is_file():
    raise SystemExit(f"warm-start adapter_config.json missing at {warm_cfg_file}")
warm_cfg = json.loads(warm_cfg_file.read_text(encoding="utf-8"))
if int(warm_cfg.get("r", -1)) != int(cfg["lora_r"]):
    raise SystemExit(f"warm-start r={warm_cfg.get('r')} != config lora_r={cfg['lora_r']}")
if int(warm_cfg.get("lora_alpha", -1)) != int(cfg["lora_alpha"]):
    raise SystemExit(f"warm-start lora_alpha={warm_cfg.get('lora_alpha')} != config lora_alpha={cfg['lora_alpha']}")
warm_targets = sorted(warm_cfg.get("target_modules") or [])
cfg_targets = sorted(cfg.get("lora_target_modules") or [])
if warm_targets != cfg_targets:
    raise SystemExit(f"warm-start target_modules={warm_targets} != config {cfg_targets}")

pathlib.Path(out_cfg_path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"[reproduce_stage4] wrote resolved config to {out_cfg_path} (LoRA r={cfg['lora_r']}, alpha={cfg['lora_alpha']})", flush=True)
PY

# 5. Prepare step-0 warm-start checkpoint for Halo restore_adapters (fresh optimizer & cosine LR).
python3 -m spacebench_dock.hf_jobs_runner prepare-warm-start \
  --adapter_dir "$WARM_SRC" \
  --output_dir "$WARM_CKPT" \
  --config "$RESOLVED_CFG"

# 6. Launch single-GPU Halo LoRA SFT.
halo launch sft "$RESOLVED_CFG" \
  -n 1 \
  --resume_from_checkpoint="$WARM_CKPT" \
  --report_to=none \
  "$@"

echo "[reproduce_stage4] completed Stage 4 SFT; outputs under: $OUTPUT_DIR"
