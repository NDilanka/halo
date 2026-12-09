#!/usr/bin/env bash
# Self-contained single-container SpaceBench Dock evaluation wrapper.
# Designed for one unprivileged public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 container
# with zero required environment variables, zero nested Docker, and zero halo.* imports.
#
# Default: interleaved 3x paired test-180 (TEST_SEEDS 3000..3029 x T1..T6, seeds 101,102,103)
#          scoring dagger_r2_100 and Base Qwen/Qwen3-4B-Instruct-2507 with 100% Rust FFI replay verification.
# Examples:
#   bash spacebench_dock/judge_eval.sh
#   bash spacebench_dock/judge_eval.sh --smoke
#   bash spacebench_dock/judge_eval.sh --suite judge --judge_draw 0 --seed_count 5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
BASE_REV="cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER_REPO="ThecodebtwHGF/qwen3-4b-spacebench-sft-rule4"
ADAPTER_REV="e8f6826e6e2a81507709bc50306bbead13182735"
ADAPTER_SUBDIR="dagger-r2-v1/checkpoint-1462"
ADAPTER_ALIAS="dagger_r2_100"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/spacebench_eval_XXXXXX")"
VLLM_LOG="$WORK_DIR/vllm_serve.log"
REPORT_OUT="${REPORT_PATH:-$WORK_DIR/eval_report.json}"
VLLM_PID=""

cleanup() {
  local rc=$?
  if [ -n "${VLLM_PID:-}" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill -TERM "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$VLLM_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

# 1. Verify frozen FFI library SHA-256 against BUILD_INFO.txt.
python3 - <<'PY'
from spacebench_dock.window import resolve_library_path, verify_library_sha256
lib = resolve_library_path()
sha = verify_library_sha256(lib)
print(f"[judge_eval] verified FFI library {lib} sha256={sha}", flush=True)
PY

# 2. Pick a free loopback port unless PORT is explicitly supplied.
PORT="${PORT:-$(python3 - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)}"

# 3. Download pinned public LoRA adapter anonymously (uses HF_TOKEN only if set).
ADAPTER_ROOT="$WORK_DIR/adapter"
ADAPTER_DIR="$ADAPTER_ROOT/$ADAPTER_SUBDIR"
python3 - "$ADAPTER_REPO" "$ADAPTER_REV" "$ADAPTER_SUBDIR" "$ADAPTER_ROOT" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, rev, subdir, dest = sys.argv[1:5]
token = os.environ.get("HF_TOKEN") or False
snapshot_download(
    repo_id=repo,
    repo_type="model",
    revision=rev,
    allow_patterns=[f"{subdir}/*"],
    local_dir=dest,
    token=token,
)
print(f"[judge_eval] downloaded {repo}@{rev}:{subdir} -> {dest}", flush=True)
PY

if [ ! -f "$ADAPTER_DIR/adapter_config.json" ] || [ ! -f "$ADAPTER_DIR/adapter_model.safetensors" ]; then
  echo "[judge_eval] error: expected adapter files missing under $ADAPTER_DIR" >&2
  exit 1
fi

# 4. Launch vLLM serving both pinned Base model and pinned LoRA adapter on 127.0.0.1:$PORT.
echo "[judge_eval] starting vllm serve on 127.0.0.1:$PORT (log: $VLLM_LOG)..."
vllm serve "$BASE_MODEL" \
  --revision "$BASE_REV" \
  --served-model-name "$BASE_MODEL" \
  --enable-lora \
  --max-loras 1 \
  --max-lora-rank 64 \
  --lora-modules "${ADAPTER_ALIAS}=${ADAPTER_DIR}" \
  --max-model-len 8192 \
  --enable-prefix-caching \
  --generation-config vllm \
  --host 127.0.0.1 \
  --port "$PORT" \
  > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

# 5. Wait until /health is 200 and /v1/models lists both Base and LoRA adapter.
READY_TIMEOUT="${VLLM_READY_TIMEOUT:-900}"
python3 - "$PORT" "$BASE_MODEL" "$ADAPTER_ALIAS" "$VLLM_PID" "$READY_TIMEOUT" <<'PY'
import json, os, sys, time, urllib.request

port = int(sys.argv[1])
base_model, adapter_alias = sys.argv[2], sys.argv[3]
pid = int(sys.argv[4])
timeout_sec = int(sys.argv[5])
deadline = time.monotonic() + timeout_sec
health_url = f"http://127.0.0.1:{port}/health"
models_url = f"http://127.0.0.1:{port}/v1/models"

while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        print("[judge_eval] error: vllm serve exited during startup", file=sys.stderr)
        sys.exit(1)
    try:
        with urllib.request.urlopen(health_url, timeout=5) as r:
            if r.status != 200:
                time.sleep(2)
                continue
        with urllib.request.urlopen(models_url, timeout=5) as r:
            data = json.load(r)
        served = {str(m.get("id")) for m in data.get("data", [])}
        if base_model in served and adapter_alias in served:
            print(f"[judge_eval] vLLM ready on port {port}; served={sorted(served)}", flush=True)
            sys.exit(0)
    except Exception:
        pass
    time.sleep(2)

print(f"[judge_eval] error: timed out waiting {timeout_sec}s for vLLM readiness", file=sys.stderr)
sys.exit(1)
PY
READY_RC=$?
if [ "$READY_RC" -ne 0 ]; then
  echo "[judge_eval] --- vllm_serve.log tail ---" >&2
  tail -n 60 "$VLLM_LOG" >&2 || true
  exit "$READY_RC"
fi

# 6. Run dependency-light paired evaluator with 100% Rust FFI replay verification.
python3 -m spacebench_dock.standalone_eval \
  --base_url "http://127.0.0.1:${PORT}/v1" \
  --base_model "$BASE_MODEL" \
  --cand_model "$ADAPTER_ALIAS" \
  --report_json "$REPORT_OUT" \
  "$@"

echo "[judge_eval] validated report written to: $REPORT_OUT"
