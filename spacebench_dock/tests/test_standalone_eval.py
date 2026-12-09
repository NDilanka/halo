"""Tests for spacebench_dock.standalone_eval and evaluate_docking pre-write validation."""

from __future__ import annotations

import ast
import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from spacebench_dock import ffi, standalone_eval
from spacebench_dock.window import encoding_code, resolve_library_path, teacher_code

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _precompute_rule4_actions(tier: int, seed: int, encoding: str = "ladder16") -> tuple[str, list[str]]:
    """Return `(initial_display, actions)` from the real deterministic rule:4 teacher on `(tier, seed)`."""
    lib = ffi.load_library(resolve_library_path())
    enc = encoding_code(encoding)
    t_kind, t_param = teacher_code("rule4")
    flight = ffi.Flight(tier, seed, teacher=True, lib=lib)
    actions: list[str] = []
    try:
        first_display = flight.display()
        for _ in range(600):
            act = flight.teacher_action(t_kind, t_param, enc)
            actions.append(act)
            turn = flight.step(act, encoding=enc)
            if turn.outcome != 0:
                break
        return first_display, actions
    finally:
        flight.close()


def _start_mock_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    srv.daemon_threads = True
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def test_standalone_eval_has_zero_halo_imports() -> None:
    """standalone_eval.py must never import halo.* so it runs in halo:vllm-0.32.0-1.3.0."""
    src = (REPO_ROOT / "spacebench_dock" / "standalone_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    halo_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "halo" or alias.name.startswith("halo."):
                    halo_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "halo" or node.module.startswith("halo."):
                halo_imports.append(node.module)
    assert halo_imports == [], f"standalone_eval.py must not import halo.*: {halo_imports}"


def test_standalone_eval_smoke_paired_replay_and_window(tmp_path: Path) -> None:
    """End-to-end smoke test against mock OpenAI server + real FFI library."""
    # Precompute real rule:4 teacher sequences for T1 seeds 3000 & 3001, indexed by initial display text.
    display_to_script: dict[str, list[str]] = {}
    for s in (3000, 3001):
        first_disp, acts = _precompute_rule4_actions(1, s)
        display_to_script[first_disp] = acts

    # Track per-(seed_display) step index via assistant-turn history or exact step matching.
    # For deterministic multi-turn tracking under history_turns=4, map each simulator display to its action.
    display_to_action: dict[str, str] = {}
    lib = ffi.load_library(resolve_library_path())
    enc = encoding_code("ladder16")
    t_kind, t_param = teacher_code("rule4")
    for s in (3000, 3001):
        fl = ffi.Flight(1, s, teacher=True, lib=lib)
        try:
            for _ in range(600):
                disp = fl.display()
                act = fl.teacher_action(t_kind, t_param, enc)
                display_to_action[disp] = act
                turn = fl.step(act, encoding=enc)
                if turn.outcome != 0:
                    break
        finally:
            fl.close()

    observed_requests: list[dict[str, Any]] = []
    lock = threading.Lock()

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({
                    "data": [
                        {"id": "Qwen/Qwen3-4B-Instruct-2507"},
                        {"id": "dagger_r2_100"},
                    ]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                observed_requests.append(req_body)
            model = req_body["model"]
            last_user = req_body["messages"][-1]["content"]
            if model == "dagger_r2_100":
                reply = display_to_action[last_user]
            else:
                # Base emits invalid action to trigger exact invalid_action_limit termination quickly.
                reply = "not a valid docking command"
            resp = {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, base_url = _start_mock_server(MockHandler)
    report_path = tmp_path / "smoke_report.json"
    traces_dir = tmp_path / "traces"
    try:
        rc = standalone_eval.main([
            "--base_url", base_url,
            "--smoke",
            "--max_workers", "2",
            "--max_invalid_actions", "2",
            "--save_trajectories_dir", str(traces_dir),
            "--report_json", str(report_path),
        ])
    finally:
        srv.shutdown()
        srv.server_close()

    assert rc == 0
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Verify paired interleaving order and strict counts.
    assert [a["arm_name"] for a in report["arms"]] == ["cand_s101", "base_s101"]
    assert report["paired_headline"]["cand_strict"] == 2
    assert report["paired_headline"]["base_strict"] == 0
    assert report["paired_headline"]["flights_per_model"] == 2
    assert report["paired_headline"]["delta_pp"] == 100.0

    # Verify 100% independent Rust FFI replay parity.
    assert report["ffi_replay_verification"]["episodes_verified"] == 4
    assert report["ffi_replay_verification"]["episodes_expected"] == 4
    assert report["ffi_replay_verification"]["canonical_uint64_hashes_verified"] == 20
    assert report["ffi_replay_verification"]["mismatches"] == 0

    # Verify sliding window cap (history_turns=4 => max 1 + 2*4 + 1 = 10 messages) & seed=101 payload.
    assert len(observed_requests) > 0
    assert all(req.get("seed") == 101 for req in observed_requests)
    assert max(len(req["messages"]) for req in observed_requests) <= 10

    # Verify trace JSONLs were persisted cleanly.
    assert (traces_dir / "cand_s101.traces.jsonl").is_file()
    assert (traces_dir / "base_s101.traces.jsonl").is_file()


def test_standalone_eval_aborts_before_writing_report_on_error(tmp_path: Path) -> None:
    """When any episode hits a generation error, exit code is 1 and --report_json is NOT created."""

    class FailingHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({
                "data": [{"id": "Qwen/Qwen3-4B-Instruct-2507"}, {"id": "dagger_r2_100"}]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "injected failure"}')

    srv, base_url = _start_mock_server(FailingHandler)
    report_path = tmp_path / "should_not_exist.json"
    try:
        rc = standalone_eval.main([
            "--base_url", base_url,
            "--smoke",
            "--max_retries", "0",
            "--max_workers", "1",
            "--report_json", str(report_path),
        ])
    finally:
        srv.shutdown()
        srv.server_close()

    assert rc == 1
    assert not report_path.exists()


def test_verify_flight_replay_detects_tampered_hash() -> None:
    """Independent FFI replay must fail loud when a hash or metric is tampered."""
    _, actions = _precompute_rule4_actions(1, 3000)
    lib_path = resolve_library_path()
    lib = ffi.load_library(lib_path)
    fl = ffi.Flight(1, 3000, teacher=False, lib=lib)
    try:
        for act in actions:
            fl.step(act, encoding=encoding_code("ladder16"))
        m = fl.metrics()
        h = standalone_eval._hashes_to_dict(fl.hashes())
        expected_metrics = {
            "outcome": int(m.outcome),
            "turns_taken": int(m.turns_taken),
            "elapsed_ticks": int(m.elapsed_ticks),
            "total_impulse_n_s": float(m.total_impulse_n_s),
            "safety_violations": int(m.safety_violations),
            "holds_completed": [bool(m.holds_completed[i]) for i in range(3)],
            "strict_success": bool(m.strict_success),
        }
    finally:
        fl.close()

    ok, err = standalone_eval.verify_flight_replay(
        tier=1,
        seed=3000,
        encoding="ladder16",
        executed_actions=actions,
        expected_metrics=expected_metrics,
        expected_hashes=h,
        lib_path=lib_path,
    )
    assert ok and err is None

    bad_hashes = dict(h)
    bad_hashes["outcome"] = "0000000000000000"
    ok2, err2 = standalone_eval.verify_flight_replay(
        tier=1,
        seed=3000,
        encoding="ladder16",
        executed_actions=actions,
        expected_metrics=expected_metrics,
        expected_hashes=bad_hashes,
        lib_path=lib_path,
    )
    assert not ok2
    assert err2 is not None and "hash mismatch" in err2


def test_length_cutoff_and_empty_turn_recovery() -> None:
    """Verify length-cutoff and empty-turn nudges match SpacebenchDockEnvironment and enforce recovery cap."""
    calls: list[dict[str, Any]] = []

    class CutoffHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            calls.append(req)
            idx = len(calls)
            if idx == 1:
                resp = {"choices": [{"message": {"role": "assistant", "content": "cut"}, "finish_reason": "length"}]}
            elif idx == 2:
                resp = {"choices": [{"message": {"role": "assistant", "content": "   "}, "finish_reason": "stop"}]}
            else:
                resp = {"choices": [{"message": {"role": "assistant", "content": "cut2"}, "finish_reason": "length"}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, base_url = _start_mock_server(CutoffHandler)
    try:
        rec, _ = standalone_eval.run_single_episode(
            tier=1,
            seed=3000,
            model="test-model",
            base_url=base_url,
            api_key="EMPTY",
            lib_path=resolve_library_path(),
            max_length_cutoff_recoveries=2,
            max_turns=10,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert rec.length_cutoff_turns == 2
    assert rec.empty_turns == 1
    assert rec.termination_reason == "length_cutoff_limit"
    # Second request carries LENGTH_CUTOFF_NUDGE; third carries EMPTY_TURN_NUDGE.
    assert calls[1]["messages"][-1]["content"].startswith(standalone_eval.LENGTH_CUTOFF_NUDGE)
    assert calls[2]["messages"][-1]["content"].startswith(standalone_eval.EMPTY_TURN_NUDGE)
