"""Diagnose rejected completions in SpaceBench Dock trajectory JSONL files.

Reports turn statuses, rejection messages and the most common rejected completions. Each parse failure is
then replayed under three readings of the completion (whole, first line, last line), which shows how many
failures would have parsed had the environment taken a single command line.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from collections import Counter
from pathlib import Path
from typing import Any

from spacebench_dock import ffi
from spacebench_dock.scoring import FlightRecord, load_trajectory_records, summarize_records
from spacebench_dock.window import encoding_code, resolve_library_path

PROBE_VARIANTS = ("whole", "first_line", "last_line")
REJECTED_STATUSES = ("parse_error", "command_error")
TRANSCRIPT_TURNS = 15
EXCERPT_CHARS = 160


def read_episode_rows(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Return the episode rows of a trajectory JSONL file, in file order."""
    rows: list[dict[str, Any]] = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") == "episode":
                rows.append(row)
    return rows


def _turn_log(row: dict[str, Any]) -> list[dict[str, Any]]:
    return list((row.get("info") or {}).get("turn_log") or [])


def _episode_encoding(row: dict[str, Any], override: str | None) -> str:
    name = override or (row.get("info") or {}).get("encoding")
    if not name:
        raise ValueError(f"episode {row.get('id')!r} records no encoding; pass --encoding")
    return str(name)


def _excerpt(text: str) -> str:
    flat = text.replace("\n", "\\n")
    if len(flat) <= EXCERPT_CHARS:
        return flat
    return flat[: EXCERPT_CHARS - 3] + "..."


def candidate_actions(raw_text: str) -> dict[str, str | None]:
    """Return the stripped completion and its first and last non-empty lines (None if there are none)."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return {
        "whole": raw_text.strip(),
        "first_line": lines[0] if lines else None,
        "last_line": lines[-1] if lines else None,
    }


def _accepts(flight: ffi.Flight, action: str | None, encoding: int) -> bool:
    """Return True if the library accepts ``action`` from the state of ``flight``, which is left unchanged."""
    if action is None:
        return False
    twin = flight.clone()
    try:
        twin.step(action, encoding)
    except ffi.SpaceBenchError as exc:
        if exc.status in (ffi.SB_ERR_ACTION_PARSE, ffi.SB_ERR_COMMAND):
            return False
        raise
    finally:
        twin.close()
    return True


def probe_episode(
    lib: ctypes.CDLL,
    row: dict[str, Any],
    record: FlightRecord,
    encoding: int,
) -> dict[str, Any]:
    """Replay one episode's accepted turns, then test each parse failure under every candidate reading.

    A rejected action advances nothing, so each parse failure is tested from the state it was sent in. The
    replay stops at the terminal outcome, or at an accepted turn the library now rejects, and reports that.
    """
    probed = 0
    accepted = dict.fromkeys(PROBE_VARIANTS, 0)
    replay_error: str | None = None
    flight = ffi.Flight(record.tier, record.seed, lib=lib)
    try:
        for turn in _turn_log(row):
            status = turn.get("status")
            raw = str(turn.get("raw_text") or "")
            if status == "ok":
                try:
                    stepped = flight.step(raw.strip(), encoding)
                except ffi.SpaceBenchError as exc:
                    replay_error = f"step {turn.get('step_index')} rejected with status {exc.status}"
                    break
                if stepped.outcome != 0:
                    break
            elif status == "parse_error":
                probed += 1
                candidates = candidate_actions(raw)
                for variant in PROBE_VARIANTS:
                    if _accepts(flight, candidates[variant], encoding):
                        accepted[variant] += 1
    finally:
        flight.close()
    return {"probed": probed, "accepted": accepted, "replay_error": replay_error}


def _transcript_turn(turn: dict[str, Any]) -> dict[str, Any]:
    return {
        "step_index": turn.get("step_index"),
        "status": turn.get("status"),
        "raw": _excerpt(str(turn.get("raw_text") or "")),
        "error": turn.get("error_message"),
    }


def analyze(
    path: str | Path,
    *,
    encoding: str | None,
    top_k: int,
    transcripts: int,
    probe: bool,
) -> dict[str, Any]:
    """Summarize the rejected turns of one trajectory file, probing parse failures when ``probe`` is True.

    Raises ValueError if the episode rows and scored records differ in count, or if probing is on and an
    episode records no encoding and none is given in ``encoding``.
    """
    rows = read_episode_rows(path)
    records = load_trajectory_records(path)
    if len(rows) != len(records):
        raise ValueError(f"{path}: {len(rows)} episode rows but {len(records)} scored records")
    lib = ffi.load_library(resolve_library_path()) if probe else None
    statuses: Counter[str] = Counter()
    error_messages: Counter[str] = Counter()
    rejected_texts: Counter[str] = Counter()
    probe_totals: dict[str, Any] = {
        "episodes": 0,
        "parse_error_turns": 0,
        "accepted": dict.fromkeys(PROBE_VARIANTS, 0),
        "replay_errors": [],
    }
    transcript_rows: list[dict[str, Any]] = []
    for row, record in zip(rows, records, strict=True):
        turns = _turn_log(row)
        for turn in turns:
            status = str(turn.get("status"))
            statuses[status] += 1
            if status in REJECTED_STATUSES:
                error_messages[f"{status}: {turn.get('error_message') or 'unknown'}"] += 1
                rejected_texts[str(turn.get("raw_text") or "").strip()] += 1
        if lib is not None and any(turn.get("status") == "parse_error" for turn in turns):
            result = probe_episode(lib, row, record, encoding_code(_episode_encoding(row, encoding)))
            probe_totals["episodes"] += 1
            probe_totals["parse_error_turns"] += result["probed"]
            for variant in PROBE_VARIANTS:
                probe_totals["accepted"][variant] += result["accepted"][variant]
            if result["replay_error"] is not None:
                probe_totals["replay_errors"].append({"id": row.get("id"), "error": result["replay_error"]})
        first_reject = next((i for i, turn in enumerate(turns) if turn.get("status") in REJECTED_STATUSES), None)
        if first_reject is not None and len(transcript_rows) < transcripts:
            window = turns[max(0, first_reject - TRANSCRIPT_TURNS + 1) : first_reject + 1]
            transcript_rows.append({"id": row.get("id"), "turns": [_transcript_turn(t) for t in window]})
    probe_out = None
    if lib is not None:
        probe_out = {
            **probe_totals,
            "replay_error_count": len(probe_totals["replay_errors"]),
            "replay_errors": probe_totals["replay_errors"][:top_k],
        }
    return {
        "path": str(path),
        "episodes": len(rows),
        "summary": summarize_records(records)["overall"],
        "statuses": dict(statuses.most_common()),
        "rejections": [{"count": n, "message": m} for m, n in error_messages.most_common(top_k)],
        "rejected_completions": [{"count": n, "text": _excerpt(t)} for t, n in rejected_texts.most_common(top_k)],
        "probe": probe_out,
        "transcripts": transcript_rows,
    }


def _pairs(counts: dict[str, int]) -> str:
    return ", ".join(f"{key}={value}" for key, value in counts.items()) or "none"


def format_report(result: dict[str, Any]) -> str:
    """Render one analyze() result as plain text."""
    summary = result["summary"]
    lines = [
        f"== {result['path']}",
        f"episodes {result['episodes']}, strict {summary['strict_count']}/{summary['flights']}"
        f" ({100.0 * summary['strict_rate']:.1f}%), invalid episodes {summary['invalid_episodes']}",
        "turn statuses: " + _pairs(result["statuses"]),
        "rejections:",
    ]
    lines += [f"  {item['count']:>6}  {item['message']}" for item in result["rejections"]]
    lines.append("most common rejected completions:")
    lines += [f"  {item['count']:>6}  {item['text']}" for item in result["rejected_completions"]]
    probe = result["probe"]
    if probe is None:
        lines.append("probe: skipped")
    else:
        lines.append(f"probe: {probe['parse_error_turns']} parse_error turns in {probe['episodes']} episodes")
        for variant in PROBE_VARIANTS:
            note = " (expected 0: the run rejected this text)" if variant == "whole" else ""
            lines.append(f"  accepted as {variant}: {probe['accepted'][variant]}{note}")
        lines.append(f"  replay errors: {probe['replay_error_count']}")
        lines += [f"    {item['id']}: {item['error']}" for item in probe["replay_errors"]]
    for item in result["transcripts"]:
        lines.append(f"transcript {item['id']}:")
        for turn in item["turns"]:
            error = f"  <- {turn['error']}" if turn["error"] else ""
            lines.append(f"  step {turn['step_index']} [{turn['status']}] \"{turn['raw']}\"{error}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Diagnose rejected completions in SpaceBench Dock trajectories.")
    parser.add_argument("trajectories", nargs="+", help="Trajectory JSONL files from evaluate_docking.")
    parser.add_argument(
        "--encoding",
        choices=("ticks", "ladder16"),
        default=None,
        help="Action encoding for the replay; defaults to each episode's recorded encoding.",
    )
    parser.add_argument("--top_k", type=int, default=20, help="Rows shown per ranking.")
    parser.add_argument("--transcripts", type=int, default=3, help="Episodes with a rejection to transcribe.")
    parser.add_argument("--skip_probe", action="store_true", help="Skip the library replay of parse failures.")
    parser.add_argument("--json_out", default=None, help="Path to write the full analysis as JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Analyze each trajectory file, print the reports, and optionally write the analyses as JSON."""
    args = parse_args(argv)
    results = [
        analyze(
            path,
            encoding=args.encoding,
            top_k=args.top_k,
            transcripts=args.transcripts,
            probe=not args.skip_probe,
        )
        for path in args.trajectories
    ]
    print("\n\n".join(format_report(result) for result in results))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
