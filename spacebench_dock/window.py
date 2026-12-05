"""Shared sliding-window view, seed partitions and option parsing for SpaceBench Dock."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from spacebench_dock import ffi

TIERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

# Disjoint deterministic seed ranges. Dev and test are strictly held out from every training split.
DEV_SEEDS: range = range(2000, 2030)
TEST_SEEDS: range = range(3000, 3030)
SFT_TRAIN_SEEDS: range = range(10000, 10500)
RL_TRAIN_SEEDS: range = range(20000, 21000)
DAGGER_SEEDS: range = range(40000, 41000)

EVAL_HOLD_OUT_SEEDS: frozenset[int] = frozenset(DEV_SEEDS) | frozenset(TEST_SEEDS)

DEFAULT_HISTORY_TURNS: int = 4
DEFAULT_MAX_INVALID_ACTIONS: int = 20
DEFAULT_LIBRARY_PATH: Path = Path(__file__).resolve().parent / "lib" / "libspacebench_dock_ffi.so"

_ENCODING_MAP: dict[str, int] = {
    "ticks": ffi.ENCODING_TICKS,
    "ladder16": ffi.ENCODING_LADDER16,
}

_TEACHER_MAP: dict[str, tuple[int, int] | None] = {
    "none": None,
    "classical": (ffi.TEACHER_CLASSICAL, 0),
    "rule4": (ffi.TEACHER_COAST_RULE, 4),
    "oracle": (ffi.TEACHER_BUDGET_ORACLE, 110),
}

_T = TypeVar("_T")


def _assert_disjoint_partitions() -> None:
    partitions = {
        "dev": set(DEV_SEEDS),
        "test": set(TEST_SEEDS),
        "sft_train": set(SFT_TRAIN_SEEDS),
        "rl_train": set(RL_TRAIN_SEEDS),
        "dagger": set(DAGGER_SEEDS),
    }
    names = list(partitions)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = partitions[left] & partitions[right]
            if overlap:
                raise AssertionError(f"seed partitions {left} and {right} overlap: {sorted(overlap)[:5]}")


_assert_disjoint_partitions()


def resolve_library_path(library_path: str | os.PathLike[str] | None = None) -> str:
    """Resolve the shared library path: explicit argument > SPACEBENCH_DOCK_LIB > bundled .so."""
    if library_path is not None:
        return str(library_path)
    env_path = os.environ.get(ffi.LIBRARY_ENV)
    if env_path:
        return env_path
    if DEFAULT_LIBRARY_PATH.is_file():
        return str(DEFAULT_LIBRARY_PATH)
    raise FileNotFoundError(
        f"SpaceBench Dock library not found at {DEFAULT_LIBRARY_PATH} and {ffi.LIBRARY_ENV} is unset."
    )


def encoding_code(encoding: str) -> int:
    """Map an action encoding name ('ticks' or 'ladder16') to its C ABI code."""
    key = encoding.strip().lower()
    if key not in _ENCODING_MAP:
        raise ValueError(f"unknown encoding {encoding!r}; expected one of {sorted(_ENCODING_MAP)}")
    return _ENCODING_MAP[key]


def teacher_code(teacher: str) -> tuple[int, int] | None:
    """Map a teacher name ('none', 'classical', 'rule4', 'oracle', or 'rule:<k>'/'oracle:<pct>')."""
    key = teacher.strip().lower()
    if key in _TEACHER_MAP:
        return _TEACHER_MAP[key]
    if key.startswith("rule:"):
        mult = int(key.split(":", 1)[1])
        if mult < 1:
            raise ValueError(f"coast rule multiplier must be >= 1, got {mult}")
        return (ffi.TEACHER_COAST_RULE, mult)
    if key.startswith("oracle:"):
        pct = int(key.split(":", 1)[1])
        if pct < 100:
            raise ValueError(f"oracle budget percent must be >= 100, got {pct}")
        return (ffi.TEACHER_BUDGET_ORACLE, pct)
    raise ValueError(
        f"unknown teacher {teacher!r}; expected one of {sorted(_TEACHER_MAP)}, 'rule:<k>', or 'oracle:<pct>'"
    )


def _message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message["role"])
    return str(message.role)


def slice_conversation(messages: Sequence[_T], history_turns: int) -> list[_T]:
    """Keep the leading system message (if any) plus the last ``2 * history_turns + 1`` non-system messages.

    Shared by SFT data generation and ``SpacebenchDockEnvironment.observation_view`` so training rows and
    rollout observations contain identical message prefixes. ``history_turns < 0`` keeps full history.
    """
    if not messages:
        return []
    has_system = _message_role(messages[0]) == "system"
    prefix = [messages[0]] if has_system else []
    rest = list(messages[1:] if has_system else messages)
    if history_turns < 0:
        return prefix + rest
    if not rest:
        return prefix
    # Keep K prior (user, assistant) pairs plus the current user turn (or final pair if ending on assistant).
    keep = 2 * history_turns + (2 if _message_role(rest[-1]) == "assistant" else 1)
    if len(rest) <= keep:
        return prefix + rest
    return prefix + rest[-keep:]


def format_invalid_action_feedback(error_message: str, display_text: str) -> str:
    """User message returned after a rejected action: one error line followed by the unchanged display."""
    clean = error_message.strip() or "invalid action"
    return f"error: {clean}\n{display_text}"


def require_non_eval_seeds(seeds: Sequence[int]) -> None:
    """Refuse training data generation on any seed reserved for DEV_SEEDS or TEST_SEEDS."""
    overlap = sorted(EVAL_HOLD_OUT_SEEDS.intersection(seeds))
    if overlap:
        raise ValueError(
            f"refusing to generate training data on held-out eval seed(s): {overlap[:10]}"
        )
