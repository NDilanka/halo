"""Shared sliding-window view, seed partitions and option parsing for SpaceBench Dock."""

from __future__ import annotations

import hashlib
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
# Frozen: SFT rows and GRPO prompts are trained on these exact bytes; changing them invalidates any dataset
# and checkpoint built on them.
DEFAULT_SYSTEM_INSTRUCTION: str = (
    "Reply with one valid action line only. Do not include explanations, markdown, or extra text."
)
SYSTEM_INSTRUCTION_SHA256: str = hashlib.sha256(DEFAULT_SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()

# Judge draws are seed blocks above every training and eval partition, so training never reads them.
JUDGE_SEED_BASE: int = 1_000_000
JUDGE_SEED_STRIDE: int = 100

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
    """Resolve the library path (argument > SPACEBENCH_DOCK_LIB > bundled .so); the file must exist."""
    if library_path is not None:
        found = os.fspath(library_path)
    else:
        found = os.environ.get(ffi.LIBRARY_ENV) or os.fspath(DEFAULT_LIBRARY_PATH)
    if not os.path.isfile(found):
        raise FileNotFoundError(
            f"SpaceBench Dock library not found at {found}; pass library_path or set {ffi.LIBRARY_ENV}"
        )
    return found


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


def judge_seed_range(seed: int, count: int = 30) -> range:
    """Return ``count`` consecutive judge seeds for judge draw ``seed``, all at or above JUDGE_SEED_BASE."""
    if seed < 0:
        raise ValueError(f"judge seed must be >= 0, got {seed}")
    if not 1 <= count <= JUDGE_SEED_STRIDE:
        raise ValueError(f"judge seed count must be in [1, {JUDGE_SEED_STRIDE}], got {count}")
    start = JUDGE_SEED_BASE + seed * JUDGE_SEED_STRIDE
    return range(start, start + count)


def require_non_eval_seeds(seeds: Sequence[int]) -> None:
    """Refuse training data generation on any held-out eval seed: DEV, TEST or the judge range."""
    overlap = sorted({s for s in seeds if s in EVAL_HOLD_OUT_SEEDS or s >= JUDGE_SEED_BASE})
    if overlap:
        raise ValueError(
            f"refusing to generate training data on held-out eval seed(s): {overlap[:10]}"
        )


def resolve_system_instruction(spec: str | None) -> str | None:
    """Map a system-instruction option to its text: None, "" or "none" disable it; "concise" selects the default."""
    if spec is None:
        return None
    text = spec.strip()
    if text.lower() in ("", "none"):
        return None
    if text.lower() == "concise":
        return DEFAULT_SYSTEM_INSTRUCTION
    return text


def format_system_prompt(brief: str, instruction: str | None = None) -> str:
    """Append the system instruction to the brief; with no instruction the brief is returned unchanged."""
    text = (instruction or "").strip()
    if not text:
        return brief
    return brief.rstrip("\n") + "\n\n" + text + "\n"


def verify_library_sha256(
    library_path: str | os.PathLike[str],
    build_info_path: str | os.PathLike[str] | None = None,
) -> str:
    """Return the library SHA-256 hex digest; raise ValueError if BUILD_INFO.txt pins a different digest.

    Reads the sibling ``BUILD_INFO.txt`` unless ``build_info_path`` is given; no ``sha256:`` line pins nothing.
    """
    path = Path(library_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    info = Path(build_info_path) if build_info_path is not None else path.with_name("BUILD_INFO.txt")
    if not info.is_file():
        return digest
    for line in info.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() == "sha256":
            expected = value.strip().lower()
            if expected != digest:
                raise ValueError(f"{path} sha256 is {digest}, but {info} pins {expected}")
            break
    return digest
