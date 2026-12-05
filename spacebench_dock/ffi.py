"""Thin ctypes wrapper over the SpaceBench Dock C ABI (library spacebench_dock_ffi).

Importing this module never loads the library.

Only the standard library is used. The file is ASCII. The constants and layouts mirror the C
header in crates/ffi/src/lib.rs.

The library path is the argument to load_library(), else the environment variable
SPACEBENCH_DOCK_LIB. If neither is given, load_library() raises SpaceBenchError.
"""

from __future__ import annotations

import ctypes
import os
import threading

LIBRARY_ENV = "SPACEBENCH_DOCK_LIB"

ABI_VERSION = 1

# Status codes. Exact numbers are frozen in crates/ffi/src/lib.rs.
SB_OK = 0
SB_ERR_BAD_HANDLE = -1
SB_ERR_NULL_POINTER = -2
SB_ERR_BUFFER_TOO_SMALL = -3
SB_ERR_BAD_ARGUMENT = -4
SB_ERR_NOT_UTF8 = -5
SB_ERR_ACTION_PARSE = -6
SB_ERR_COMMAND = -7
SB_ERR_NO_TEACHER = -8
SB_ERR_NO_REFERENCE = -9
SB_ERR_PANIC = -10
SB_ERR_TABLE_FULL = -11
SB_ERR_EPISODE_ENDED = -12

MAX_HANDLES = 65536

FLAG_TEACHER = 1

ENCODING_TICKS = 0
ENCODING_LADDER16 = 1

TEACHER_CLASSICAL = 0
TEACHER_COAST_RULE = 1
TEACHER_BUDGET_ORACLE = 2


class SbHashes(ctypes.Structure):
    """Mirror of the C struct SbHashes: the five canonical hashes, as unsigned 64-bit integers."""

    _fields_ = [
        ("config", ctypes.c_uint64),
        ("truth", ctypes.c_uint64),
        ("display", ctypes.c_uint64),
        ("command", ctypes.c_uint64),
        ("outcome", ctypes.c_uint64),
    ]


class SbMetrics(ctypes.Structure):
    """Mirror of the C struct SbMetrics, read by Flight.metrics()."""

    _fields_ = [
        ("elapsed_ticks", ctypes.c_uint64),
        ("total_impulse_n_s", ctypes.c_double),
        ("remaining_impulse_n_s", ctypes.c_double),
        ("turns_taken", ctypes.c_uint32),
        ("safety_violations", ctypes.c_uint32),
        ("outcome", ctypes.c_int32),
        ("holds_completed", ctypes.c_uint8 * 3),
        ("strict_success", ctypes.c_uint8),
    ]


class SbTurn(ctypes.Structure):
    """Mirror of the C struct SbTurn, written by Flight.step()."""

    _fields_ = [
        ("elapsed_turn_ticks", ctypes.c_uint32),
        ("interrupt", ctypes.c_int32),
        ("interrupt_arg", ctypes.c_int32),
        ("outcome", ctypes.c_int32),
        ("detail", ctypes.c_int32),
    ]


class SpaceBenchError(Exception):
    """A non-OK status from the library.

    The attribute status is the SB_ERR_* code. For SB_ERR_ACTION_PARSE and SB_ERR_COMMAND, the
    attribute detail is the SbTurn.detail number described in crates/ffi/src/lib.rs. Otherwise
    detail is None. The attribute message is the text of sb_status_text, or "" if none was read.
    """

    def __init__(self, status: int, detail: int | None = None, message: str = "") -> None:
        super().__init__(status, detail, message)
        self.status = status
        self.detail = detail
        self.message = message


# Prototypes that load_library() applies to the loaded library: (name, argtypes, restype).
PROTOTYPES = (
    ("sb_abi_version", (), ctypes.c_uint32),
    (
        "sb_new",
        (ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
         ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int32,
    ),
    ("sb_free", (ctypes.c_uint64,), ctypes.c_int32),
    ("sb_clone", (ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)), ctypes.c_int32),
    (
        "sb_brief_text",
        (ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.POINTER(ctypes.c_size_t)),
        ctypes.c_int32,
    ),
    (
        "sb_display_text",
        (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)),
        ctypes.c_int32,
    ),
    (
        "sb_step_text",
        (ctypes.c_uint64, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t,
         ctypes.POINTER(SbTurn)),
        ctypes.c_int32,
    ),
    ("sb_metrics", (ctypes.c_uint64, ctypes.POINTER(SbMetrics)), ctypes.c_int32),
    ("sb_hashes", (ctypes.c_uint64, ctypes.POINTER(SbHashes)), ctypes.c_int32),
    (
        "sb_teacher_action_text",
        (ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
         ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)),
        ctypes.c_int32,
    ),
    (
        "sb_status_text",
        (ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.POINTER(ctypes.c_size_t)),
        ctypes.c_int32,
    ),
)


def load_library(path: str | None = None) -> ctypes.CDLL:
    """Loads the shared library, checks ABI_VERSION, and applies PROTOTYPES.

    Raises SpaceBenchError if no path is given and SPACEBENCH_DOCK_LIB is unset, or if the
    library reports a different ABI version.
    """
    if path is None:
        path = os.environ.get(LIBRARY_ENV)
    if not path:
        raise SpaceBenchError(
            SB_ERR_BAD_ARGUMENT, None, f"no library path given and {LIBRARY_ENV} is unset"
        )
    lib = ctypes.CDLL(path)
    for name, argtypes, restype in PROTOTYPES:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    version = lib.sb_abi_version()
    if version != ABI_VERSION:
        raise SpaceBenchError(
            SB_ERR_BAD_ARGUMENT,
            None,
            f"library reports ABI version {version}, this wrapper needs {ABI_VERSION}",
        )
    return lib


_DEFAULT_LIBRARY: ctypes.CDLL | None = None
_DEFAULT_LOCK = threading.Lock()


def _u(value: int, bits: int, name: str) -> int:
    """Returns value if it fits an unsigned integer of the given width, else raises BAD_ARGUMENT.

    ctypes would silently wrap an out-of-range integer, so the range is checked here.
    """
    if not 0 <= value < (1 << bits):
        raise SpaceBenchError(
            SB_ERR_BAD_ARGUMENT, None, f"{name} must be from 0 to {(1 << bits) - 1}"
        )
    return value


def _default_library() -> ctypes.CDLL:
    """Returns the library that Flight uses when it is given no lib, loading it once."""
    global _DEFAULT_LIBRARY
    with _DEFAULT_LOCK:
        if _DEFAULT_LIBRARY is None:
            _DEFAULT_LIBRARY = load_library()
        return _DEFAULT_LIBRARY


def _fetch(lib: ctypes.CDLL, name: str, *args: int) -> tuple[int, str | None]:
    """Calls one text export, growing the buffer to the length it reports if needed.

    Returns (status, text). The text is None when the status is not SB_OK.
    """
    fn = getattr(lib, name)
    needed = ctypes.c_size_t(0)
    buf = None
    cap = 0
    for _ in range(4):
        status = fn(*args, buf, cap, ctypes.byref(needed))
        if status == SB_OK:
            if needed.value == 0:
                return SB_OK, ""
            return SB_OK, buf.raw[: needed.value].decode("utf-8")
        if status != SB_ERR_BUFFER_TOO_SMALL:
            return status, None
        cap = needed.value
        buf = ctypes.create_string_buffer(cap)
    return SB_ERR_BUFFER_TOO_SMALL, None


def _error(lib: ctypes.CDLL, status: int, detail: int | None = None) -> SpaceBenchError:
    """Builds the SpaceBenchError for a non-OK status, with the library's text for it."""
    kept = detail if status in (SB_ERR_ACTION_PARSE, SB_ERR_COMMAND) else None
    _, message = _fetch(lib, "sb_status_text", status, kept or 0)
    return SpaceBenchError(status, kept, message or "")


def _check(lib: ctypes.CDLL, status: int) -> None:
    """Raises SpaceBenchError unless status is SB_OK."""
    if status != SB_OK:
        raise _error(lib, status)


def _text(lib: ctypes.CDLL, name: str, *args: int) -> str:
    """Returns the text from a text export, or raises SpaceBenchError."""
    status, text = _fetch(lib, name, *args)
    if status != SB_OK or text is None:
        raise _error(lib, status)
    return text


class Flight:
    """One live episode in the shared library, owned through its handle.

    Use one thread at a time per Flight. Different Flight objects may be used from different
    threads. close() frees the handle, and a second close() does nothing.
    """

    def __init__(
        self,
        tier: int,
        seed: int,
        *,
        teacher: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> None:
        """Creates the episode for tier 1 to 6 and seed. teacher=True sets FLAG_TEACHER.

        Raises SpaceBenchError on a non-OK status.
        """
        self._lib = lib if lib is not None else _default_library()
        self._handle = 0
        handle = ctypes.c_uint64(0)
        flags = FLAG_TEACHER if teacher else 0
        status = self._lib.sb_new(
            _u(tier, 32, "tier"), _u(seed, 64, "seed"), flags, ctypes.byref(handle)
        )
        _check(self._lib, status)
        self._handle = handle.value

    def brief(self, encoding: int = ENCODING_TICKS) -> str:
        """Returns the brief text, with the action grammar in the given encoding."""
        return _text(self._lib, "sb_brief_text", self._handle, _u(encoding, 32, "encoding"))

    def display(self) -> str:
        """Returns the current display text, the text of Episode::observe."""
        return _text(self._lib, "sb_display_text", self._handle)

    def step(self, action: str, encoding: int = ENCODING_TICKS) -> SbTurn:
        """Steps the episode with one action line and returns the turn.

        The action is encoded as UTF-8. A rejected action raises SpaceBenchError with status
        SB_ERR_ACTION_PARSE or SB_ERR_COMMAND and the detail number. A rejected action advances
        nothing.
        """
        _u(encoding, 32, "encoding")
        try:
            raw = action.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise SpaceBenchError(SB_ERR_NOT_UTF8, None, "action is not UTF-8 text") from exc
        turn = SbTurn()
        status = self._lib.sb_step_text(
            self._handle, encoding, raw, len(raw), ctypes.byref(turn)
        )
        if status != SB_OK:
            raise _error(self._lib, status, turn.detail)
        return turn

    def metrics(self) -> SbMetrics:
        """Returns the metrics of the episode so far."""
        out = SbMetrics()
        _check(self._lib, self._lib.sb_metrics(self._handle, ctypes.byref(out)))
        return out

    def hashes(self) -> SbHashes:
        """Returns the five canonical hashes of the episode so far."""
        out = SbHashes()
        _check(self._lib, self._lib.sb_hashes(self._handle, ctypes.byref(out)))
        return out

    def teacher_action(
        self,
        teacher: int,
        param: int = 0,
        encoding: int = ENCODING_TICKS,
    ) -> str:
        """Returns the action text of the teacher's command for the current turn.

        teacher is one of TEACHER_CLASSICAL, TEACHER_COAST_RULE or TEACHER_BUDGET_ORACLE, and param
        is as described in crates/ffi/src/lib.rs. Requires teacher=True in the constructor. After
        the terminal outcome it raises SpaceBenchError with status SB_ERR_EPISODE_ENDED.
        """
        return _text(
            self._lib,
            "sb_teacher_action_text",
            self._handle,
            _u(teacher, 32, "teacher"),
            _u(param, 32, "param"),
            _u(encoding, 32, "encoding"),
        )

    def clone(self) -> Flight:
        """Returns a new, independent Flight with the same state."""
        out = ctypes.c_uint64(0)
        _check(self._lib, self._lib.sb_clone(self._handle, ctypes.byref(out)))
        twin = type(self).__new__(type(self))
        twin._lib = self._lib
        twin._handle = out.value
        return twin

    def close(self) -> None:
        """Frees the handle. Calling it again does nothing."""
        handle, self._handle = self._handle, 0
        if handle != 0:
            _check(self._lib, self._lib.sb_free(handle))
