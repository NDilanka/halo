"""Halo multi-turn environment for closed-loop 6-DOF spacecraft docking in SpaceBench Dock."""

from __future__ import annotations

import ctypes
import itertools
import logging
import threading
from collections.abc import Sequence
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_SLICES_KEY,
    LAST_TURN_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, engine_view
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

from spacebench_dock import ffi
from spacebench_dock.scoring import OUTCOME_NAMES
from spacebench_dock.window import (
    DEFAULT_HISTORY_TURNS,
    DEFAULT_MAX_INVALID_ACTIONS,
    encoding_code,
    format_invalid_action_feedback,
    format_system_prompt,
    resolve_library_path,
    resolve_system_instruction,
    slice_conversation,
    teacher_code,
)

logger = logging.getLogger(__name__)

ENVIRONMENT_NAME = "spacebench_dock"
DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES = 8


def _hashes_to_dict(hashes: ffi.SbHashes) -> dict[str, str]:
    return {
        "config": f"{hashes.config:016x}",
        "truth": f"{hashes.truth:016x}",
        "display": f"{hashes.display:016x}",
        "command": f"{hashes.command:016x}",
        "outcome": f"{hashes.outcome:016x}",
    }


def _metrics_to_info(metrics: ffi.SbMetrics, hashes: ffi.SbHashes) -> dict[str, Any]:
    holds = [bool(metrics.holds_completed[i]) for i in range(3)]
    return {
        "elapsed_ticks": int(metrics.elapsed_ticks),
        "total_impulse_n_s": float(metrics.total_impulse_n_s),
        "remaining_impulse_n_s": float(metrics.remaining_impulse_n_s),
        "turns_taken": int(metrics.turns_taken),
        "safety_violations": int(metrics.safety_violations),
        "outcome": int(metrics.outcome),
        "holds_completed": holds,
        "strict_success": bool(metrics.strict_success),
        "hashes": _hashes_to_dict(hashes),
    }


class SpacebenchDockEnvironment(EnvironmentBase):
    """Multi-turn closed-loop docking environment backed by ``libspacebench_dock_ffi.so``."""

    DEFAULT_MAX_TURNS: int = 600
    requires_answer: bool = False
    rewrites_history_in_view: bool = True
    SHAPING_COMPONENTS: tuple[str, ...] = ("turn_efficiency",)

    LENGTH_CUTOFF_NUDGE: str = (
        "Your previous reply hit the output token limit. Reply with one valid action line only."
    )
    EMPTY_TURN_NUDGE: str = (
        "Your previous reply was empty. Reply with one valid action line only."
    )

    def __init__(
        self,
        encoding: str = "ladder16",
        history_turns: int = DEFAULT_HISTORY_TURNS,
        max_invalid_actions: int = DEFAULT_MAX_INVALID_ACTIONS,
        teacher: str = "none",
        library_path: str | None = None,
        efficiency_bonus: float = 0.0,
        efficiency_ref_turns: float = 400.0,
        system_instruction: str | None = None,
        max_length_cutoff_recoveries: int | None = DEFAULT_MAX_LENGTH_CUTOFF_RECOVERIES,
        **kwargs: Any,
    ) -> None:
        super().__init__(max_length_cutoff_recoveries=max_length_cutoff_recoveries, **kwargs)
        self.encoding = encoding.strip().lower()
        self._encoding_code = encoding_code(self.encoding)
        if history_turns < -1:
            raise ValueError(f"history_turns must be >= -1, got {history_turns}")
        self.history_turns = int(history_turns)
        if max_invalid_actions < 0:
            raise ValueError(f"max_invalid_actions must be >= 0, got {max_invalid_actions}")
        self.max_invalid_actions = int(max_invalid_actions)
        self.teacher = teacher.strip().lower()
        self._teacher_spec = teacher_code(self.teacher)
        self.library_path = resolve_library_path(library_path)
        if efficiency_bonus < 0.0:
            raise ValueError(f"efficiency_bonus must be >= 0.0, got {efficiency_bonus}")
        if efficiency_ref_turns <= 0.0:
            raise ValueError(f"efficiency_ref_turns must be > 0.0, got {efficiency_ref_turns}")
        self.efficiency_bonus = float(efficiency_bonus)
        self.efficiency_ref_turns = float(efficiency_ref_turns)
        self.system_instruction = resolve_system_instruction(system_instruction)
        self._lib: ctypes.CDLL | None = None
        self._flights: dict[int, ffi.Flight] = {}
        self._flight_ids = itertools.count(1)
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_lock")
        state.pop("_flight_ids")
        state["_lib"] = None
        state["_flights"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lib = None
        self._flights = {}
        self._flight_ids = itertools.count(1)
        self._lock = threading.Lock()

    def verify_backend(self) -> None:
        """Load the shared library once at startup so a missing or incompatible binary fails early."""
        super().verify_backend()
        self._get_lib()

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Return the system brief plus the last ``2 * history_turns + 1`` non-system messages."""
        viewed = engine_view(messages, self.carry_reasoning)
        return slice_conversation(viewed, self.history_turns)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Report strict docking success and flight efficiency metrics alongside base metrics."""
        metrics = super().rollout_metrics(trajectory)
        strict = bool(trajectory.info.get("strict_success", False))
        outcome = int(trajectory.info.get("outcome", 0))
        holds = trajectory.info.get("holds_completed", (False, False, False))
        metrics[SOLVE_RATE_KEY] = 1.0 if strict else 0.0
        metrics["outcome/docked"] = 1.0 if outcome == 1 else 0.0
        metrics["outcome/turns"] = float(trajectory.info.get("turns_taken", 0))
        metrics["outcome/ticks"] = float(trajectory.info.get("elapsed_ticks", 0))
        metrics["outcome/impulse_n_s"] = float(trajectory.info.get("total_impulse_n_s", 0.0))
        metrics["outcome/invalid_actions"] = float(trajectory.info.get("invalid_actions", 0))
        metrics["outcome/violations"] = float(trajectory.info.get("safety_violations", 0))
        metrics["outcome/holds"] = float(sum(1 for h in holds if h))
        metrics["outcome/code"] = float(outcome)
        return metrics

    def close(self) -> None:
        """Close every live simulator handle owned by this environment instance."""
        with self._lock:
            flights = list(self._flights.values())
            self._flights.clear()
        for flight in flights:
            flight.close()
        super().close()

    def _get_lib(self) -> ctypes.CDLL:
        with self._lock:
            if self._lib is None:
                self._lib = ffi.load_library(self.library_path)
            return self._lib

    def _register_flight(self, flight: ffi.Flight) -> int:
        with self._lock:
            flight_id = next(self._flight_ids)
            self._flights[flight_id] = flight
        return flight_id

    def _flight_for(self, trajectory: Trajectory) -> ffi.Flight | None:
        flight_id = trajectory.info.get("_sb_flight_id")
        if flight_id is None:
            return None
        with self._lock:
            return self._flights.get(flight_id)

    def _close_flight(self, trajectory: Trajectory) -> None:
        flight_id = trajectory.info.pop("_sb_flight_id", None)
        if flight_id is None:
            return
        with self._lock:
            flight = self._flights.pop(flight_id, None)
        if flight is not None:
            flight.close()

    def _snapshot_flight(self, trajectory: Trajectory, flight: ffi.Flight) -> dict[str, Any]:
        snap = _metrics_to_info(flight.metrics(), flight.hashes())
        trajectory.info.update(snap)
        return snap

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None:
            self._close_flight(trajectory)

    def _reset_single(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        del prompt
        ctx = dict(context or {})
        if "tier" not in ctx or "seed" not in ctx:
            raise ValueError(
                f"SpacebenchDockEnvironment requires 'tier' and 'seed' in context; got keys {sorted(ctx)}"
            )
        tier = int(ctx["tier"])
        seed = int(ctx["seed"])
        flight = ffi.Flight(
            tier,
            seed,
            teacher=self._teacher_spec is not None,
            lib=self._get_lib(),
        )
        try:
            brief = flight.brief(self._encoding_code)
            display = flight.display()
            snap = _metrics_to_info(flight.metrics(), flight.hashes())
        except Exception:
            flight.close()
            raise

        flight_id = self._register_flight(flight)
        extra_info: dict[str, Any] = {
            "_sb_flight_id": flight_id,
            "tier": tier,
            "seed": seed,
            "encoding": self.encoding,
            "invalid_actions": 0,
            "executed_actions": [],
            "turn_log": [],
            "termination_reason": None,
            EPISODE_SLICES_KEY: {"tier": f"tier{tier}"},
            **snap,
        }
        if self._teacher_spec is not None:
            extra_info["teacher_actions"] = []
        system_prompt = format_system_prompt(brief, self.system_instruction)
        return self._init_trajectory(display, ctx, system_prompt=system_prompt, extra_info=extra_info)

    def _query_teacher(self, flight: ffi.Flight) -> str | None:
        if self._teacher_spec is None:
            return None
        kind, param = self._teacher_spec
        try:
            return flight.teacher_action(kind, param, self._encoding_code)
        except ffi.SpaceBenchError as exc:
            if exc.status in (ffi.SB_ERR_NO_REFERENCE, ffi.SB_ERR_EPISODE_ENDED):
                return None
            raise

    def _record_turn(
        self,
        trajectory: Trajectory,
        raw_text: str,
        *,
        status: str,
        finish_reason: str | None,
        error: ffi.SpaceBenchError | None = None,
    ) -> None:
        """Append one record to ``turn_log``: the raw completion, its status and any engine error."""
        trajectory.info["turn_log"].append(
            {
                "step_index": len(trajectory.info["turn_log"]),
                "raw_text": raw_text,
                "finish_reason": finish_reason,
                "accepted": status == "ok",
                "status": status,
                "error_status": error.status if error is not None else None,
                "error_detail": error.detail if error is not None else None,
                "error_message": error.message if error is not None else None,
            }
        )

    def _finish_recovery(
        self, trajectory: Trajectory, flight: ffi.Flight, outcome: StepOutcome, reason: str
    ) -> StepOutcome:
        """Close the flight and record ``reason`` when a recovery ends the episode; otherwise show the display."""
        if outcome.done:
            trajectory.info["termination_reason"] = reason
            self._snapshot_flight(trajectory, flight)
            self._close_flight(trajectory)
        else:
            trajectory.append_to_last_user("\n" + flight.display())
        return outcome

    def _step_single(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        flight = self._flight_for(trajectory)
        if flight is None:
            raise RuntimeError(
                "the episode has no live flight (the environment was restored mid-episode); reset the episode"
            )

        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY, False))
        finish_reason = ctx.get("finish_reason")
        raw = action if isinstance(action, str) else ""
        if finish_reason in ENGINE_CUT_FINISH_REASONS:
            self._record_turn(trajectory, raw, status="length_cutoff", finish_reason=finish_reason)
            outcome = self._recover_length_cutoff(
                trajectory, in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)), last_turn=last_turn
            )
            return self._finish_recovery(trajectory, flight, outcome, "length_cutoff_limit")

        text = raw.strip()
        if not text:
            self._record_turn(trajectory, raw, status="empty", finish_reason=finish_reason)
            outcome = self._recover_empty_turn(trajectory, last_turn=last_turn)
            return self._finish_recovery(trajectory, flight, outcome, "empty_turn_limit")

        display_before = flight.display() if self._teacher_spec is not None else ""
        teacher_action = self._query_teacher(flight)

        try:
            turn = flight.step(text, encoding=self._encoding_code)
        except ffi.SpaceBenchError as exc:
            if exc.status not in (ffi.SB_ERR_ACTION_PARSE, ffi.SB_ERR_COMMAND):
                raise
            status = "parse_error" if exc.status == ffi.SB_ERR_ACTION_PARSE else "command_error"
            self._record_turn(trajectory, raw, status=status, finish_reason=finish_reason, error=exc)
            invalid_count = int(trajectory.info.get("invalid_actions", 0)) + 1
            trajectory.info["invalid_actions"] = invalid_count
            if self._teacher_spec is not None:
                trajectory.info["teacher_actions"].append(
                    {
                        "turn": int(trajectory.info.get("turns_taken", 0)),
                        "display": display_before,
                        "teacher_action": teacher_action,
                        "executed_action": text,
                        "accepted": False,
                        "error_status": exc.status,
                        "error_detail": exc.detail,
                    }
                )
            if invalid_count > self.max_invalid_actions:
                snap = self._snapshot_flight(trajectory, flight)
                trajectory.info["termination_reason"] = "invalid_action_limit"
                self._close_flight(trajectory)
                return StepOutcome(
                    trajectory=trajectory,
                    reward=0.0,
                    done=True,
                    truncated=False,
                    info={"invalid_action_limit_exceeded": True, **snap},
                )
            trajectory.add_message(Message.user(format_invalid_action_feedback(exc.message, flight.display())))
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

        trajectory.info["executed_actions"].append(text)
        self._record_turn(trajectory, raw, status="ok", finish_reason=finish_reason)
        if self._teacher_spec is not None:
            trajectory.info["teacher_actions"].append(
                {
                    "turn": int(trajectory.info.get("turns_taken", 0)),
                    "display": display_before,
                    "teacher_action": teacher_action,
                    "executed_action": text,
                    "accepted": True,
                }
            )

        if turn.outcome != 0:
            snap = self._snapshot_flight(trajectory, flight)
            trajectory.info[COMPLETED_KEY] = True
            outcome_name = OUTCOME_NAMES.get(int(turn.outcome), f"code_{turn.outcome}")
            trajectory.info["termination_reason"] = f"sim_{outcome_name}"
            self._close_flight(trajectory)
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info=snap)

        trajectory.add_message(Message.user(flight.display()))
        return StepOutcome(
            trajectory=trajectory,
            reward=0.0,
            done=False,
            truncated=False,
            info={"turns_taken": int(trajectory.info.get("turns_taken", 0)) + 1},
        )

    def _grade_episode(
        self, trajectory: Trajectory, context: dict[str, Any] | None = None
    ) -> EpisodeGrade:
        del context
        flight = self._flight_for(trajectory)
        if flight is not None:
            self._snapshot_flight(trajectory, flight)
            self._close_flight(trajectory)
        if trajectory.info.get("termination_reason") is None:
            trajectory.info["termination_reason"] = "truncated_max_turns" if trajectory.truncated else "ended"
        strict = bool(trajectory.info.get("strict_success", False))
        objective = 1.0 if strict else 0.0
        shaping: dict[str, float] = {}
        if self.efficiency_bonus > 0.0 and strict:
            turns = float(trajectory.info.get("turns_taken", 0))
            frac = max(0.0, 1.0 - turns / self.efficiency_ref_turns)
            shaping["turn_efficiency"] = self.efficiency_bonus * frac
        return EpisodeGrade(objective=objective, shaping=shaping)


def register_spacebench_environment(*, override: bool = True) -> None:
    """Register ``spacebench_dock`` in Halo's environment registry."""
    register_environment(
        ENVIRONMENT_NAME,
        lambda env_config: SpacebenchDockEnvironment(**env_config),
        override=override,
    )


register_spacebench_environment(override=True)
