"""Temporal aggregation of worker-level PPE evidence.

The temporal layer never turns a potential violation into a confirmed one. It
only distinguishes an isolated frame-level observation from repeated evidence
over a configurable frame window. Tracking IDs are ByteTrack IDs, not verified
worker identities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.violation.inference import (
    OVERALL_COMPLIANT,
    OVERALL_MISSING_BOTH,
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_UNCERTAIN,
)
from src.video.types import (
    TEMPORAL_FRAME_LEVEL_POTENTIAL,
    TEMPORAL_INSUFFICIENT_EVIDENCE,
    TEMPORAL_NO_CURRENT_POTENTIAL,
    TEMPORAL_PERSISTENT_POTENTIAL,
)

POTENTIAL_OVERALL_STATUSES = (
    OVERALL_MISSING_HELMET,
    OVERALL_MISSING_VEST,
    OVERALL_MISSING_BOTH,
)


@dataclass
class TemporalConfig:
    history_window_frames: int = 15
    reset_after_lost_frames: int = 30
    min_potential_observations: int = 3
    min_potential_ratio: float = 0.60
    clear_confirm_frames: int = 2

    def __post_init__(self) -> None:
        self.history_window_frames = int(self.history_window_frames)
        self.reset_after_lost_frames = int(self.reset_after_lost_frames)
        self.min_potential_observations = int(self.min_potential_observations)
        self.min_potential_ratio = float(self.min_potential_ratio)
        self.clear_confirm_frames = int(self.clear_confirm_frames)
        if self.history_window_frames <= 0:
            raise ValueError("history_window_frames must be positive")
        if self.reset_after_lost_frames <= 0:
            raise ValueError("reset_after_lost_frames must be positive")
        if self.min_potential_observations <= 0:
            raise ValueError("min_potential_observations must be positive")
        if not 0.0 <= self.min_potential_ratio <= 1.0:
            raise ValueError("min_potential_ratio must be between 0 and 1")
        if self.clear_confirm_frames <= 0:
            raise ValueError("clear_confirm_frames must be positive")

    def to_dict(self) -> dict:
        return {
            "history_window_frames": self.history_window_frames,
            "reset_after_lost_frames": self.reset_after_lost_frames,
            "min_potential_observations": self.min_potential_observations,
            "min_potential_ratio": round(float(self.min_potential_ratio), 6),
            "clear_confirm_frames": self.clear_confirm_frames,
        }


@dataclass
class TemporalObservation:
    frame_index: int
    timestamp_seconds: float
    overall_status: str
    helmet_status: str
    vest_status: str
    worker_id: str = ""
    person_confidence: float | None = None

    @property
    def is_potential(self) -> bool:
        return self.overall_status in POTENTIAL_OVERALL_STATUSES

    @property
    def is_compliant(self) -> bool:
        return self.overall_status == OVERALL_COMPLIANT

    @property
    def is_uncertain(self) -> bool:
        return self.overall_status == OVERALL_UNCERTAIN

    def to_dict(self) -> dict:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_seconds": round(float(self.timestamp_seconds), 6),
            "overall_status": self.overall_status,
            "helmet_status": self.helmet_status,
            "vest_status": self.vest_status,
            "worker_id": self.worker_id,
            "person_confidence": (
                round(float(self.person_confidence), 6)
                if self.person_confidence is not None
                else None
            ),
        }


@dataclass
class AlertRecord:
    alert_id: str
    track_id: int
    start_frame: int
    start_time: float
    last_frame: int
    last_time: float
    end_frame: int
    end_time: float
    end_reason: str
    initial_status: str
    potential_types: list[str] = field(default_factory=list)
    worker_ids: list[str] = field(default_factory=list)
    observations: int = 0
    potential_observations: int = 0

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id,
            "track_id": int(self.track_id),
            "start_frame": int(self.start_frame),
            "start_time_seconds": round(float(self.start_time), 6),
            "last_observed_frame": int(self.last_frame),
            "last_observed_time_seconds": round(float(self.last_time), 6),
            "end_frame": int(self.end_frame),
            "end_time_seconds": round(float(self.end_time), 6),
            "end_reason": self.end_reason,
            "initial_frame_status": self.initial_status,
            "potential_types": list(self.potential_types),
            "worker_ids": list(self.worker_ids),
            "observations": int(self.observations),
            "potential_observations": int(self.potential_observations),
            "identity_confirmed": False,
        }


@dataclass
class TemporalAssessment:
    track_id: int | None
    worker_id: str
    temporal_status: str
    reasons: list[str]
    window_frames: int
    window_observations: int
    potential_observations: int
    compliant_observations: int
    uncertain_observations: int
    potential_ratio: float
    alert_active: bool
    alert_started: bool = False
    alert_ended: bool = False
    alert_id: str | None = None
    alert_start_frame: int | None = None
    alert_start_time: float | None = None
    alert_last_frame: int | None = None
    alert_last_time: float | None = None
    alert_end_frame: int | None = None
    alert_end_time: float | None = None
    alert_end_reason: str = ""
    recovery_pending: bool = False
    consecutive_compliant_frames: int = 0
    identity_confirmed: bool = False

    def to_dict(self) -> dict:
        return {
            "track_id": int(self.track_id) if self.track_id is not None else None,
            "worker_id": self.worker_id,
            "identity_confirmed": False,
            "temporal_status": self.temporal_status,
            "reasons": list(self.reasons),
            "window_frames": int(self.window_frames),
            "window_observations": int(self.window_observations),
            "potential_observations": int(self.potential_observations),
            "compliant_observations": int(self.compliant_observations),
            "uncertain_observations": int(self.uncertain_observations),
            "potential_ratio": round(float(self.potential_ratio), 6),
            "alert_active": self.alert_active,
            "alert_started": self.alert_started,
            "alert_ended": self.alert_ended,
            "alert_id": self.alert_id,
            "alert_start_frame": self.alert_start_frame,
            "alert_start_time_seconds": (
                round(float(self.alert_start_time), 6)
                if self.alert_start_time is not None
                else None
            ),
            "alert_last_frame": self.alert_last_frame,
            "alert_last_time_seconds": (
                round(float(self.alert_last_time), 6)
                if self.alert_last_time is not None
                else None
            ),
            "alert_end_frame": self.alert_end_frame,
            "alert_end_time_seconds": (
                round(float(self.alert_end_time), 6)
                if self.alert_end_time is not None
                else None
            ),
            "alert_end_reason": self.alert_end_reason,
            "recovery_pending": self.recovery_pending,
            "consecutive_compliant_frames": int(self.consecutive_compliant_frames),
        }


@dataclass
class TrackTemporalState:
    track_id: int
    history: list[TemporalObservation] = field(default_factory=list)
    last_seen_frame: int = -1
    last_seen_time: float = 0.0
    first_frame: int | None = None
    first_time: float | None = None
    last_frame: int | None = None
    last_time: float | None = None
    total_observations: int = 0
    total_potential: int = 0
    total_compliant: int = 0
    total_uncertain: int = 0
    max_potential_ratio: float = 0.0
    alert_active: bool = False
    alert_id: str | None = None
    alert_start_frame: int | None = None
    alert_start_time: float | None = None
    alert_last_frame: int | None = None
    alert_last_time: float | None = None
    alert_initial_status: str = ""
    alert_potential_types: list[str] = field(default_factory=list)
    alert_worker_ids: list[str] = field(default_factory=list)
    alert_observations: int = 0
    alert_potential_observations: int = 0
    alert_count: int = 0
    alert_ids: list[str] = field(default_factory=list)
    consecutive_compliant: int = 0
    releases_after_loss: int = 0
    last_temporal_status: str = TEMPORAL_NO_CURRENT_POTENTIAL
    last_worker_id: str = ""

    def prune(self, current_frame: int, window_frames: int) -> None:
        cutoff = current_frame - window_frames + 1
        self.history = [
            observation
            for observation in self.history
            if observation.frame_index >= cutoff
        ]

    def reset_after_loss(self) -> None:
        self.history.clear()
        self.last_seen_frame = -1
        self.last_seen_time = 0.0
        self.alert_active = False
        self.alert_id = None
        self.alert_start_frame = None
        self.alert_start_time = None
        self.alert_last_frame = None
        self.alert_last_time = None
        self.alert_initial_status = ""
        self.alert_potential_types.clear()
        self.alert_worker_ids.clear()
        self.alert_observations = 0
        self.alert_potential_observations = 0
        self.consecutive_compliant = 0
        self.releases_after_loss += 1


class TemporalTracker:
    """Maintain bounded per-track evidence history and persistent alerts."""

    def __init__(self, config: TemporalConfig | None = None):
        self.config = config or TemporalConfig()
        self.states: dict[int, TrackTemporalState] = {}
        self.alerts: list[AlertRecord] = []
        self._next_alert_number = 1

    def _state(self, track_id: int) -> TrackTemporalState:
        state = self.states.get(track_id)
        if state is None:
            state = TrackTemporalState(track_id=track_id)
            self.states[track_id] = state
        return state

    def _start_alert(
        self,
        state: TrackTemporalState,
        observation: TemporalObservation,
    ) -> AlertRecord:
        alert_id = f"ALT{self._next_alert_number:04d}"
        self._next_alert_number += 1
        window = list(state.history)
        potential_window = [item for item in window if item.is_potential]
        start_observation = (
            min(potential_window, key=lambda item: item.frame_index)
            if potential_window
            else observation
        )
        contributing = [
            item
            for item in window
            if item.frame_index >= start_observation.frame_index
        ]
        contributing_potential = [
            item for item in contributing if item.is_potential
        ]
        potential_types: list[str] = []
        worker_ids: list[str] = []
        for item in contributing_potential:
            if item.overall_status not in potential_types:
                potential_types.append(item.overall_status)
            if item.worker_id and item.worker_id not in worker_ids:
                worker_ids.append(item.worker_id)
        state.alert_active = True
        state.alert_id = alert_id
        state.alert_start_frame = start_observation.frame_index
        state.alert_start_time = start_observation.timestamp_seconds
        state.alert_last_frame = observation.frame_index
        state.alert_last_time = observation.timestamp_seconds
        state.alert_initial_status = start_observation.overall_status
        state.alert_potential_types = potential_types
        state.alert_worker_ids = worker_ids
        state.alert_observations = len(contributing)
        state.alert_potential_observations = len(contributing_potential)
        state.alert_count += 1
        state.alert_ids.append(alert_id)
        state.consecutive_compliant = 0
        return AlertRecord(
            alert_id=alert_id,
            track_id=state.track_id,
            start_frame=start_observation.frame_index,
            start_time=start_observation.timestamp_seconds,
            last_frame=observation.frame_index,
            last_time=observation.timestamp_seconds,
            end_frame=observation.frame_index,
            end_time=observation.timestamp_seconds,
            end_reason="active",
            initial_status=start_observation.overall_status,
            potential_types=potential_types,
            worker_ids=worker_ids,
            observations=len(contributing),
            potential_observations=len(contributing_potential),
        )

    def _close_alert(
        self,
        state: TrackTemporalState,
        end_frame: int,
        end_time: float,
        reason: str,
    ) -> AlertRecord:
        if not state.alert_active or state.alert_id is None:
            raise RuntimeError("cannot close an inactive temporal alert")
        record = AlertRecord(
            alert_id=state.alert_id,
            track_id=state.track_id,
            start_frame=state.alert_start_frame if state.alert_start_frame is not None else end_frame,
            start_time=state.alert_start_time if state.alert_start_time is not None else end_time,
            last_frame=state.alert_last_frame if state.alert_last_frame is not None else end_frame,
            last_time=state.alert_last_time if state.alert_last_time is not None else end_time,
            end_frame=end_frame,
            end_time=end_time,
            end_reason=reason,
            initial_status=state.alert_initial_status,
            potential_types=list(state.alert_potential_types),
            worker_ids=list(state.alert_worker_ids),
            observations=state.alert_observations,
            potential_observations=state.alert_potential_observations,
        )
        self.alerts.append(record)
        return record

    def update(
        self,
        track_id: int,
        frame_index: int,
        timestamp_seconds: float,
        overall_status: str,
        helmet_status: str,
        vest_status: str,
        worker_id: str = "",
        person_confidence: float | None = None,
    ) -> TemporalAssessment:
        state = self._state(int(track_id))
        if state.last_seen_frame >= 0 and (
            frame_index - state.last_seen_frame
            > self.config.reset_after_lost_frames
        ):
            if state.alert_active:
                self._close_alert(
                    state,
                    state.last_seen_frame,
                    state.last_seen_time,
                    "track_lost",
                )
            state.reset_after_loss()

        state.prune(frame_index, self.config.history_window_frames)
        observation = TemporalObservation(
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            overall_status=overall_status,
            helmet_status=helmet_status,
            vest_status=vest_status,
            worker_id=worker_id,
            person_confidence=person_confidence,
        )
        state.history.append(observation)
        state.last_seen_frame = frame_index
        state.last_seen_time = timestamp_seconds
        if state.first_frame is None:
            state.first_frame = frame_index
            state.first_time = timestamp_seconds
        state.last_frame = frame_index
        state.last_time = timestamp_seconds
        state.last_worker_id = worker_id
        state.total_observations += 1
        if observation.is_potential:
            state.total_potential += 1
        elif observation.is_compliant:
            state.total_compliant += 1
        else:
            state.total_uncertain += 1

        window = state.history
        observation_count = len(window)
        potential_count = sum(1 for item in window if item.is_potential)
        compliant_count = sum(1 for item in window if item.is_compliant)
        uncertain_count = sum(1 for item in window if item.is_uncertain)
        potential_ratio = (
            potential_count / observation_count if observation_count else 0.0
        )
        state.max_potential_ratio = max(state.max_potential_ratio, potential_ratio)

        alert_started = False
        alert_ended = False
        alert_end_frame: int | None = None
        alert_end_time: float | None = None
        alert_end_reason = ""
        recovery_pending = False
        reasons: list[str] = []

        if state.alert_active:
            state.alert_last_frame = frame_index
            state.alert_last_time = timestamp_seconds
            state.alert_observations += 1
            if observation.worker_id and observation.worker_id not in state.alert_worker_ids:
                state.alert_worker_ids.append(observation.worker_id)
            if observation.is_potential:
                if observation.overall_status not in state.alert_potential_types:
                    state.alert_potential_types.append(observation.overall_status)
                state.alert_potential_observations += 1
                state.consecutive_compliant = 0
                temporal_status = TEMPORAL_PERSISTENT_POTENTIAL
                reasons = ["alert_active", "current_potential"]
            elif observation.is_compliant:
                state.consecutive_compliant += 1
                if state.consecutive_compliant >= self.config.clear_confirm_frames:
                    record = self._close_alert(
                        state,
                        frame_index,
                        timestamp_seconds,
                        "recovered",
                    )
                    state.alert_active = False
                    state.history.clear()
                    state.consecutive_compliant = 0
                    temporal_status = TEMPORAL_NO_CURRENT_POTENTIAL
                    alert_ended = True
                    alert_end_frame = record.end_frame
                    alert_end_time = record.end_time
                    alert_end_reason = record.end_reason
                    reasons = ["alert_recovered", "current_compliant"]
                else:
                    temporal_status = TEMPORAL_PERSISTENT_POTENTIAL
                    recovery_pending = True
                    reasons = ["alert_active", "recovery_pending"]
            else:
                state.consecutive_compliant = 0
                temporal_status = TEMPORAL_PERSISTENT_POTENTIAL
                reasons = ["alert_active", "current_uncertain"]
        elif observation.is_potential:
            enough_observations = (
                potential_count >= self.config.min_potential_observations
            )
            enough_ratio = potential_ratio >= self.config.min_potential_ratio
            if enough_observations and enough_ratio:
                self._start_alert(state, observation)
                temporal_status = TEMPORAL_PERSISTENT_POTENTIAL
                alert_started = True
                reasons = ["persistence_threshold_met", "current_potential"]
            else:
                temporal_status = TEMPORAL_FRAME_LEVEL_POTENTIAL
                if not enough_observations:
                    reasons.append("insufficient_potential_observations")
                if not enough_ratio:
                    reasons.append("potential_ratio_below_threshold")
                reasons.append("current_potential")
        elif observation.is_compliant:
            state.consecutive_compliant = 0
            temporal_status = TEMPORAL_NO_CURRENT_POTENTIAL
            reasons = ["current_compliant"]
        else:
            state.consecutive_compliant = 0
            temporal_status = TEMPORAL_INSUFFICIENT_EVIDENCE
            reasons = ["current_uncertain"]

        state.last_temporal_status = temporal_status
        return TemporalAssessment(
            track_id=state.track_id,
            worker_id=worker_id,
            temporal_status=temporal_status,
            reasons=reasons,
            window_frames=self.config.history_window_frames,
            window_observations=observation_count,
            potential_observations=potential_count,
            compliant_observations=compliant_count,
            uncertain_observations=uncertain_count,
            potential_ratio=potential_ratio,
            alert_active=state.alert_active,
            alert_started=alert_started,
            alert_ended=alert_ended,
            alert_id=state.alert_id,
            alert_start_frame=state.alert_start_frame,
            alert_start_time=state.alert_start_time,
            alert_last_frame=state.alert_last_frame,
            alert_last_time=state.alert_last_time,
            alert_end_frame=alert_end_frame,
            alert_end_time=alert_end_time,
            alert_end_reason=alert_end_reason,
            recovery_pending=recovery_pending,
            consecutive_compliant_frames=state.consecutive_compliant,
        )

    def expire(
        self,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[TemporalAssessment]:
        """Reset tracks that have been absent longer than the configured limit."""
        expired: list[TemporalAssessment] = []
        for state in self.states.values():
            if state.last_seen_frame < 0:
                continue
            if (
                frame_index - state.last_seen_frame
                <= self.config.reset_after_lost_frames
            ):
                continue
            alert_ended = False
            alert_end_frame: int | None = None
            alert_end_time: float | None = None
            alert_end_reason = ""
            if state.alert_active:
                record = self._close_alert(
                    state,
                    state.last_seen_frame,
                    state.last_seen_time,
                    "track_lost",
                )
                alert_ended = True
                alert_end_frame = record.end_frame
                alert_end_time = record.end_time
                alert_end_reason = record.end_reason
            temporal_status = state.last_temporal_status
            state.reset_after_loss()
            expired.append(
                TemporalAssessment(
                    track_id=state.track_id,
                    worker_id=state.last_worker_id,
                    temporal_status=temporal_status,
                    reasons=["track_lost_reset"],
                    window_frames=self.config.history_window_frames,
                    window_observations=0,
                    potential_observations=0,
                    compliant_observations=0,
                    uncertain_observations=0,
                    potential_ratio=0.0,
                    alert_active=False,
                    alert_ended=alert_ended,
                    alert_id=None,
                    alert_end_frame=alert_end_frame,
                    alert_end_time=alert_end_time,
                    alert_end_reason=alert_end_reason,
                )
            )
        return expired

    def finalize(self, reason: str = "video_end") -> list[TemporalAssessment]:
        finalized: list[TemporalAssessment] = []
        for state in self.states.values():
            if not state.alert_active:
                continue
            end_frame = (
                state.last_seen_frame if state.last_seen_frame >= 0 else 0
            )
            end_time = (
                state.last_seen_time if state.last_seen_frame >= 0 else 0.0
            )
            record = self._close_alert(state, end_frame, end_time, reason)
            state.alert_active = False
            finalized.append(
                TemporalAssessment(
                    track_id=state.track_id,
                    worker_id=state.last_worker_id,
                    temporal_status=state.last_temporal_status,
                    reasons=[reason],
                    window_frames=self.config.history_window_frames,
                    window_observations=0,
                    potential_observations=0,
                    compliant_observations=0,
                    uncertain_observations=0,
                    potential_ratio=0.0,
                    alert_active=False,
                    alert_ended=True,
                    alert_id=record.alert_id,
                    alert_end_frame=record.end_frame,
                    alert_end_time=record.end_time,
                    alert_end_reason=record.end_reason,
                )
            )
        return finalized

    def track_summaries(self) -> list[dict]:
        summaries: list[dict] = []
        for track_id in sorted(self.states):
            state = self.states[track_id]
            if state.total_observations == 0:
                continue
            summaries.append(
                {
                    "track_id": int(track_id),
                    "first_frame": state.first_frame,
                    "first_time_seconds": (
                        round(float(state.first_time), 6)
                        if state.first_time is not None
                        else None
                    ),
                    "last_frame": state.last_frame,
                    "last_time_seconds": (
                        round(float(state.last_time), 6)
                        if state.last_time is not None
                        else None
                    ),
                    "observations": state.total_observations,
                    "potential_observations": state.total_potential,
                    "compliant_observations": state.total_compliant,
                    "uncertain_observations": state.total_uncertain,
                    "max_window_potential_ratio": round(
                        float(state.max_potential_ratio), 6
                    ),
                    "alert_count": state.alert_count,
                    "alert_ids": list(state.alert_ids),
                    "last_temporal_status": state.last_temporal_status,
                    "last_worker_id": state.last_worker_id,
                    "track_resets_after_loss": state.releases_after_loss,
                    "identity_confirmed": False,
                }
            )
        return summaries

    def alert_dicts(self) -> list[dict]:
        return [alert.to_dict() for alert in self.alerts]

