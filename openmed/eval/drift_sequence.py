"""Deterministic, aggregate-only sequential PSI monitoring.

A one-sided CUSUM is maintained independently for each drift family. A
consecutive-window confirmation requirement keeps an isolated spike from
becoming a sustained drift signal. The existing retrain scorer can consume the
signal directly: confirmation is applied to the score projection, not just to
the verdict flag.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from openmed.eval.drift_monitor import (
    DRIFT_FAMILIES,
    VERDICT_DRIFT,
    VERDICT_STABLE,
    DriftInputError,
    DriftPrivacyError,
    DriftReport,
    DriftTriggerSignal,
    assert_no_raw_text,
)

DRIFT_SEQUENCE_SCHEMA_VERSION = "openmed.drift_sequence.v1"
DRIFT_SEQUENCE_TRIGGER_SCHEMA_VERSION = "openmed.drift_sequence.trigger.v1"

# Restrict opaque IDs further than the aggregate monitor's safe-token syntax:
# a local path is never a valid sequence ID. Callers should use opaque tokens.
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127}\Z")
_POLICY_FIELDS = frozenset(
    {"reference_mean", "slack", "decision_threshold", "minimum_consecutive_windows"}
)
_STATE_FIELDS = frozenset(
    {
        "schema_version",
        "policy",
        "reference_window_id",
        "window_ids",
        "cumulative_sums",
        "consecutive_windows",
        "reset_reason",
    }
)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DriftInputError(f"{name} must be a finite non-negative number")
    try:
        number = float(value)
    except OverflowError:
        raise DriftInputError(f"{name} must be a finite non-negative number") from None
    if not math.isfinite(number) or number < 0:
        raise DriftInputError(f"{name} must be a finite non-negative number")
    return number


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise DriftInputError(f"{name} must be a short opaque identifier")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DriftInputError(f"{name} must be a non-negative integer")
    return value


def _fields(payload: Any, expected: frozenset[str], name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise DriftInputError(f"{name} fields do not match schema")
    return payload


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DriftInputError("duplicate sequence state JSON field")
        result[key] = value
    return result


def _zero_families() -> dict[str, float]:
    return dict.fromkeys(DRIFT_FAMILIES, 0.0)


def _zero_streaks() -> dict[str, int]:
    return dict.fromkeys(DRIFT_FAMILIES, 0)


@dataclass(frozen=True)
class DriftSequencePolicy:
    """Explicit baseline mean, slack and decision threshold in PSI units.

    The same declared policy is applied independently to each family.
    Confirmation requires at least two consecutive positive increments.
    Values are chosen by the caller; they are not calibrated by this module.
    """

    reference_mean: float
    slack: float
    decision_threshold: float
    minimum_consecutive_windows: int = 2

    def __post_init__(self) -> None:
        for name in ("reference_mean", "slack", "decision_threshold"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if self.decision_threshold <= 0:
            raise DriftInputError("decision_threshold must be positive")
        if not math.isfinite(self.reference_mean + self.slack):
            raise DriftInputError("reference_mean plus slack must be finite")
        if (
            _integer(self.minimum_consecutive_windows, "minimum_consecutive_windows")
            < 2
        ):
            raise DriftInputError("minimum_consecutive_windows must be at least two")

    def to_dict(self) -> dict[str, Any]:
        """Return the exact policy as a JSON-ready mapping."""

        return {
            "reference_mean": self.reference_mean,
            "slack": self.slack,
            "decision_threshold": self.decision_threshold,
            "minimum_consecutive_windows": self.minimum_consecutive_windows,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> DriftSequencePolicy:
        """Load a strict serialized policy without silently filling any fields."""

        values = _fields(payload, _POLICY_FIELDS, "sequence policy")
        return cls(**values)


@dataclass(frozen=True)
class DriftSequenceSignal(DriftTriggerSignal):
    """Retrain-compatible, confirmation-filtered cumulative PSI signal."""

    sustained: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the trigger projection with its explicit sustained flag."""

        payload = {**super().to_dict(), "sustained": self.sustained}
        assert_no_raw_text(payload, where="drift sequence trigger")
        return payload


@dataclass(frozen=True)
class DriftSequenceState:
    """Immutable detector state for one explicit reference window.

    The persisted sums retain full floating-point precision for deterministic
    continuation. Observation IDs identify windows only; no underlying samples,
    text, labels or histogram contents are retained.
    """

    policy: DriftSequencePolicy
    reference_window_id: str
    window_ids: tuple[str, ...] = ()
    cumulative_sums: Mapping[str, float] = field(default_factory=_zero_families)
    consecutive_windows: Mapping[str, int] = field(default_factory=_zero_streaks)
    reset_reason: str = "initial"

    def __post_init__(self) -> None:
        if not isinstance(self.policy, DriftSequencePolicy):
            raise DriftInputError("sequence policy is required")
        _identifier(self.reference_window_id, "reference_window_id")
        if self.reset_reason not in ("initial", "rebaseline"):
            raise DriftInputError("invalid sequence reset_reason")
        if not isinstance(self.window_ids, (list, tuple)):
            raise DriftInputError("window_ids must be a sequence")
        windows = tuple(_identifier(value, "window_id") for value in self.window_ids)
        if len(set(windows)) != len(windows) or self.reference_window_id in windows:
            raise DriftInputError("observation window IDs must be unique and distinct")
        families = frozenset(DRIFT_FAMILIES)
        sums = _fields(self.cumulative_sums, families, "cumulative_sums")
        streaks = _fields(self.consecutive_windows, families, "consecutive_windows")
        normalized = {
            name: _number(sums[name], "cumulative_sums") for name in DRIFT_FAMILIES
        }
        counts = {
            name: _integer(streaks[name], "consecutive_windows")
            for name in DRIFT_FAMILIES
        }
        for name in DRIFT_FAMILIES:
            if (
                counts[name] > len(windows)
                or (counts[name] and normalized[name] == 0)
                or (not windows and normalized[name] != 0)
            ):
                raise DriftInputError("inconsistent sequence state")
        object.__setattr__(self, "window_ids", windows)
        object.__setattr__(self, "cumulative_sums", MappingProxyType(normalized))
        object.__setattr__(self, "consecutive_windows", MappingProxyType(counts))

    def to_dict(self) -> dict[str, Any]:
        """Return deterministic aggregate-only state, including replay metadata."""

        payload = {
            "schema_version": DRIFT_SEQUENCE_SCHEMA_VERSION,
            "policy": self.policy.to_dict(),
            "reference_window_id": self.reference_window_id,
            "window_ids": list(self.window_ids),
            "cumulative_sums": dict(self.cumulative_sums),
            "consecutive_windows": dict(self.consecutive_windows),
            "reset_reason": self.reset_reason,
        }
        assert_no_raw_text(payload, where="drift sequence state")
        return payload

    def to_json(self) -> str:
        """Serialize the state deterministically, without non-finite numbers."""

        return json.dumps(
            self.to_dict(), allow_nan=False, sort_keys=True, separators=(",", ":")
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> DriftSequenceState:
        """Load strict aggregate-only state for identical offline continuation."""

        value = _fields(payload, _STATE_FIELDS, "sequence state")
        if value["schema_version"] != DRIFT_SEQUENCE_SCHEMA_VERSION:
            raise DriftInputError("unknown drift sequence schema version")
        try:
            assert_no_raw_text(value, where="drift sequence state")
        except DriftPrivacyError:
            # Invalid input keys can contain arbitrary caller-supplied text;
            # do not reproduce them in this boundary's diagnostics.
            raise DriftPrivacyError("non-aggregate drift sequence state") from None
        return cls(
            policy=DriftSequencePolicy.from_mapping(value["policy"]),
            reference_window_id=value["reference_window_id"],
            window_ids=value["window_ids"],
            cumulative_sums=value["cumulative_sums"],
            consecutive_windows=value["consecutive_windows"],
            reset_reason=value["reset_reason"],
        )

    @classmethod
    def from_json(cls, encoded: str) -> DriftSequenceState:
        """Deserialize state; duplicate JSON keys are rejected."""

        try:
            payload = json.loads(encoded, object_pairs_hook=_unique_json_object)
        except (TypeError, json.JSONDecodeError):
            raise DriftInputError("invalid drift sequence JSON") from None
        return cls.from_mapping(payload)

    def rebaseline(self, reference_window_id: str) -> DriftSequenceState:
        """Explicitly reset all families for a new committed reference window."""

        if reference_window_id == self.reference_window_id:
            raise DriftInputError("rebaseline requires a new reference_window_id")
        return DriftSequenceState(
            policy=self.policy,
            reference_window_id=reference_window_id,
            reset_reason="rebaseline",
        )

    def advance(
        self, report: DriftReport
    ) -> tuple[DriftSequenceState, DriftSequenceSignal]:
        """Consume one existing per-window PSI report in caller-supplied order.

        Duplicate observations and an implicit reference change are refused.
        The retrain scorer receives confirmed cumulative evidence only: a
        single positive increment cannot trigger it even if the PSI is large.
        """

        if not isinstance(report, DriftReport):
            raise DriftInputError("advance requires a DriftReport")
        if report.reference_window_id != self.reference_window_id:
            raise DriftInputError("reference changed without explicit rebaseline")
        window_id = _identifier(report.observation_window_id, "observation_window_id")
        if window_id in self.window_ids or window_id == self.reference_window_id:
            raise DriftInputError("observation window IDs must be unique and distinct")
        generated_at = _identifier(report.generated_at, "generated_at")
        names = tuple(family.family for family in report.families)
        if (
            len(names) != len(DRIFT_FAMILIES)
            or not all(isinstance(name, str) for name in names)
            or set(names) != set(DRIFT_FAMILIES)
        ):
            raise DriftInputError("report must contain each drift family exactly once")

        sums: dict[str, float] = {}
        streaks: dict[str, int] = {}
        for family, value in report.per_family_divergence.items():
            psi = _number(value, "family divergence")
            increment = psi - (self.policy.reference_mean + self.policy.slack)
            total = self.cumulative_sums[family] + increment
            if not math.isfinite(total):
                raise DriftInputError("cumulative drift must be finite")
            sums[family] = max(0.0, total)
            streaks[family] = (
                self.consecutive_windows[family] + 1 if increment > 0 else 0
            )

        next_state = DriftSequenceState(
            policy=self.policy,
            reference_window_id=self.reference_window_id,
            window_ids=(*self.window_ids, window_id),
            cumulative_sums=sums,
            consecutive_windows=streaks,
            reset_reason=self.reset_reason,
        )
        # Retrain scoring reads max_divergence / threshold, not drift_detected.
        # Project only confirmed families so inherited scoring cannot bypass
        # the consecutive-window requirement.
        confirmed = {
            family: sums[family]
            if streaks[family] >= self.policy.minimum_consecutive_windows
            else 0.0
            for family in DRIFT_FAMILIES
        }
        maximum = max(confirmed.values())
        if not math.isfinite(maximum / self.policy.decision_threshold):
            raise DriftInputError("cumulative drift to threshold ratio must be finite")
        dominant = (
            max(confirmed, key=lambda name: (confirmed[name], name))
            if maximum > 0
            else None
        )
        sustained = maximum >= self.policy.decision_threshold
        signal = DriftSequenceSignal(
            schema_version=DRIFT_SEQUENCE_TRIGGER_SCHEMA_VERSION,
            drift_detected=sustained,
            verdict=VERDICT_DRIFT if sustained else VERDICT_STABLE,
            max_divergence=maximum,
            threshold=self.policy.decision_threshold,
            warning_threshold=self.policy.decision_threshold,
            per_family_divergence=MappingProxyType(confirmed),
            dominant_family=dominant,
            # No label-level cumulative evidence was computed. Do not attach
            # the most recent per-window label to a multi-window signal.
            dominant_drifting_label=None,
            reference_window_id=self.reference_window_id,
            observation_window_id=window_id,
            generated_at=generated_at,
            sustained=sustained,
        )
        signal.to_dict()
        return next_state, signal


__all__ = [
    "DRIFT_SEQUENCE_SCHEMA_VERSION",
    "DRIFT_SEQUENCE_TRIGGER_SCHEMA_VERSION",
    "DriftSequencePolicy",
    "DriftSequenceSignal",
    "DriftSequenceState",
]
