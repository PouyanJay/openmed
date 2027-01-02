"""Replayable CUSUM over synthetic PSI reports, with real trigger integration."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from openmed.eval.drift_monitor import (
    DRIFT_FAMILIES,
    LABEL_RATE_FAMILY,
    SCRIPT_HISTOGRAM_FAMILY,
    VERDICT_STABLE,
    DriftInputError,
    DriftPrivacyError,
    DriftReport,
    DriftTriggerSignal,
    assert_no_raw_text,
    build_drift_window,
    compute_drift_report,
)
from openmed.eval.drift_sequence import (
    DRIFT_SEQUENCE_TRIGGER_SCHEMA_VERSION,
    DriftSequencePolicy,
    DriftSequenceState,
)
from openmed.eval.retrain_trigger import (
    candidate_signals_from_artifacts,
    score_retrain_candidates,
)

_POLICY = DriftSequencePolicy(reference_mean=0, slack=0.01, decision_threshold=0.08)


def _window(window_id: str, proportion: int, script: int = 50):
    return build_drift_window(
        window_id,
        label_counts={"NAME": proportion, "DATE": 100 - proportion},
        score_histogram=[10] * 10,
        length_histogram={"short": 50, "long": 50},
        script_histogram={"Latin": script, "Han": 100 - script},
    )


def _report(window_id: str, proportion: int, *, script: int = 50) -> DriftReport:
    return compute_drift_report(
        _window("reference", 50),
        _window(window_id, proportion, script),
        generated_at="2027-01-01T01:00:00+00:00",
        local_only=True,
    )


def _queued(signal: DriftTriggerSignal) -> bool:
    candidate = candidate_signals_from_artifacts(
        "synthetic-family", "synthetic-tier", drift_signal=signal
    )
    result = score_retrain_candidates([candidate])
    assert_no_raw_text(result.to_evidence_dict())
    return bool(result.queued)


def test_sustained_shift_detected_below_every_per_window_warning_threshold():
    state = DriftSequenceState(_POLICY, "reference")
    signals = []
    for index in range(3):
        report = _report(f"window-{index}", 60)
        assert report.max_divergence < report.warning_threshold
        assert report.verdict == VERDICT_STABLE
        state, signal = state.advance(report)
        signals.append(signal)
        assert isinstance(signal, DriftTriggerSignal)
        assert signal.schema_version == DRIFT_SEQUENCE_TRIGGER_SCHEMA_VERSION
        assert_no_raw_text(signal.to_dict())
        assert signal.to_dict()["sustained"] == signal.sustained
        assert signal.dominant_drifting_label is None

    assert [signal.sustained for signal in signals] == [False, False, True]
    assert [_queued(signal) for signal in signals] == [False, False, True]
    assert signals[-1].dominant_family == LABEL_RATE_FAMILY
    psi = _report("independent", 60).per_family_divergence[LABEL_RATE_FAMILY]
    assert state.cumulative_sums[LABEL_RATE_FAMILY] == pytest.approx(3 * (psi - 0.01))
    assert all(
        state.cumulative_sums[family] == 0
        for family in DRIFT_FAMILIES
        if family != LABEL_RATE_FAMILY
    )


def test_isolated_noisy_window_does_not_trigger_even_if_it_crosses_threshold():
    state = DriftSequenceState(_POLICY, "reference")
    for index, proportion in enumerate((50, 99, 50, 50)):
        report = _report(f"window-{index}", proportion)
        state, signal = state.advance(report)
        if index == 1:
            assert report.drift_detected
            assert state.cumulative_sums[LABEL_RATE_FAMILY] > _POLICY.decision_threshold
            assert state.consecutive_windows[LABEL_RATE_FAMILY] == 1
        assert not signal.sustained
        assert signal.max_divergence == 0
        assert not _queued(signal)


def test_replay_from_serialized_checkpoint_returns_identical_sums_and_decisions():
    reports = [
        _report("window-0", 60),
        _report("window-1", 60),
        _report("window-2", 60, script=62),
        _report("window-3", 50, script=62),
    ]
    initial = DriftSequenceState(_POLICY, "reference")
    checkpoint, _ = initial.advance(reports[0])
    encoded = checkpoint.to_json()
    assert_no_raw_text(json.loads(encoded))
    restored = DriftSequenceState.from_json(encoded)
    assert restored.to_json() == encoded
    assert initial.window_ids == ()
    for report in reports[1:]:
        checkpoint, original = checkpoint.advance(report)
        restored, replayed = restored.advance(report)
        assert checkpoint.to_json() == restored.to_json()
        assert original.to_dict() == replayed.to_dict()
        assert _queued(original) == _queued(replayed)
    assert restored.window_ids == tuple(
        report.observation_window_id for report in reports
    )
    assert restored.consecutive_windows[LABEL_RATE_FAMILY] == 0
    assert restored.consecutive_windows[SCRIPT_HISTOGRAM_FAMILY] == 2
    assert restored.cumulative_sums[SCRIPT_HISTOGRAM_FAMILY] > 0


def test_rebaseline_is_explicit_and_clears_history_and_accumulators():
    state = DriftSequenceState(_POLICY, "reference")
    observation = _report("window-1", 99)
    state, _ = state.advance(observation)
    with pytest.raises(DriftInputError, match="unique"):
        state.advance(observation)
    with pytest.raises(DriftInputError, match="explicit rebaseline"):
        state.advance(replace(observation, reference_window_id="new-reference"))
    with pytest.raises(DriftInputError, match="new reference_window_id"):
        state.rebaseline("reference")
    rebased = state.rebaseline("new-reference")
    assert rebased.window_ids == ()
    assert rebased.reset_reason == "rebaseline"
    assert not any(rebased.cumulative_sums.values())
    assert not any(rebased.consecutive_windows.values())
    assert rebased.policy == state.policy
    updated, _ = rebased.advance(
        replace(observation, reference_window_id="new-reference")
    )
    assert updated.reset_reason == "rebaseline"
    assert updated.reference_window_id == "new-reference"


@pytest.mark.parametrize(
    "overrides",
    [
        {"reference_mean": True},
        {"reference_mean": -1},
        {"reference_mean": float("nan")},
        {"slack": float("inf")},
        {"slack": "0.1"},
        {"decision_threshold": 0},
        {"decision_threshold": float("inf")},
        {"minimum_consecutive_windows": 1},
        {"minimum_consecutive_windows": True},
        {"minimum_consecutive_windows": 2.0},
        {"reference_mean": 1e308, "slack": 1e308},
    ],
)
def test_policy_refuses_invalid_or_non_finite_values(overrides):
    with pytest.raises(DriftInputError):
        DriftSequencePolicy.from_mapping({**_POLICY.to_dict(), **overrides})


@pytest.mark.parametrize("divergence", [float("nan"), float("inf"), -0.01, True])
def test_rejects_malformed_per_family_psi(divergence):
    state = DriftSequenceState(_POLICY, "reference")
    report = _report("window-1", 60)
    bad_families = (
        replace(report.families[0], divergence=divergence),
        *report.families[1:],
    )
    with pytest.raises(DriftInputError, match="finite"):
        state.advance(replace(report, families=bad_families))


def test_rejects_missing_and_duplicate_families_without_advancing():
    state = DriftSequenceState(_POLICY, "reference")
    report = _report("window-1", 60)
    with pytest.raises(DriftInputError, match="family"):
        state.advance(replace(report, families=report.families[:3]))
    with pytest.raises(DriftInputError, match="family"):
        state.advance(
            replace(report, families=(report.families[0], *report.families[:3]))
        )
    assert state.window_ids == ()


def test_strict_checkpoint_schema_and_phifree_window_ids():
    state = DriftSequenceState(_POLICY, "reference")
    payload = state.to_dict()
    with pytest.raises(DriftInputError, match="fields"):
        DriftSequenceState.from_mapping({**payload, "synthetic_extra": "no"})
    with pytest.raises(DriftInputError, match="duplicate"):
        DriftSequenceState.from_json('{"policy":{},"policy":{}}')
    with pytest.raises(DriftInputError, match="schema"):
        DriftSequenceState.from_mapping({**payload, "schema_version": "unknown"})
    with pytest.raises(DriftPrivacyError):
        DriftSequenceState.from_mapping(
            {**payload, "window_ids": ["synthetic free form note"]}
        )
    with pytest.raises(DriftInputError, match="identifier"):
        state.advance(
            replace(_report("window-1", 60), observation_window_id="/private")
        )
    with pytest.raises(DriftInputError, match="inconsistent"):
        DriftSequenceState.from_mapping(
            {
                **payload,
                "cumulative_sums": {
                    **payload["cumulative_sums"],
                    LABEL_RATE_FAMILY: 0.1,
                },
            }
        )
    with pytest.raises(TypeError):
        state.cumulative_sums[LABEL_RATE_FAMILY] = 0.2


def test_rejects_overflow_in_cumulative_sum_or_trigger_ratio():
    policy = DriftSequencePolicy(0.0, 0.0, 1e-300)
    state = DriftSequenceState(policy, "reference")
    report = _report("first", 60)
    huge_report = replace(
        report,
        families=(replace(report.families[0], divergence=1e308), *report.families[1:]),
    )
    state, _ = state.advance(huge_report)
    with pytest.raises(DriftInputError, match="cumulative drift must be finite"):
        state.advance(replace(huge_report, observation_window_id="second"))
    with pytest.raises(DriftInputError, match="ratio must be finite"):
        state.advance(replace(report, observation_window_id="second"))


def test_explicit_confirmation_and_reference_mean_apply_independently():
    policy = DriftSequencePolicy(
        reference_mean=0.01,
        slack=0.005,
        decision_threshold=0.01,
        minimum_consecutive_windows=3,
    )
    state = DriftSequenceState(policy, "reference")
    for index in range(3):
        report = _report(f"window-{index}", 60)
        psi = report.per_family_divergence[LABEL_RATE_FAMILY]
        state, signal = state.advance(report)
        assert state.cumulative_sums[LABEL_RATE_FAMILY] == pytest.approx(
            (index + 1) * (psi - policy.reference_mean - policy.slack)
        )
        assert signal.sustained is (index == 2)
        assert _queued(signal) is (index == 2)
