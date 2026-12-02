"""Tests for the presence evidence: breathing share, channel shape, motion level, baseline."""

import numpy as np
import pytest

import frequency
from frequency import PresenceParams

FS = 100.0
K = 20
PARAMS = PresenceParams()


def timeline(seconds):
    return np.arange(int(seconds * FS)) / FS


def still_room(t, seed=3):
    """Normalized amplitude of a quiet channel: a fixed shape plus a little noise."""
    rng = np.random.default_rng(seed)
    shape = np.linspace(0.8, 1.2, K)
    return (shape * (1 + 0.003 * rng.standard_normal((t.size, K)))).astype(np.float32)


def breathe(normalized, t, hz, depth=0.01, columns=range(3, 12)):
    normalized[:, list(columns)] *= 1 + depth * np.sin(2 * np.pi * hz * t)[:, None]
    return normalized


def middle(result, t):
    """The evaluation point nearest the middle of the recording."""
    return int(np.argmin(np.abs(result["t"] - t[-1] / 2)))


# --- Breathing share --------------------------------------------------------------------

def test_a_breathing_rhythm_gives_a_large_share_at_its_rate():
    t = timeline(120.0)
    normalized = breathe(still_room(t), t, 0.25)
    result = frequency.breathing_evidence(t, normalized, frequency.presence_times(t, 1.0), PARAMS)
    i = middle({"t": frequency.presence_times(t, 1.0)}, t)
    assert result["share"][i] > 5 * result["flat_share"]
    assert result["peak_hz"][i] == pytest.approx(0.25, abs=result["df_hz"])


def test_noise_alone_stays_near_the_flat_share():
    t = timeline(120.0)
    centers = frequency.presence_times(t, 1.0)
    result = frequency.breathing_evidence(t, still_room(t), centers, PARAMS)
    assert np.nanmedian(result["share"]) < 2.5 * result["flat_share"]


def test_slow_drift_is_removed_before_the_spectrum():
    t = timeline(120.0)
    drifting = still_room(t) * (1 + 0.05 * (t / t[-1]))[:, None].astype(np.float32)
    drifting[:, :10] *= (1 - 0.04 * (t / t[-1]))[:, None]
    centers = frequency.presence_times(t, 1.0)
    result = frequency.breathing_evidence(t, drifting, centers, PARAMS)
    assert np.nanmedian(result["share"]) < 2.5 * result["flat_share"]


def test_the_breathing_window_must_fit_inside_the_recording():
    t = timeline(60.0)
    centers = frequency.presence_times(t, 1.0)
    result = frequency.breathing_evidence(t, breathe(still_room(t), t, 0.25), centers, PARAMS)
    half = PARAMS.breathing_window_s / 2
    assert np.isnan(result["share"][centers < half - 0.01]).all()
    assert np.isnan(result["share"][centers > t[-1] - half + 0.01]).all()
    assert np.isfinite(result["share"][(centers >= half + 1) & (centers <= t[-1] - half - 1)]).all()


def test_a_long_gap_leaves_no_breathing_value_for_windows_covering_it():
    t = timeline(120.0)
    normalized = breathe(still_room(t), t, 0.25)
    keep = (t < 50.0) | (t >= 60.0)  # a 10 s gap is a third of each window covering it
    centers = frequency.presence_times(t[keep], 1.0)
    result = frequency.breathing_evidence(t[keep], normalized[keep], centers, PARAMS)
    assert np.isnan(result["share"][(centers > 52) & (centers < 58)]).all()
    assert np.isfinite(result["share"][(centers > 20) & (centers < 30)]).all()


# --- Channel shape and baseline -----------------------------------------------------------

def test_shape_distance_is_small_on_the_baseline_and_grows_after_a_change():
    t = timeline(120.0)
    normalized = still_room(t)
    normalized[t >= 60.0, :5] *= 1.2  # something now reflects differently on a few subcarriers
    result = frequency.compute_presence(t, normalized, np.full(t.size, 1e-3, np.float32))
    baseline = frequency.presence_baseline(result["t"], result["shape"], result["level"], 20.0, 40.0)
    distance, points = baseline["distance"], result["t"]
    assert np.nanmax(distance[(points >= 20) & (points <= 40)]) < 0.5
    assert np.nanmin(distance[(points >= 70) & (points <= 110)]) > 5.0
    assert np.isnan(distance[points < 4.9]).all()  # no full 10 s window yet


def test_baseline_without_any_full_window_is_rejected():
    t = timeline(30.0)
    result = frequency.compute_presence(t, still_room(t), np.full(t.size, 1e-3, np.float32))
    with pytest.raises(ValueError, match="no complete"):
        frequency.presence_baseline(result["t"], result["shape"], result["level"], 0.0, 2.0)


def test_level_is_the_windowed_median_and_the_floor_its_baseline_percentile():
    t = timeline(60.0)
    motion = np.random.default_rng(4).exponential(1e-3, t.size).astype(np.float32)
    result = frequency.compute_presence(t, still_room(t), motion)
    i = int(np.argmin(np.abs(result["t"] - 30.0)))
    window = (t >= 25.0) & (t <= 35.0)
    assert result["level"][i] == pytest.approx(np.median(motion[window]), rel=1e-6)
    baseline = frequency.presence_baseline(result["t"], result["shape"], result["level"], 10.0, 40.0)
    rows = (result["t"] >= 10.0) & (result["t"] <= 40.0)
    assert baseline["level_floor"] == pytest.approx(np.percentile(result["level"][rows], 95), rel=1e-6)


def test_all_features_share_one_time_grid_in_csi_time():
    t = timeline(45.0) + 7.3
    result = frequency.compute_presence(t, still_room(t), np.full(t.size, 1e-3, np.float32))
    assert result["t"][0] == pytest.approx(8.0)
    assert np.diff(result["t"]) == pytest.approx(1.0)
    for name in ("breathing_share", "breathing_hz", "level"):
        assert result[name].shape == result["t"].shape
    assert result["shape"].shape == (result["t"].size, K)


# --- Decision: calibration, hysteresis, minimum duration, combining boards -----------------

DECISION = frequency.PresenceDecisionParams(on_ratio=2.0, off_ratio=1.3, min_on_s=5.0, min_off_s=5.0)
UNKNOWN, ABSENT, PRESENT = frequency.PRESENCE_UNKNOWN, frequency.PRESENCE_ABSENT, frequency.PRESENCE_PRESENT


def test_states_need_the_minimum_duration_before_changing():
    t = np.arange(40.0)
    score = np.ones(40)
    score[10:13] = 5.0   # 3 s burst: too short
    score[20:30] = 5.0   # 10 s: long enough
    states = frequency.presence_states(t, score, DECISION)
    assert (states[:4] == UNKNOWN).all() and (states[4:20] == ABSENT).all()  # first call also waits 5 s
    assert (states[20:24] == ABSENT).all() and (states[24:30] == PRESENT).all()
    assert (states[30:34] == PRESENT).all() and (states[34:] == ABSENT).all()


def test_on_and_off_have_their_own_hold_times():
    params = frequency.PresenceDecisionParams(on_ratio=2.0, off_ratio=1.3, min_on_s=3.0, min_off_s=10.0)
    t = np.arange(60.0)
    score = np.r_[np.full(10, 1.0), np.full(10, 5.0), np.full(6, 1.0), np.full(4, 5.0), np.full(30, 1.0)]
    states = frequency.presence_states(t, score, params)
    assert (states[:9] == UNKNOWN).all() and states[9] == ABSENT     # the first NO PRESENCE waits 10 s
    assert states[11] == ABSENT and states[12] == PRESENT             # PRESENCE after 3 s
    assert (states[20:30] == PRESENT).all()                            # a 6 s still spell does not end it
    assert (states[30:39] == PRESENT).all() and states[39] == ABSENT   # 10 s below off ends it


def test_hysteresis_keeps_presence_between_the_two_thresholds():
    t = np.arange(30.0)
    score = np.r_[np.full(10, 3.0), np.full(10, 1.6), np.full(10, 1.0)]  # 1.6 is between off and on
    states = frequency.presence_states(t, score, DECISION)
    assert (states[4:24] == PRESENT).all() and (states[24:] == ABSENT).all()
    # The same middle score never switches an empty room on.
    rising = frequency.presence_states(t, np.r_[np.full(10, 1.0), np.full(20, 1.6)], DECISION)
    assert (rising[4:] == ABSENT).all()


def test_points_without_a_score_are_unknown_and_do_not_reset_a_pending_change():
    t = np.arange(20.0)
    score = np.r_[np.full(8, 1.0), 5.0, 5.0, np.nan, 5.0, 5.0, 5.0, np.full(6, 5.0)]
    states = frequency.presence_states(t, score, DECISION)
    assert states[10] == UNKNOWN
    assert states[13] == PRESENT  # 8, 9, (gap), 11, 12, 13: five seconds since 8 counted per step


def test_decision_calibrates_each_feature_on_the_empty_stretch():
    t = timeline(180.0)
    normalized = still_room(t)
    occupied = t >= 90.0
    normalized[occupied] = breathe(normalized[occupied], t[occupied], 0.25, depth=0.01)
    motion = np.random.default_rng(5).exponential(1e-4, t.size).astype(np.float32)
    evidence = frequency.compute_presence(t, normalized, motion)
    result = frequency.presence_decision(evidence["t"], evidence["breathing_share"], evidence["level"],
                                         evidence["shape"], evidence["info"]["flat_share"], 20.0, 50.0, DECISION)
    points = evidence["t"]
    assert result["floors"]["breathing"] >= evidence["info"]["flat_share"]
    assert result["floors"]["shape"] >= DECISION.shape_floor_min
    empty = (points >= 20) & (points <= 70)
    assert (result["state"][empty] == ABSENT).all()
    busy = (points >= 120) & (points <= 160)
    assert (result["state"][busy] == PRESENT).all()
    assert frequency.PRESENCE_FEATURES[np.bincount(result["driver"][busy]).argmax()] == "breathing"


def test_combined_state_is_presence_if_any_board_sees_it():
    own_t = np.arange(10.0)
    own = np.array([UNKNOWN, ABSENT, ABSENT, ABSENT, PRESENT, ABSENT, UNKNOWN, UNKNOWN, ABSENT, ABSENT], np.uint8)
    other_t = own_t + 0.3  # another board's grid, already on this board's time axis
    other = np.array([ABSENT, ABSENT, PRESENT, ABSENT, ABSENT, ABSENT, UNKNOWN, ABSENT, ABSENT, ABSENT], np.uint8)
    combined = frequency.combine_presence(own_t, [(other_t[:9], other[:9])], own)
    assert combined.tolist() == [ABSENT, ABSENT, PRESENT, ABSENT, PRESENT, ABSENT, UNKNOWN, ABSENT, ABSENT, ABSENT]
    # Too far from any point of the other board: that board does not count.
    far = frequency.combine_presence(own_t, [(other_t + 5.0, other)], own)
    assert far[0] == UNKNOWN and far[2] == ABSENT
