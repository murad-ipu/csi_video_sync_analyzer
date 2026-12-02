"""Tests for presence vs empty room: features, calibration, decisions, API."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import make_demo_session
import player
import presence
import presence_synth
from presence import EMPTY, PRESENT, UNKNOWN, DetectorSettings

SEGMENTS = [(60, 120, "walk"), (120, 200, "still")]
SECONDS = 300.0


@pytest.fixture(scope="module")
def features():
    t, amplitude = presence_synth.make(SEGMENTS, SECONDS)
    return presence.compute_features(t, amplitude)


def states_between(result, start, end):
    inside = (result["t"] > start) & (result["t"] < end)
    return set(result["state"][inside].tolist())


# --- Decisions --------------------------------------------------------------------------

def test_hysteresis_keeps_presence_between_the_thresholds():
    t = np.arange(20) * 0.5
    score = np.array([0] * 4 + [5] * 4 + [3] * 8 + [1] * 4, float)  # 3 is between exit 2 and enter 4
    states = presence.decide(t, score, DetectorSettings(min_on_s=0, min_off_s=0))
    assert states.tolist() == [EMPTY] * 4 + [PRESENT] * 12 + [EMPTY] * 4


def test_a_spike_shorter_than_min_on_is_ignored():
    t = np.arange(40) * 0.5
    score = np.zeros(40)
    score[10:13] = 10  # 1.5 s above the threshold
    states = presence.decide(t, score, DetectorSettings(min_on_s=3))
    assert (states == EMPTY).all()


def test_a_held_change_is_drawn_from_where_it_began():
    t = np.arange(40) * 0.5
    score = np.zeros(40)
    score[10:] = 10
    states = presence.decide(t, score, DetectorSettings(min_on_s=3))
    assert states[:10].tolist() == [EMPTY] * 10 and (states[10:] == PRESENT).all()


def test_a_short_dip_does_not_end_presence():
    t = np.arange(60) * 0.5
    score = np.full(60, 10.0)
    score[20:30] = 0  # 5 s below the exit threshold, shorter than min_off_s
    states = presence.decide(t, score, DetectorSettings(min_off_s=10))
    assert (states == PRESENT).all()


def test_unknown_scores_hold_the_state_and_start_unknown():
    t = np.arange(8) * 0.5
    score = np.array([np.nan, np.nan, 0, 0, np.nan, 0, 0, 0])
    states = presence.decide(t, score, DetectorSettings())
    assert states.tolist() == [UNKNOWN, UNKNOWN, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY]


@pytest.mark.parametrize("raw", [
    {"features": []}, {"features": ["sound"]}, {"enter_threshold": 1, "exit_threshold": 2},
    {"min_on_s": -1}, {"calibration_start_s": 10, "calibration_end_s": 5},
])
def test_bad_settings_are_rejected(raw):
    with pytest.raises(ValueError):
        DetectorSettings.from_dict(raw)


# --- Synthetic room -----------------------------------------------------------------------

def test_empty_walking_and_still_person_are_told_apart(features):
    result = presence.detect(features, DetectorSettings(calibration_start_s=0, calibration_end_s=50))
    # Windows are up to 10 s long, so allow 6 s around each change.
    assert states_between(result, 0, 54) == {EMPTY}
    assert states_between(result, 66, 194) == {PRESENT}
    assert states_between(result, 216, SECONDS) == {EMPTY}
    assert [s["state"] for s in result["segments"]] == ["empty", "presence", "empty"]


def test_each_feature_reacts_where_expected(features):
    result = presence.detect(features, DetectorSettings(calibration_start_s=0, calibration_end_s=50))
    t, z = result["t"], result["z"]

    def median(name, start, end):
        return np.nanmedian(z[name][(t > start) & (t < end)])
    assert median("motion", 70, 110) > 10         # walking: strong movement power
    assert median("breathing", 130, 190) > 5      # still person: breathing band
    assert median("motion", 130, 190) < 4         # ...but little movement power
    for name in presence.FEATURES:
        assert abs(median(name, 220, 290)) < 2    # empty room again: back to the baseline


def test_breathing_alone_detects_the_still_person(features):
    settings = DetectorSettings(calibration_start_s=0, calibration_end_s=50, features=["breathing"])
    result = presence.detect(features, settings)
    assert PRESENT in states_between(result, 130, 190)
    # The first half breath window (5 s) has no breathing value yet.
    assert states_between(result, 6, 50) == {EMPTY}


def test_a_saved_calibration_works_on_another_recording_of_the_same_room(features):
    calibration = presence.calibrate(features, 0, 50)
    calibration = json.loads(json.dumps(calibration))  # as it would come back from a file
    t, amplitude = presence_synth.make([(100, 150, "still")], 200, seed=8)
    other = presence.compute_features(t, amplitude)
    result = presence.detect(other, DetectorSettings(), calibration)
    assert states_between(result, 0, 90) == {EMPTY}
    assert states_between(result, 110, 145) == {PRESENT}


def test_too_short_calibration_is_explained(features):
    with pytest.raises(ValueError, match="usable windows"):
        presence.calibrate(features, 10, 12)


def test_csv_has_one_row_per_window(features):
    result = presence.detect(features, DetectorSettings(calibration_start_s=0, calibration_end_s=50))
    text = io.StringIO()
    presence.write_csv(result, text)
    lines = text.getvalue().strip().splitlines()
    assert lines[0].startswith("t_s,state,score")
    assert len(lines) == result["t"].size + 1
    assert {line.split(",")[1] for line in lines[1:]} == {"empty", "presence"}


# --- API ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("presence") / "s1"
    make_demo_session.make_session(folder, 40.0, 80.0, width=320, height=240)
    return folder, TestClient(player.create_app(player.load_session(folder)))


def test_presence_api_returns_one_state_per_window(client):
    _, app = client
    body = app.get("/api/presence").json()
    assert len(body["t"]) == len(body["state"]) == len(body["score"]) > 0
    assert set(body["state"]) <= {UNKNOWN, EMPTY, PRESENT}
    assert body["calibration"]["start_s"] < body["calibration"]["end_s"]


def test_presence_settings_are_saved_and_used_by_the_csv(client):
    folder, app = client
    settings = {"calibration_start_s": 0, "calibration_end_s": 20, "enter_threshold": 6, "exit_threshold": 3,
                "min_on_s": 2, "min_off_s": 5, "features": ["motion", "profile"]}
    response = app.post("/api/presence", json=settings)
    assert response.status_code == 200, response.text
    assert response.json()["enabled"] == ["motion", "profile"]
    saved = json.loads((folder / "session.json").read_text())
    assert saved["presence"]["enter_threshold"] == 6 and saved["status"] == "synthetic"
    csv_text = app.get("/api/presence.csv").text
    assert csv_text.startswith("t_s,state,score")


@pytest.mark.parametrize("bad", [
    {"features": []}, {"features": ["sound"]}, {"enter_threshold": "x"},
])
def test_presence_api_rejects_bad_settings(client, bad):
    assert client[1].post("/api/presence", json=bad).status_code == 422


def test_presence_api_explains_a_calibration_it_cannot_use_and_keeps_the_old_settings(client):
    folder, app = client
    before = json.loads((folder / "session.json").read_text()).get("presence")
    response = app.post("/api/presence", json={"calibration_start_s": 1, "calibration_end_s": 2})
    assert response.status_code == 400 and "usable windows" in response.json()["detail"]
    assert json.loads((folder / "session.json").read_text()).get("presence") == before
