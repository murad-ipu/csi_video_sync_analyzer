"""Tests for the player's signal processing, web API, and sync estimate."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import make_demo_session
import player


def test_select_subcarriers_drops_zero_columns_but_keeps_rare_zeros():
    amplitude = np.ones((100, 4))
    amplitude[:, 1] = 0
    amplitude[:5, 2] = 0  # a few zero readings do not make a null subcarrier
    assert player.select_subcarriers(amplitude).tolist() == [0, 2, 3]


def test_normalize_removes_per_packet_scale():
    base = np.array([[10.0, 20.0, 30.0]])
    scaled = np.concatenate((base, base * 2.5))
    normalized = player.normalize_per_frame(scaled)
    assert normalized[0] == pytest.approx(normalized[1])
    assert normalized[0].mean() == pytest.approx(1.0)


def test_normalize_leaves_an_all_zero_frame_at_zero():
    assert player.normalize_per_frame(np.zeros((1, 3))).tolist() == [[0.0, 0.0, 0.0]]


def test_motion_signal_matches_direct_variance():
    rng = np.random.default_rng(1)
    t = np.arange(0, 5, 0.01)
    data = rng.normal(1, 0.2, (t.size, 8))
    result = player.motion_signal(t, data, window_s=0.5)
    i = 200
    mask = (t >= t[i] - 0.25) & (t <= t[i] + 0.25)
    assert result[i] == pytest.approx(data[mask].var(axis=0).mean(), rel=1e-5)


def test_motion_peak_is_not_delayed():
    t = np.arange(0, 10, 0.01)
    data = np.ones((t.size, 4))
    burst = (t > 4.9) & (t < 5.1)
    data[burst] += np.random.default_rng(2).normal(0, 0.5, (burst.sum(), 4))
    result = player.motion_signal(t, data, window_s=0.5)
    # A burst shorter than the window gives a flat top, so use the top's center.
    top = t[result >= 0.9 * result.max()]
    assert (top.min() + top.max()) / 2 == pytest.approx(5.0, abs=0.02)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo") / "s1"
    make_demo_session.make_session(folder, 30.0, 120.0, width=320, height=240)
    return folder, player.load_session(folder)


@pytest.fixture(scope="module")
def client(session):
    return TestClient(player.create_app(session[1]))


def test_meta_drops_null_bins_and_array_sizes_match(client):
    meta = client.get("/api/meta").json()
    assert len(meta["kept_bins"]) == 52 and 32 not in meta["kept_bins"]
    amp = np.frombuffer(client.get("/api/array/amp_norm").content, "<f4")
    assert amp.size == meta["n_csi"] * 52
    assert np.frombuffer(client.get("/api/array/frame_t").content, "<f8").size == meta["n_frames"]
    assert np.frombuffer(client.get("/api/array/chart_motion").content, "<f4").size < meta["n_csi"]


def test_details_arrays_match_csi_npz_exactly(client, session):
    folder, _ = session
    meta = client.get("/api/meta").json()
    stored = np.load(folder / "csi.npz")
    assert meta["n_subcarriers"] == 64
    assert "csi_iq" in meta["detail_arrays"] and "pc_receive_t_ns" in meta["detail_arrays"]
    iq = np.frombuffer(client.get("/api/array/csi_iq").content, "i1").reshape(meta["n_csi"], 128)
    assert (iq == stored["csi_data"]).all()
    # Nanosecond times exceed 2**53, so they must arrive as exact 64-bit integers.
    for name in ("csi_t_ns", "pc_receive_t_ns", "device_ticks_us"):
        values = np.frombuffer(client.get(f"/api/array/{name}").content, "<i8")
        assert (values == stored[name].astype(np.int64)).all()


def test_details_amplitude_and_phase_are_espectre_values_from_python(client, session):
    folder, _ = session
    meta = client.get("/api/meta").json()
    for name in ("csi_amp", "csi_phase", "mean_amplitude"):
        assert name in meta["detail_arrays"]
    iq = np.load(folder / "csi.npz")["csi_data"]
    amplitude = np.frombuffer(client.get("/api/array/csi_amp").content, "<f4").reshape(meta["n_csi"], 64)
    phase = np.frombuffer(client.get("/api/array/csi_phase").content, "<f4").reshape(meta["n_csi"], 64)
    q, i = iq[:, 0::2].astype(np.float32), iq[:, 1::2].astype(np.float32)
    assert np.allclose(amplitude, np.hypot(q, i), atol=1e-5)
    assert np.allclose(phase, np.arctan2(q, i), atol=1e-6)
    mean = np.frombuffer(client.get("/api/array/mean_amplitude").content, "<f4")
    assert np.allclose(mean, amplitude[:, meta["kept_bins"]].mean(axis=1), rtol=1e-5)


def test_espectre_arrays_share_one_time_grid(client):
    meta = client.get("/api/meta").json()
    detectors = meta["espectre"]["detectors"]
    assert set(detectors) == {"lightweight", "high_accuracy"}
    t = np.frombuffer(client.get("/api/array/esp_t").content, "<f8")
    assert t.size == detectors["high_accuracy"]["n_evaluations"] > 0
    for name in detectors:
        assert meta["arrays"][f"esp_{name}_state"] == "u1"
        assert np.frombuffer(client.get(f"/api/array/esp_{name}_score").content, "<f4").size == t.size
        assert np.frombuffer(client.get(f"/api/array/esp_{name}_threshold").content, "<f4").size == t.size
        assert np.frombuffer(client.get(f"/api/array/esp_{name}_state").content, "u1").size == t.size


def test_espectre_panel_setting_is_saved(client, session):
    folder, _ = session
    settings = {"window_s": 2.0, "hop_s": 0.1, "method": "mean", "freq_max_hz": 50,
                "color_auto": True, "color_min": -60, "color_max": 0}
    client.post("/api/player_settings", json={"mode": "time", "espectre_panel": False, "frequency": settings})
    assert json.loads((folder / "session.json").read_text())["player_settings"]["espectre_panel"] is False
    client.post("/api/player_settings", json={"mode": "time", "frequency": settings})
    assert json.loads((folder / "session.json").read_text())["player_settings"]["espectre_panel"] is True


@pytest.mark.parametrize("path", ["/", "/app.js", "/presence.js", "/api/meta"])
def test_the_browser_rechecks_page_files_after_an_update(client, path):
    assert client.get(path).headers["cache-control"] == "no-cache"


def test_the_index_page_offers_every_view(client):
    page = client.get("/").text
    for mode in ("time", "frequency", "details", "presence"):
        assert f'id="mode_{mode}"' in page


def test_presence_arrays_share_one_grid(client):
    meta = client.get("/api/meta").json()
    assert meta["presence"]["breathing_window_s"] == 30.0
    t = np.frombuffer(client.get("/api/array/pres_t").content, "<f8")
    assert t.size > 0 and np.diff(t) == pytest.approx(1.0)
    for name in ("pres_breathing", "pres_breathing_hz", "pres_level"):
        assert np.frombuffer(client.get(f"/api/array/{name}").content, "<f4").size == t.size


def test_presence_baseline_is_saved_compared_and_cleared(client, session):
    folder, _ = session
    settings = {"window_s": 2.0, "hop_s": 0.1, "method": "mean", "freq_max_hz": 5,
                "color_auto": True, "color_min": -60, "color_max": 0}
    assert client.get("/api/presence/baseline").json()["baseline"] is None
    n_points = np.frombuffer(client.get("/api/array/pres_t").content, "<f8").size

    response = client.post("/api/presence/baseline", json={"start_s": 8.0, "end_s": 20.0})
    assert response.status_code == 200
    body = response.json()
    assert body["baseline"] == [8.0, 20.0] and len(body["distance"]) == n_points
    assert body["distance"][0] is None  # no full 10 s window at the start
    assert body["level_floor"] > 0
    saved = json.loads((folder / "session.json").read_text())["player_settings"]
    assert saved["presence"]["baseline"] == [8.0, 20.0]

    # Saving the other settings keeps the baseline, and a reload returns it.
    client.post("/api/player_settings", json={"mode": "presence", "frequency": settings})
    assert json.loads((folder / "session.json").read_text())["player_settings"]["presence"]["baseline"] == [8.0, 20.0]
    assert client.get("/api/presence/baseline").json()["baseline"] == [8.0, 20.0]

    assert client.post("/api/presence/baseline", json={}).json()["baseline"] is None
    client.post("/api/player_settings", json={"mode": "time", "frequency": settings})


@pytest.mark.parametrize("body,status", [
    ({"start_s": 20.0, "end_s": 8.0}, 422),
    ({"start_s": 8.0}, 422),
    ({"start_s": 500.0, "end_s": 530.0}, 400),
])
def test_bad_presence_baselines_are_rejected(client, body, status):
    assert client.post("/api/presence/baseline", json=body).status_code == status


def test_details_mode_and_panel_are_saved(client, session):
    folder, _ = session
    settings = {"window_s": 2.0, "hop_s": 0.1, "method": "motion", "freq_max_hz": 5,
                "color_auto": True, "color_min": -60, "color_max": 0}
    response = client.post("/api/player_settings", json={"mode": "details", "details_panel": True, "frequency": settings})
    assert response.status_code == 200
    saved = json.loads((folder / "session.json").read_text())["player_settings"]
    assert saved["mode"] == "details" and saved["details_panel"] is True
    assert saved["frequency"]["method"] == "motion"
    client.post("/api/player_settings", json={"mode": "time", "frequency": settings})


def test_unknown_array_is_404(client):
    assert client.get("/api/array/secret").status_code == 404


def test_video_supports_range_requests(client):
    response = client.get("/video.mp4", headers={"Range": "bytes=0-99"})
    assert response.status_code == 206
    assert len(response.content) == 100


def test_index_page_and_vendored_chart_library_are_served(client):
    assert "CSI Video Player" in client.get("/").text
    assert client.get("/vendor/uPlot.iife.min.js").status_code == 200


def test_sync_offset_is_saved_and_other_fields_are_kept(client, session):
    folder, _ = session
    assert client.post("/api/sync_offset", json={"sync_offset_ms": -37.5}).status_code == 200
    saved = json.loads((folder / "session.json").read_text())
    assert saved["sync_offset_ms"] == -37.5
    assert saved["status"] == "synthetic"
    assert client.get("/api/meta").json()["sync_offset_ms"] == -37.5
    client.post("/api/sync_offset", json={"sync_offset_ms": 0})


@pytest.mark.parametrize("bad", [99999, "abc", None])
def test_sync_offset_rejects_bad_values(client, bad):
    assert client.post("/api/sync_offset", json={"sync_offset_ms": bad}).status_code == 422


def test_estimate_sync_finds_the_known_offset_from_real_video(session):
    result = player.estimate_sync(session[1])
    assert result["confident"], result
    assert result["offset_ms"] == pytest.approx(120.0, abs=40.0)


def test_unfinished_session_points_to_recover(tmp_path):
    (tmp_path / "csi_stream.bin").write_bytes(b"x")
    with pytest.raises(SystemExit, match="--recover"):
        player.load_session(tmp_path)


def test_presence_decision_is_saved_validated_and_kept_with_the_baseline(client, session):
    folder, _ = session
    empty = client.get("/api/presence/baseline").json()
    assert empty["state"] is None and empty["decision"]["on_ratio"] == 2.0  # defaults without a baseline

    body = client.post("/api/presence/decision", json={"on_ratio": 3.0, "off_ratio": 1.5, "min_on_s": 2.0, "min_off_s": 8.0})
    assert body.status_code == 200 and body.json()["decision"]["on_ratio"] == 3.0
    response = client.post("/api/presence/baseline", json={"start_s": 8.0, "end_s": 20.0}).json()
    n_points = np.frombuffer(client.get("/api/array/pres_t").content, "<f8").size
    assert len(response["state"]) == len(response["score"]) == len(response["driver"]) == n_points
    assert set(response["state"]) <= {0, 1, 2} and response["state"][0] == 0
    assert response["decision"]["min_off_s"] == 8.0  # the baseline kept the decision settings
    assert response["combined"] is None  # a single-board session
    saved = json.loads((folder / "session.json").read_text())["player_settings"]["presence"]
    assert saved["decision"]["off_ratio"] == 1.5 and saved["baseline"] == [8.0, 20.0]

    bad = client.post("/api/presence/decision", json={"on_ratio": 1.5, "off_ratio": 2.0, "min_on_s": 5, "min_off_s": 5})
    assert bad.status_code == 422
    assert client.post("/api/presence/decision", json={"on_ratio": 0.5, "off_ratio": 1, "min_on_s": 5, "min_off_s": 5}).status_code == 422
    client.post("/api/presence/decision", json={"on_ratio": 2.0, "off_ratio": 1.3, "min_on_s": 5.0, "min_off_s": 10.0})
    client.post("/api/presence/baseline", json={})


def test_presence_combines_the_boards_of_one_recording(tmp_path):
    import shutil
    recording = tmp_path / "rec"
    make_demo_session.make_session(recording, 40.0, 0.0, width=160, height=120)
    for name in ("a", "b"):
        (recording / name).mkdir()
        for file_name in ("csi.npz", "csi_meta.json", "session.json"):
            shutil.copy(recording / file_name, recording / name / file_name)
    for file_name in ("csi.npz", "csi_meta.json", "session.json"):
        (recording / file_name).unlink()
    board_a = TestClient(player.create_app(player.load_session(recording / "a")))
    board_b = TestClient(player.create_app(player.load_session(recording / "b")))

    first = board_a.post("/api/presence/baseline", json={"start_s": 8.0, "end_s": 20.0}).json()
    assert first["combined"]["boards"][0]["name"] == "b" and first["combined"]["n_used"] == 0
    assert "no empty baseline" in first["combined"]["boards"][0]["status"]
    assert first["combined"]["state"] == first["state"]  # only this board counts

    board_b.post("/api/presence/baseline", json={"start_s": 8.0, "end_s": 20.0})
    both = board_a.get("/api/presence/baseline").json()
    assert both["combined"]["n_used"] == 1 and both["combined"]["boards"][0]["status"] == "ok"
    assert both["combined"]["state"] == both["state"]  # identical boards agree everywhere
    csv_text = board_a.get("/api/presence/export.csv").text.splitlines()
    assert csv_text[0].endswith(",state,all_boards_state")


def test_presence_export_needs_a_baseline_and_lists_every_point(client):
    assert client.get("/api/presence/export.csv").status_code == 409
    response = client.post("/api/presence/baseline", json={"start_s": 8.0, "end_s": 20.0}).json()
    export = client.get("/api/presence/export.csv")
    assert export.status_code == 200 and "attachment" in export.headers["content-disposition"]
    lines = export.text.strip().splitlines()
    header = lines[0].split(",")
    assert header[:2] == ["csi_t_s", "video_t_s"] and header[-1] == "state"
    assert len(lines) - 1 == len(response["state"])
    names = {0: "unknown", 1: "no_presence", 2: "presence"}
    assert [line.split(",")[-1] for line in lines[1:]] == [names[s] for s in response["state"]]
    client.post("/api/presence/baseline", json={})


def test_one_saved_hold_time_from_an_earlier_version_applies_to_both_directions():
    params = player.decision_params({"on_ratio": 3.0, "min_duration_s": 7.0})
    assert params.on_ratio == 3.0 and params.min_on_s == params.min_off_s == 7.0
    assert player.decision_params(None).min_off_s == 10.0
