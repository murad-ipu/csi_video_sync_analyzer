"""Presence vs empty room, one decision per sliding window.

    python presence.py sessions/<folder>                         # calibrate on the first 30 s
    python presence.py sessions/<folder> --calibrate 0 60        # empty room from 0 s to 60 s
    python presence.py sessions/<folder> --save-calibration room.json
    python presence.py sessions/<other> --calibration room.json  # reuse an empty-room baseline

The steps, in order:

1. Features per window (computed once, they do not depend on the thresholds):
   - motion: power of the normalized amplitude between 0.5 and 10 Hz in a 2 s
     window, averaged over subcarriers. Walking or moving a limb raises it.
   - breathing: power between 0.1 and 0.5 Hz of the strongest shared pattern
     across subcarriers (PCA 1) in a 10 s window. A still or sleeping person
     moves the chest a few millimetres every 3 to 6 s, which shows up here.
   - profile: how far the window's mean amplitude across subcarriers is from
     the empty room's. A body changes the multipath even when it does not move.
   All three are in dB.
2. Calibration: on a stretch of empty room, the median and spread of each
   feature are measured. Each window then gets a z score per feature: how many
   spreads it sits above the empty-room median. The presence score is the
   largest z of the enabled features.
3. Decision: hysteresis (enter above enter_threshold, leave below
   exit_threshold) and minimum durations (min_on_s, min_off_s), so one noisy
   window cannot flip the state.

All window times are in CSI session seconds, without the sync offset, like the
frequency view. This module has no file access apart from the CLI at the end.
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

import frequency

FEATURES = ("motion", "breathing", "profile")
UNKNOWN, EMPTY, PRESENT = -1, 0, 1
STATE_NAMES = {UNKNOWN: "unknown", EMPTY: "empty", PRESENT: "presence"}
MIN_CALIBRATION_WINDOWS = 10
MIN_SPREAD_DB = 0.5          # a perfectly steady calibration must not make every tiny change huge
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class FeatureParams:
    window_s: float = 2.0            # motion and profile window
    hop_s: float = 0.5               # time between decisions
    breath_window_s: float = 10.0    # long enough for a few breaths
    motion_band: tuple = (0.4, 10.0)     # a bin on the lower edge is excluded, so this starts at 0.5 Hz for 2 s
    breathing_band: tuple = (0.1, 0.5)
    fs_hz: float = frequency.SAMPLE_RATE_HZ


@dataclass
class DetectorSettings:
    calibration_start_s: float | None = None   # None: the start of the recording
    calibration_end_s: float | None = None     # None: 30 s after calibration_start_s
    enter_threshold: float = 4.0     # score needed to switch to presence
    exit_threshold: float = 2.0      # score below which presence can end
    min_on_s: float = 3.0            # presence must hold this long before it counts
    min_off_s: float = 10.0          # emptiness must hold this long before it counts
    features: list = field(default_factory=lambda: list(FEATURES))

    @classmethod
    def from_dict(cls, raw: dict | None) -> "DetectorSettings":
        known = {f.name for f in fields(cls)}
        settings = cls(**{key: value for key, value in (raw or {}).items() if key in known})
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.features or any(name not in FEATURES for name in self.features):
            raise ValueError(f"features must be a non-empty subset of {FEATURES}")
        if self.exit_threshold > self.enter_threshold:
            raise ValueError("exit_threshold must not be above enter_threshold")
        if self.min_on_s < 0 or self.min_off_s < 0:
            raise ValueError("min_on_s and min_off_s must not be negative")
        if (self.calibration_start_s is not None and self.calibration_end_s is not None
                and self.calibration_end_s <= self.calibration_start_s):
            raise ValueError("calibration_end_s must be after calibration_start_s")

    def calibration_range(self, t: np.ndarray) -> tuple:
        start = self.calibration_start_s if self.calibration_start_s is not None else (float(t[0]) if t.size else 0.0)
        end = self.calibration_end_s if self.calibration_end_s is not None else start + 30.0
        return float(start), float(end)


# --- Features ---------------------------------------------------------------------------

def _align(target_t: np.ndarray, source_t: np.ndarray, values: np.ndarray, hop_s: float) -> np.ndarray:
    """values at the source time nearest each target time, NaN where none is within half a hop."""
    out = np.full(target_t.size, np.nan, np.float64)
    if source_t.size == 0 or target_t.size == 0:
        return out
    index = np.searchsorted(source_t, target_t).clip(1, source_t.size - 1)
    index = np.where(np.abs(source_t[index - 1] - target_t) <= np.abs(source_t[index] - target_t), index - 1, index)
    close = np.abs(source_t[index] - target_t) <= hop_s / 2 + frequency.FLOAT_TOLERANCE
    out[close] = values[index[close]]
    return out


def compute_features(t_s: np.ndarray, amplitude: np.ndarray, params: FeatureParams = FeatureParams()) -> dict:
    """Per-window features. amplitude is raw (frames, subcarriers); null bins are dropped here.

    Returns t (window centers), motion_db, breathing_db (NaN where the window
    is skipped or too close to an end) and profiles (windows, subcarriers),
    the mean normalized amplitude of each window, NaN for a skipped window.
    """
    short = frequency.FrequencyParams(window_s=params.window_s, hop_s=params.hop_s, method="mean",
                                      fs_hz=params.fs_hz, bands=(("motion", *params.motion_band),))
    long = frequency.FrequencyParams(window_s=params.breath_window_s, hop_s=params.hop_s, method="pca1",
                                     fs_hz=params.fs_hz, bands=(("breathing", *params.breathing_band),))
    motion = frequency.compute_spectra(t_s, amplitude, short)
    breathing = frequency.compute_spectra(t_s, amplitude, long)
    t = motion["t"]
    hop = motion["info"]["hop_s"]

    # Profiles on the same grid and windows as the motion feature.
    grid, normalized, missing = frequency.prepare_grid(t_s, amplitude, short)
    n = max(2, int(round(params.window_s * params.fs_hz)))
    step = max(1, int(round(params.hop_s * params.fs_hz)))
    starts = np.arange(0, max(0, grid.size - n + 1), step)
    profiles = np.full((starts.size, normalized.shape[1]), np.nan)
    skipped = np.isnan(motion["band_power"][:, 0])
    if starts.size:
        sums = np.concatenate((np.zeros((1, normalized.shape[1])), np.cumsum(normalized * ~missing[:, None], axis=0)))
        counts = np.concatenate(([0], np.cumsum(~missing)))
        valid = counts[starts + n] - counts[starts]
        profiles = (sums[starts + n] - sums[starts]) / np.maximum(valid, 1)[:, None]
        profiles[skipped | (valid == 0)] = np.nan

    return {
        "t": t,
        "motion_db": motion["band_power"][:, 0].astype(np.float64),
        "breathing_db": _align(t, breathing["t"], breathing["band_power"][:, 0].astype(np.float64), hop),
        "profiles": profiles,
        "params": asdict(params),
    }


# --- Calibration and scoring ---------------------------------------------------------------

def _profile_distance_db(profiles: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RMS difference from the reference profile, in dB (20 log10)."""
    rms = np.sqrt(np.mean((profiles - reference) ** 2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-9))


def _robust_stats(values: np.ndarray) -> tuple:
    values = values[np.isfinite(values)]
    median = float(np.median(values))
    spread = max(MIN_SPREAD_DB, float(np.median(np.abs(values - median))) * MAD_TO_SIGMA)
    return median, spread


def calibrate(features: dict, start_s: float, end_s: float) -> dict:
    """Empty-room statistics from the windows centered inside [start_s, end_s]."""
    t = features["t"]
    inside = (t >= start_s) & (t <= end_s)
    usable = inside & np.isfinite(features["motion_db"])
    if usable.sum() < MIN_CALIBRATION_WINDOWS:
        raise ValueError(
            f"Calibration {start_s:.1f}-{end_s:.1f} s holds {int(usable.sum())} usable windows; "
            f"at least {MIN_CALIBRATION_WINDOWS} are needed. Pick a longer empty stretch."
        )
    reference = np.nanmedian(features["profiles"][usable], axis=0)
    stats = {
        "motion": _robust_stats(features["motion_db"][usable]),
        "profile": _robust_stats(_profile_distance_db(features["profiles"][usable], reference)),
    }
    breathing = features["breathing_db"][usable]
    # The first and last half breath window have no breathing value, so a short
    # calibration at the very start can lack it. The feature is then left out.
    if np.isfinite(breathing).sum() >= MIN_CALIBRATION_WINDOWS:
        stats["breathing"] = _robust_stats(breathing)
    return {
        "start_s": float(start_s), "end_s": float(end_s), "n_windows": int(usable.sum()),
        "median_db": {name: value[0] for name, value in stats.items()},
        "spread_db": {name: value[1] for name, value in stats.items()},
        "reference_profile": reference.tolist(),
        "feature_params": features["params"],
    }


def z_scores(features: dict, calibration: dict) -> dict:
    """Per-feature z score: (value - empty median) / empty spread. NaN where unknown."""
    values = {
        "motion": features["motion_db"],
        "breathing": features["breathing_db"],
        "profile": _profile_distance_db(features["profiles"], np.asarray(calibration["reference_profile"])),
    }
    out = {}
    for name in FEATURES:
        if name in calibration["median_db"]:
            out[name] = (values[name] - calibration["median_db"][name]) / calibration["spread_db"][name]
        else:
            out[name] = np.full(features["t"].size, np.nan)
    out["values_db"] = values
    return out


def presence_score(z: dict, enabled: list) -> np.ndarray:
    """Largest z of the enabled features; NaN when none of them is known."""
    stack = np.vstack([z[name] for name in enabled])
    score = np.full(stack.shape[1], np.nan)
    known = np.isfinite(stack).any(axis=0)
    score[known] = np.nanmax(stack[:, known], axis=0)
    return score


def decide(t: np.ndarray, score: np.ndarray, settings: DetectorSettings) -> np.ndarray:
    """States per window with hysteresis and minimum durations. NaN scores hold the state.

    A change counts only when the new state holds for min_on_s (to presence) or
    min_off_s (to empty). Because the whole recording is known, the change is
    then drawn from the moment it began. A live detector would report it
    min_on_s or min_off_s later.
    """
    states = np.full(t.size, UNKNOWN, np.int8)
    current, pending_from = UNKNOWN, None
    for i in range(t.size):
        s = score[i]
        if not np.isfinite(s):
            states[i] = current
            continue
        if current == UNKNOWN:
            current = PRESENT if s >= settings.enter_threshold else EMPTY
            states[i] = current
            continue
        if current == EMPTY:
            target = PRESENT if s >= settings.enter_threshold else EMPTY
        else:
            target = EMPTY if s < settings.exit_threshold else PRESENT
        if target == current:
            pending_from = None
        else:
            if pending_from is None:
                pending_from = i
            hold = settings.min_on_s if target == PRESENT else settings.min_off_s
            if t[i] - t[pending_from] >= hold - frequency.FLOAT_TOLERANCE:
                states[pending_from:i] = target
                current, pending_from = target, None
        states[i] = current
    return states


def segments(t: np.ndarray, states: np.ndarray) -> list:
    """Runs of one state: [{state, start_s, end_s}] with times at window centers."""
    out = []
    for i in range(t.size):
        if out and out[-1]["state"] == STATE_NAMES[int(states[i])]:
            out[-1]["end_s"] = float(t[i])
        else:
            out.append({"state": STATE_NAMES[int(states[i])], "start_s": float(t[i]), "end_s": float(t[i])})
    return out


def detect(features: dict, settings: DetectorSettings, calibration: dict | None = None) -> dict:
    """Score and decide every window. Calibrates from settings unless calibration is given."""
    settings.validate()
    t = features["t"]
    if calibration is None:
        calibration = calibrate(features, *settings.calibration_range(t))
    z = z_scores(features, calibration)
    enabled = [name for name in settings.features if name in calibration["median_db"]]
    if not enabled:
        raise ValueError("None of the enabled features could be calibrated; enable motion or profile.")
    score = presence_score(z, enabled)
    states = decide(t, score, settings)
    return {
        "t": t, "score": score, "state": states, "z": {name: z[name] for name in FEATURES},
        "values_db": z["values_db"], "calibration": calibration, "enabled": enabled,
        "segments": segments(t, states), "settings": asdict(settings),
    }


def to_json(result: dict) -> dict:
    """The result as plain JSON: NaN becomes None."""
    def clean(values):
        return [None if not np.isfinite(v) else round(float(v), 4) for v in values]
    calibration = {key: value for key, value in result["calibration"].items() if key != "reference_profile"}
    return {
        "t": [round(float(v), 4) for v in result["t"]],
        "score": clean(result["score"]),
        "state": [int(v) for v in result["state"]],
        "z": {name: clean(values) for name, values in result["z"].items()},
        "enabled": result["enabled"],
        "segments": result["segments"],
        "settings": result["settings"],
        "calibration": calibration,
        "thresholds": {"enter": result["settings"]["enter_threshold"], "exit": result["settings"]["exit_threshold"]},
    }


def write_csv(result: dict, file) -> None:
    writer = csv.writer(file)
    writer.writerow(["t_s", "state", "score", "motion_db", "breathing_db", "profile_db", "z_motion", "z_breathing", "z_profile"])

    def text(value):
        return "" if not np.isfinite(value) else f"{value:.4f}"
    for i, t in enumerate(result["t"]):
        values = [result["values_db"][name][i] for name in FEATURES] + [result["z"][name][i] for name in FEATURES]
        writer.writerow([f"{t:.3f}", STATE_NAMES[int(result["state"][i])], text(result["score"][i]), *map(text, values)])


# --- CLI ----------------------------------------------------------------------------------

def main() -> None:
    import player  # deferred: player imports the web stack and the ESPectre clone
    from record import read_json, write_json_atomic

    parser = argparse.ArgumentParser(description="Label each window of a session as presence or empty room.")
    parser.add_argument("session", type=Path)
    parser.add_argument("--calibrate", nargs=2, type=float, metavar=("START_S", "END_S"),
                        help="Empty-room stretch in session seconds (default: settings in session.json, else first 30 s)")
    parser.add_argument("--calibration", type=Path, help="Use an empty-room calibration saved from another session")
    parser.add_argument("--save-calibration", type=Path, help="Write the calibration used to this JSON file")
    parser.add_argument("--enter", type=float, help="Score that switches to presence")
    parser.add_argument("--exit", type=float, help="Score below which presence ends")
    parser.add_argument("--min-on", type=float, help="Seconds presence must hold")
    parser.add_argument("--min-off", type=float, help="Seconds emptiness must hold")
    parser.add_argument("--features", help=f"Comma-separated subset of {','.join(FEATURES)}")
    parser.add_argument("--out", type=Path, help="CSV file (default: <session>/presence.csv)")
    parser.add_argument("--save-settings", action="store_true", help="Store these settings in session.json for the player")
    parser.add_argument("--repo", help="Path to the ESPectre clone (default ../espectre)")
    args = parser.parse_args()

    data = player.load_session(args.session, args.repo)
    session = read_json(args.session / "session.json")
    raw = dict(session.get("presence", {}))
    if args.calibrate:
        raw["calibration_start_s"], raw["calibration_end_s"] = args.calibrate
    for key, value in (("enter_threshold", args.enter), ("exit_threshold", args.exit),
                       ("min_on_s", args.min_on), ("min_off_s", args.min_off)):
        if value is not None:
            raw[key] = value
    if args.features:
        raw["features"] = [name.strip() for name in args.features.split(",")]
    try:
        settings = DetectorSettings.from_dict(raw)
        calibration = json.loads(args.calibration.read_text()) if args.calibration else None
        print("Computing features...")
        features = compute_features(data["csi_t_s"], data["amplitude"])
        result = detect(features, settings, calibration)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    out = args.out or args.session / "presence.csv"
    with open(out, "w", newline="") as file:
        write_csv(result, file)
    if args.save_calibration:
        args.save_calibration.write_text(json.dumps(result["calibration"], indent=2))
    if args.save_settings:
        session["presence"] = asdict(settings)
        write_json_atomic(args.session / "session.json", session)

    cal = result["calibration"]
    print(f"Calibration {cal['start_s']:.1f}-{cal['end_s']:.1f} s ({cal['n_windows']} windows); features: {', '.join(result['enabled'])}")
    for segment in result["segments"]:
        print(f"  {segment['start_s']:8.1f} s - {segment['end_s']:8.1f} s  {segment['state']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
