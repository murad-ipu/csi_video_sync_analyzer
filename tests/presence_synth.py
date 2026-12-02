"""Synthetic CSI amplitude with known empty, walking and still-person stretches."""

import numpy as np

FS = 100.0
K = 30


def make(segments, seconds, seed=3, noise=0.02, breath_depth=0.01, shift=0.04):
    """segments: list of (start_s, end_s, kind) with kind "walk" or "still". Elsewhere the room is empty.

    Returns (t, amplitude). Empty: steady multipath plus noise and a slow drift.
    Walking: large random changes. Still: a changed profile plus 0.25 Hz breathing.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    base = 20.0 * (1 + 0.3 * np.sin(np.linspace(0, 6, K)))
    gain = np.ones((t.size, K))
    gain *= 1 + 0.003 * np.sin(2 * np.pi * t / 90.0)[:, None]  # slow temperature-like drift
    pattern = rng.standard_normal(K)
    for start, end, kind in segments:
        inside = (t >= start) & (t < end)
        if kind == "walk":
            gain[inside] *= 1 + 0.08 * np.sin(2 * np.pi * 1.3 * t[inside, None] + pattern)
        elif kind == "still":
            gain[inside] *= 1 + shift * pattern / np.abs(pattern).max()
            gain[inside] *= 1 + breath_depth * np.sin(2 * np.pi * 0.25 * t[inside])[:, None] * pattern
    amplitude = base * gain * (1 + noise * rng.standard_normal((t.size, K)))
    amplitude[:, [0, 15]] = 0  # null bins
    return t, amplitude.astype(np.float32)
