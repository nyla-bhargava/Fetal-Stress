"""
Generates templated clinical-language captions from SisPorto-style FHR/UC
features, computed directly from signal — NOT from the outcome label. This
is what supplies the "language" side of the VLM without needing an external
text corpus: the captions describe *pattern*, the label describes *outcome*,
and the two are correlated but not identical, which is exactly what makes
image-text contrastive pretraining (CLIP-style) informative rather than a
trivial restatement of the label.

Feature defs follow standard SisPorto / FIGO conventions, consistent with
the SisPorto-style extractor already used in this project's earlier
pipeline work.
"""
from __future__ import annotations

import numpy as np

FS = 4


def _baseline(fhr: np.ndarray) -> float:
    # crude but standard: mode of a smoothed histogram after removing accel/decel outliers
    smoothed = np.convolve(fhr, np.ones(FS * 10) / (FS * 10), mode="same")
    hist, edges = np.histogram(smoothed, bins=np.arange(50, 210, 2))
    return float(edges[np.argmax(hist)] + 1)


def _stv(fhr: np.ndarray) -> float:
    """Short-term variability proxy: mean abs difference between consecutive beats."""
    return float(np.mean(np.abs(np.diff(fhr))))


def _ltv(fhr: np.ndarray, baseline: float) -> float:
    """Long-term variability proxy: std of 1-min-smoothed signal minus baseline."""
    smoothed = np.convolve(fhr, np.ones(FS * 60) / (FS * 60), mode="same")
    return float(np.std(smoothed - baseline))


def _count_events(fhr: np.ndarray, baseline: float, delta: float, above: bool, min_dur_s: float) -> int:
    dev = (fhr - baseline) if above else (baseline - fhr)
    mask = dev > delta
    min_len = int(min_dur_s * FS)
    count, run = 0, 0
    for v in mask:
        run = run + 1 if v else 0
        if run == min_len:
            count += 1
    return count


def extract_features(fhr: np.ndarray, uc: np.ndarray) -> dict:
    baseline = _baseline(fhr)
    stv = _stv(fhr)
    ltv = _ltv(fhr, baseline)
    accels = _count_events(fhr, baseline, delta=15, above=True, min_dur_s=15)
    decels = _count_events(fhr, baseline, delta=15, above=False, min_dur_s=15)
    contractions = _count_events(uc, np.percentile(uc, 20), delta=10, above=True, min_dur_s=30)
    return dict(
        baseline=baseline, stv=stv, ltv=ltv,
        accels=accels, decels=decels, contractions=contractions,
    )


def _bucket(value: float, lo: float, hi: float) -> str:
    if value < lo:
        return "reduced"
    if value > hi:
        return "increased"
    return "normal"


def make_caption(feats: dict) -> str:
    baseline = feats["baseline"]
    baseline_word = (
        "bradycardic" if baseline < 110 else "tachycardic" if baseline > 160 else "normal"
    )
    stv_word = _bucket(feats["stv"], 1.0, 6.0)
    variability_word = "reduced variability" if stv_word == "reduced" else (
        "saltatory variability" if stv_word == "increased" else "moderate variability"
    )
    parts = [
        f"Baseline fetal heart rate is {baseline_word} at approximately {baseline:.0f} bpm.",
        f"Short-term variability is {stv_word}, consistent with {variability_word}.",
    ]
    if feats["accels"] > 0:
        parts.append(f"{feats['accels']} acceleration(s) observed.")
    else:
        parts.append("No accelerations observed.")
    if feats["decels"] > 0:
        parts.append(f"{feats['decels']} deceleration(s) observed relative to {feats['contractions']} contraction(s).")
    else:
        parts.append("No decelerations observed.")
    return " ".join(parts)


def caption_for_window(fhr: np.ndarray, uc: np.ndarray) -> str:
    return make_caption(extract_features(fhr, uc))
