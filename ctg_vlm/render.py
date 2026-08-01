"""
Renders FHR/UC time series into fixed-size RGB images for a vision encoder.

This is the core design choice that makes this a genuine VLM rather than a
relabeled time-series transformer: the model never sees the raw FHR/UC
vectors, only images of them (plus text). Three channels, each capturing a
different clinically-relevant view of the same window:

  R: FHR trace, rasterized as a clinician would view it on a CTG strip
     (this is what preserves morphology: accel/decel shape, sawtooth
     variability, sinusoidal patterns — features that are visually
     salient but easy to wash out with pure numeric normalization).
  G: UC trace, rasterized the same way, on the same time axis, so the
     vision encoder can learn spatial (temporal) alignment between
     contractions and FHR response — the single most clinically important
     interaction in CTG reading (late vs. early vs. variable decels are
     *defined* by their timing relative to UC, which is exactly the kind
     of spatial reasoning a vision encoder is suited for).
  B: Continuous wavelet transform (CWT) scalogram of FHR, giving the
     encoder frequency-domain texture (short-term variability / STV
     shows up as high-frequency scalogram energy) that's hard to read
     off a line plot.
"""
from __future__ import annotations

import numpy as np
import pywt
from PIL import Image, ImageDraw

IMG_SIZE = 224  # matches standard ViT/ConvNeXt input


def _rasterize_trace(sig: np.ndarray, size: int, lo: float, hi: float) -> np.ndarray:
    """Draw a 1D signal as an anti-aliased line on a size x size canvas."""
    img = Image.new("L", (size, size), color=0)
    draw = ImageDraw.Draw(img)
    n = len(sig)
    sig_c = np.clip(sig, lo, hi)
    xs = np.linspace(0, size - 1, n)
    ys = (1 - (sig_c - lo) / (hi - lo)) * (size - 1)
    pts = list(zip(xs.tolist(), ys.tolist()))
    draw.line(pts, fill=255, width=2)
    return np.asarray(img, dtype=np.float32) / 255.0


def _scalogram(sig: np.ndarray, size: int) -> np.ndarray:
    """CWT scalogram (Morlet), resized to size x size, normalized to [0,1]."""
    sig = (sig - sig.mean()) / (sig.std() + 1e-6)
    scales = np.arange(1, 65)
    coeffs, _ = pywt.cwt(sig, scales, "morl")
    power = np.abs(coeffs)
    img = Image.fromarray(power).resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    return arr


def render_ctg_image(fhr: np.ndarray, uc: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Returns an (size, size, 3) float32 image in [0, 1]."""
    r = _rasterize_trace(fhr, size, lo=50, hi=210)      # FHR bpm range
    g = _rasterize_trace(uc, size, lo=0, hi=100)         # UC relative units
    b = _scalogram(fhr, size)
    return np.stack([r, g, b], axis=-1)


def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small, dataset-scale-appropriate augmentations. Applied at fold/train time
    only. Time-axis-only ops (no vertical flip: bpm scale is clinically meaningful).
    """
    out = img.copy()
    # random horizontal jitter/crop-resize (time shift)
    if rng.random() < 0.5:
        shift = rng.integers(-15, 15)
        out = np.roll(out, shift, axis=1)
    # brightness/contrast jitter (simulates gain/baseline differences across monitors)
    if rng.random() < 0.5:
        out = np.clip(out * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05), 0, 1)
    # light Gaussian noise
    if rng.random() < 0.3:
        out = np.clip(out + rng.normal(0, 0.02, out.shape), 0, 1)
    return out.astype(np.float32)
