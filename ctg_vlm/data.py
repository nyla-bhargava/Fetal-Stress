"""
CTU-UHB data loading and preprocessing.

Assumes the standard PhysioNet CTU-UHB layout: one .hea/.dat pair per
recording, channel 0 = FHR (bpm, 4 Hz), channel 1 = UC (uterine
contractions, 4 Hz). Clinical outcome fields (pH, BDecf, Apgar, etc.)
are read from the .hea header comments, matching the format used in
the PhysioNet CTU-UHB database.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import numpy as np
import wfdb

FS = 4  # Hz, native CTU-UHB sampling rate for both channels


@dataclasses.dataclass
class CtgRecord:
    record_id: str
    fhr: np.ndarray          # bpm, raw (may contain 0s / dropout)
    uc: np.ndarray           # relative units
    fhr_valid: np.ndarray    # bool mask, True where signal is trustworthy
    ph: Optional[float]
    label: Optional[int]     # 1 = compromised, 0 = normal (set by make_label)
    meta: dict


def _parse_header_fields(record: wfdb.Record) -> dict:
    """CTU-UHB stores clinical fields as free-text comments, e.g. '-- pH 7.21'."""
    fields = {}
    for line in record.comments:
        line = line.strip().lstrip("-").strip()
        if " " not in line:
            continue
        key, _, val = line.partition(" ")
        try:
            fields[key.strip()] = float(val.strip())
        except ValueError:
            fields[key.strip()] = val.strip()
    return fields


def load_record(record_path: str) -> CtgRecord:
    """record_path: path without extension, e.g. '.../1001'."""
    rec = wfdb.rdrecord(record_path)
    sig = rec.p_signal  # (n_samples, n_channels)
    fhr = sig[:, 0].astype(np.float32)
    uc = sig[:, 1].astype(np.float32)

    # CTU-UHB marks signal loss as 0. Treat 0 / out-of-physiological-range as invalid.
    valid = (fhr > 50) & (fhr < 220)

    fields = _parse_header_fields(rec)
    ph = fields.get("pH", None)

    return CtgRecord(
        record_id=Path(record_path).stem,
        fhr=fhr,
        uc=uc,
        fhr_valid=valid,
        ph=float(ph) if ph is not None else None,
        label=None,
        meta=fields,
    )


def make_label(ph: Optional[float], threshold: float = 7.15) -> Optional[int]:
    """Binary compromise label from cord-blood pH, matching common CTU-UHB usage.

    threshold=7.15 is the conventional "pathological" cutoff used across most
    CTU-UHB literature; the paper you're benchmarking against uses pH-based
    outcome labeling as well. Keep this configurable — sweep 7.05/7.10/7.15/7.20
    and report the one matching the paper's exact split if you have their
    released split (they say they release splits/weights).
    """
    if ph is None:
        return None
    return int(ph < threshold)


def last_n_minutes(sig: np.ndarray, minutes: float, fs: int = FS) -> np.ndarray:
    """Take the last `minutes` of a signal (closest to delivery), zero-pad if short."""
    n = int(minutes * 60 * fs)
    if len(sig) >= n:
        return sig[-n:]
    pad = np.zeros(n - len(sig), dtype=sig.dtype)
    return np.concatenate([pad, sig])


def interpolate_dropouts(sig: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear-interpolate through invalid (dropout) samples."""
    sig = sig.copy()
    idx = np.arange(len(sig))
    if valid.sum() < 2:
        return sig
    sig[~valid] = np.interp(idx[~valid], idx[valid], sig[valid])
    return sig


def load_dataset(
    data_dir: str,
    record_ids: list[str],
    window_minutes: float = 60.0,
    ph_threshold: float = 7.15,
) -> list[CtgRecord]:
    """Load + preprocess a list of CTU-UHB records into fixed-length windows."""
    out = []
    for rid in record_ids:
        rec = load_record(str(Path(data_dir) / rid))
        rec.fhr = interpolate_dropouts(
            last_n_minutes(rec.fhr, window_minutes),
            last_n_minutes(rec.fhr_valid.astype(np.float32), window_minutes).astype(bool),
        )
        rec.uc = last_n_minutes(rec.uc, window_minutes)
        rec.label = make_label(rec.ph, ph_threshold)
        if rec.label is not None:
            out.append(rec)
    return out
