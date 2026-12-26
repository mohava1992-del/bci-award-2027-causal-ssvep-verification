"""BCI-Provenance-Gate v1.0 — modular, unit-testable detectors for silent data/validation traps.

Detectors
  (a) detect_stub_binary            git-annex / tiny stub files (size_bytes <= 10_000 or '/annex/objects' head)
  (b) detect_gain_scaling           >=10x amplitude / sensitivity jump across sessions/tasks (e.g. MMV 201x .cnt)
  (c) detect_silent_detachment      QRS-std collapse + kurtosis spike + flatline fraction with 0% NaNs (sub-15 sess-02)
  (d) detect_channel_mismatch       label/unit-order mismatch (EMG_A/B) + stream-correlation distortion (MPD-DF sub-18)
  (e) detect_cv_leakage             subject leakage across folds and overlapping/chronological window leakage
Helpers
  safe_corr, nan_aware_summary (L002), sfreq_join_verifiable (L005)
Pure numpy; no heavy compute.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

MIN_BINARY_BYTES = 10_000
ANNEX_PREFIX = b"/annex/objects"


# ---------------------------------------------------------------- (a) stubs
def detect_stub_binary(path: str | Path | None = None, size_bytes: int | None = None, head: bytes | None = None) -> dict:
    """Flag git-annex pointers and tiny files. Provide a path OR (size_bytes, head)."""
    if path is not None:
        p = Path(path)
        size_bytes = p.stat().st_size
        with p.open("rb") as f:
            head = f.read(64)
    size_bytes = int(size_bytes or 0)
    head = head or b""
    reasons = []
    if size_bytes <= MIN_BINARY_BYTES:
        reasons.append(f"size_bytes<={MIN_BINARY_BYTES}")
    if head.startswith(ANNEX_PREFIX) or b"/annex/objects" in head:
        reasons.append("git_annex_pointer")
    return {"flag": bool(reasons), "reasons": reasons, "size_bytes": size_bytes}


# ---------------------------------------------------------------- (b) gain scaling
def detect_gain_scaling(values_by_group: Mapping[str, float], factor: float = 10.0) -> dict:
    """values_by_group: e.g. {'ssvep_cnt_sensitivity': 0.030366, 'rsvp_cnt_sensitivity': 6.103516}.
    Flags when max/min of positive values >= factor."""
    vals = {k: float(v) for k, v in values_by_group.items() if v is not None and float(v) > 0 and math.isfinite(float(v))}
    if len(vals) < 2:
        return {"flag": False, "max_ratio": None, "lo": None, "hi": None}
    lo_k, hi_k = min(vals, key=vals.get), max(vals, key=vals.get)
    ratio = vals[hi_k] / vals[lo_k]
    return {"flag": ratio >= factor, "max_ratio": round(ratio, 3), "lo": lo_k, "hi": hi_k}


# ---------------------------------------------------------------- (c) silent detachment
def _kurtosis(x: np.ndarray) -> float:
    x = x - x.mean()
    s2 = float(np.mean(x ** 2))
    return float(np.mean(x ** 4) / (s2 ** 2)) if s2 > 0 else 0.0


def detect_silent_detachment(
    sig: np.ndarray,
    fs: float,
    win_s: float = 60.0,
    baseline_windows: int = 10,
    std_collapse: float = 0.5,
    kurt_ratio: float = 1.5,
    flat_frac_thr: float = 0.02,
) -> dict:
    """Sensor detachment with 0% NaNs: window std collapses vs baseline AND (kurtosis rises OR flat fraction high)."""
    x = np.asarray(sig, dtype=float)
    nan_frac = float(np.mean(~np.isfinite(x)))
    x = np.nan_to_num(x, nan=0.0)
    w = int(win_s * fs)
    n = len(x) // w
    if n <= baseline_windows:
        return {"flag": False, "reason": "too_short", "nan_frac": nan_frac, "n_windows": n}
    stds, kurts, flats = [], [], []
    for i in range(n):
        seg = x[i * w:(i + 1) * w]
        stds.append(float(seg.std()))
        kurts.append(_kurtosis(seg))
        flats.append(float(np.mean(np.abs(np.diff(seg)) < 1e-9)))
    base_std = float(np.median(stds[:baseline_windows]))
    base_kurt = float(np.median(kurts[:baseline_windows]))
    anomalous = []
    for i in range(baseline_windows, n):
        collapsed = stds[i] < std_collapse * base_std
        spike = kurts[i] > kurt_ratio * base_kurt
        flat = flats[i] >= flat_frac_thr
        if collapsed and (spike or flat):
            anomalous.append(i)
    return {
        "flag": len(anomalous) > 0,
        "first_anomalous_window": anomalous[0] if anomalous else None,
        "first_anomalous_minute": (anomalous[0] * win_s / 60.0) if anomalous else None,
        "n_anomalous_windows": len(anomalous),
        "baseline_std": base_std,
        "baseline_kurtosis": base_kurt,
        "nan_frac": nan_frac,
        "n_windows": n,
        "silent": bool(anomalous) and nan_frac == 0.0,
    }


# ---------------------------------------------------------------- (d) channel / unit mismatch
def detect_channel_mismatch(
    expected_labels: Sequence[str],
    observed_labels: Sequence[str],
    expected_units: Sequence[str] | None = None,
    observed_units: Sequence[str] | None = None,
) -> dict:
    mism = [
        {"index": i, "expected": e, "observed": o}
        for i, (e, o) in enumerate(zip(expected_labels, observed_labels))
        if str(e).lower() != str(o).lower()
    ]
    if len(expected_labels) != len(observed_labels):
        mism.append({"index": None, "expected": len(expected_labels), "observed": len(observed_labels)})
    unit_mism = []
    if expected_units is not None and observed_units is not None:
        unit_mism = [
            {"index": i, "expected": e, "observed": o}
            for i, (e, o) in enumerate(zip(expected_units, observed_units))
            if str(e).lower() != str(o).lower()
        ]
    return {"flag": bool(mism or unit_mism), "label_mismatches": mism, "unit_mismatches": unit_mism}


def detect_epoch_rate_mismatch(
    shapes_by_file: Mapping[str, Sequence[int]],
    expected_samples_per_epoch: int,
    expected_channels: int | None = None,
) -> dict:
    """Flag exported 1-s epoch tensors whose (n_channels, samples_per_epoch) diverge from raw stream spec
    (e.g. MPDDF_preprocessed_18_RES.mat shape [7381, 1, 256] vs expected [N, 1, 32])."""
    mismatches = []
    for fname, shape in shapes_by_file.items():
        if len(shape) < 3:
            mismatches.append({"file": fname, "shape": list(shape), "reason": "ndim<3"})
            continue
        n_ch, n_samp = int(shape[1]), int(shape[2])
        bad_rate = n_samp != int(expected_samples_per_epoch)
        bad_ch = expected_channels is not None and n_ch != int(expected_channels)
        if bad_rate or bad_ch:
            mismatches.append(
                {
                    "file": fname,
                    "shape": list(shape),
                    "expected_samples_per_epoch": int(expected_samples_per_epoch),
                    "observed_samples_per_epoch": n_samp,
                    "expected_channels": expected_channels,
                    "observed_channels": n_ch,
                }
            )
    return {"flag": bool(mismatches), "mismatches": mismatches}


def safe_corr(a: np.ndarray, b: np.ndarray, min_n: int = 100) -> float:
    """Pearson r; NaN (never an exception, never a fake 0) for zero-variance or too-short inputs."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    if n <= min_n:
        return float("nan")
    a, b = a[:n], b[:n]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def detect_stream_distortion(r_by_modality: Mapping[str, Sequence[float | None]], thr: float = 0.99) -> dict:
    """Per-modality gate (EEG/ECG/EOG/RES...): counts not-evaluated, NaN and r<thr per modality."""
    out: dict[str, Any] = {}
    any_flag = False
    for mod, vals in r_by_modality.items():
        ne = sum(v is None for v in vals)
        nan = sum(v is not None and not math.isfinite(v) for v in vals)
        low = [i for i, v in enumerate(vals) if v is not None and math.isfinite(v) and v < thr]
        out[mod] = {"n_not_evaluated": ne, "n_nan": nan, "n_distorted": len(low), "distorted_indices": low}
        any_flag |= bool(nan or low)
    return {"flag": any_flag, "per_modality": out}


def nan_aware_summary(vals: Iterable[float | None]) -> dict:
    """L002: never let np.mean silently return NaN or hide NaN counts."""
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
    n_nan = int((~np.isfinite(arr)).sum())
    finite = arr[np.isfinite(arr)]
    return {
        "n": int(arr.size),
        "n_nan": n_nan,
        "nanmean": float(finite.mean()) if finite.size else None,
        "naive_mean_is_nan": bool(np.isnan(arr.mean())) if arr.size else None,
    }


# ---------------------------------------------------------------- (e) CV leakage
def detect_cv_leakage(
    subject_ids: Sequence[Any],
    fold_ids: Sequence[int],
    window_start_s: Sequence[float] | None = None,
    window_len_s: float | None = None,
    session_ids: Sequence[Any] | None = None,
) -> dict:
    """Flags (i) a subject present in >1 fold (non subject-grouped CV) and (ii) train/test windows of the same
    subject (and session) that overlap in time (overlapping-window leakage)."""
    subj_folds: dict[Any, set[int]] = {}
    for s, f in zip(subject_ids, fold_ids):
        subj_folds.setdefault(s, set()).add(int(f))
    leaking = sorted((s for s, fs in subj_folds.items() if len(fs) > 1), key=str)
    overlap = 0
    if window_start_s is not None and window_len_s:
        groups: dict[Any, list[tuple[float, int]]] = {}
        for i, (s, f, t) in enumerate(zip(subject_ids, fold_ids, window_start_s)):
            key = (s, session_ids[i]) if session_ids is not None else s
            groups.setdefault(key, []).append((float(t), int(f)))
        for items in groups.values():
            items.sort()
            for j, (t0, f0) in enumerate(items):
                for t1, f1 in items[j + 1:]:
                    if t1 - t0 >= window_len_s:
                        break
                    if f1 != f0:
                        overlap += 1
    return {
        "flag": bool(leaking) or overlap > 0,
        "subjects_in_multiple_folds": leaking,
        "n_cross_fold_overlapping_window_pairs": overlap,
        "subject_grouped": not leaking,
    }


def detect_chronological_cv(window_start_s: Sequence[float], fold_ids: Sequence[int]) -> dict:
    """Chronological (contiguous-in-time) fold assignment within a recording = leakage-prone (drift/autocorrelation)."""
    order = np.argsort(np.asarray(window_start_s, dtype=float))
    f = np.asarray(fold_ids)[order]
    changes = int(np.sum(f[1:] != f[:-1]))
    n_folds = len(set(f.tolist()))
    return {"flag": n_folds > 1 and changes <= n_folds - 1 + 0, "fold_changes_in_time_order": changes, "n_folds": n_folds}


# ---------------------------------------------------------------- L005 guard
def sfreq_join_verifiable(bio_lengths: Sequence[int], round_unit: int = 10_000, round_frac_thr: float = 0.9) -> dict:
    """If >=90% of BIO lengths are exact multiples of `round_unit` samples, lengths reflect fixed nominal crops;
    a BIO/NEMAR-duration ratio then cannot verify the BIO sampling rate."""
    n = len(bio_lengths)
    n_round = sum(1 for x in bio_lengths if int(x) % round_unit == 0)
    frac = n_round / n if n else 0.0
    return {"verifiable": frac < round_frac_thr, "round_length_fraction": round(frac, 4), "n": n, "n_distinct_lengths": len(set(bio_lengths))}
