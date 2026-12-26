"""Standalone unit tests for all 5 detectors and helpers in `vigilance_bci.bci_provenance_gate`."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from vigilance_bci import bci_provenance_gate as gate


def test_stub_binary_detector(tmp_path: Path) -> None:
    annex = tmp_path / "pointer.bin"
    annex.write_bytes(b"/annex/objects/SHA256E-s12345--abcdef.bin\n")
    res_annex = gate.detect_stub_binary(path=annex)
    assert res_annex["flag"] is True
    assert "git_annex_pointer" in res_annex["reasons"]
    assert "size_bytes<=10000" in res_annex["reasons"]

    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"HEADER" + b"\x00" * 9994)  # exactly 10,000 bytes -> must fail (> 10,000 required)
    res_tiny = gate.detect_stub_binary(path=tiny)
    assert res_tiny["flag"] is True
    assert res_tiny["reasons"] == ["size_bytes<=10000"]

    valid = tmp_path / "valid.bin"
    valid.write_bytes(b"VALID_PAYLOAD" + b"\x01" * 12_000)
    res_valid = gate.detect_stub_binary(path=valid)
    assert res_valid["flag"] is False
    assert res_valid["reasons"] == []


def test_gain_scaling_detector() -> None:
    res_flag = gate.detect_gain_scaling({"task_a": 0.030366, "task_b": 6.103516}, factor=10.0)
    assert res_flag["flag"] is True
    assert math.isclose(res_flag["max_ratio"], 200.998, rel_tol=1e-4)
    assert res_flag["lo"] == "task_a"
    assert res_flag["hi"] == "task_b"

    res_clean = gate.detect_gain_scaling({"ses01": 42.0, "ses02": 48.5}, factor=10.0)
    assert res_clean["flag"] is False


def test_silent_sensor_detachment_0pct_nans() -> None:
    rng = np.random.default_rng(20261218)
    fs = 100.0
    win_s = 60.0
    n_min = 45
    n_total = int(n_min * win_s * fs)
    sig = rng.normal(0.0, 0.015, size=n_total)

    detach_idx = int(31 * win_s * fs)
    for idx in range(50, detach_idx, int(fs)):
        sig[idx : idx + 3] += np.array([0.45, 0.85, -0.25])

    sig[detach_idx:] = rng.normal(0.0, 0.002, size=n_total - detach_idx)
    for m in range(31, n_min):
        base = int(m * win_s * fs)
        sig[base : base + 400] = 0.0
        sig[base + 500] = 0.18

    res = gate.detect_silent_detachment(sig, fs=fs, win_s=win_s, baseline_windows=10)
    assert res["nan_frac"] == 0.0
    assert res["flag"] is True
    assert res["silent"] is True
    assert res["first_anomalous_minute"] == 31.0

    intact = rng.normal(0.0, 0.015, size=n_total)
    for idx in range(50, n_total, int(fs)):
        intact[idx : idx + 3] += np.array([0.45, 0.85, -0.25])
    assert gate.detect_silent_detachment(intact, fs=fs, win_s=win_s, baseline_windows=10)["flag"] is False


def test_channel_unit_and_epoch_rate_mismatch_detectors() -> None:
    mism = gate.detect_channel_mismatch(
        expected_labels=["EMG_A", "PPG", "ECG", "EMG_B", "EDA", "Labels"],
        observed_labels=["EMG_A", "PPG", "ECG", "EMB_B", "EDA", "Labels"],
        expected_units=["mV", "Volts", "mV", "mV", "microsiemens", "[]"],
        observed_units=["mV", "mV", "mV", "mV", "microsiemens", "[]"],
    )
    assert mism["flag"] is True
    assert mism["label_mismatches"][0]["index"] == 3
    assert mism["unit_mismatches"][0]["index"] == 1

    shapes = {
        "sub_01_resp": [7200, 1, 32],
        "sub_02_resp": [7150, 1, 32],
        "sub_18_resp": [7381, 1, 256],
    }
    rate_check = gate.detect_epoch_rate_mismatch(shapes, expected_samples_per_epoch=32, expected_channels=1)
    assert rate_check["flag"] is True
    assert len(rate_check["mismatches"]) == 1
    assert rate_check["mismatches"][0]["file"] == "sub_18_resp"
    assert rate_check["mismatches"][0]["observed_samples_per_epoch"] == 256


def test_safe_corr_nan_aware_summary_and_stream_distortion() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=200)
    assert math.isclose(gate.safe_corr(x, x), 1.0, abs_tol=1e-12)
    assert math.isnan(gate.safe_corr(np.zeros(200), x))
    assert math.isnan(gate.safe_corr(x[:10], x[:10]))

    summary = gate.nan_aware_summary([1.0, 0.99, float("nan"), None])
    assert summary["n"] == 4
    assert summary["n_nan"] == 2
    assert summary["naive_mean_is_nan"] is True
    assert math.isclose(summary["nanmean"], 0.995, abs_tol=1e-9)

    dist = gate.detect_stream_distortion(
        {"ECG": [0.999, 0.998], "RES": [0.995, float("nan"), -0.012], "EEG": [None, None]},
        thr=0.99,
    )
    assert dist["flag"] is True
    assert dist["per_modality"]["ECG"]["n_distorted"] == 0
    assert dist["per_modality"]["RES"]["n_nan"] == 1
    assert dist["per_modality"]["RES"]["n_distorted"] == 1
    assert dist["per_modality"]["EEG"]["n_not_evaluated"] == 2


def test_cv_leakage_chronological_and_sfreq_join_guard() -> None:
    sids = [s for s in range(1, 11) for _ in range(6)]
    folds_loso = [s - 1 for s in sids]
    starts = [float(w * 60) for _ in range(10) for w in range(6)]
    ok = gate.detect_cv_leakage(sids, folds_loso, window_start_s=starts, window_len_s=60.0)
    assert ok["flag"] is False
    assert ok["subject_grouped"] is True

    sids_bad = [1] * 10
    folds_bad = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    starts_overlap = [float(i * 30) for i in range(10)]
    bad = gate.detect_cv_leakage(sids_bad, folds_bad, window_start_s=starts_overlap, window_len_s=60.0)
    assert bad["flag"] is True
    assert bad["subjects_in_multiple_folds"] == [1]
    assert bad["n_cross_fold_overlapping_window_pairs"] >= 1
    assert gate.detect_chronological_cv(starts_overlap, folds_bad)["flag"] is True

    nominal = [1_200_000] * 19 + [1_201_234]
    assert gate.sfreq_join_verifiable(nominal, round_unit=10_000, round_frac_thr=0.9)["verifiable"] is False
    varied = [1_200_123 + i * 713 for i in range(20)]
    assert gate.sfreq_join_verifiable(varied, round_unit=10_000, round_frac_thr=0.9)["verifiable"] is True
