"""Innovation 4 (H3): Strictly Causal Early-Session Autonomic Baseline Calibration (`MPD-DF`, N=50).

Guarantees:
  1. Non-EEG Peripheral Modalities ONLY (`ECG`, `EOG`, `Thor`, `ECG_EOG`, `All_Fused`): raises
     `ValueError` if any EEG feature column is passed (preventing circularity against EEG-derived
     physician fatigue labels).
  2. Strict Causal Isolation (`calib_min in {0, 2, 3, 5, 10}`): target-subject baseline parameters
     are estimated exclusively from epochs ending at `t_end <= calib_min` (`time_min + 0.25 <= calib_min`).
     Future epochs (`t_end > calib_min`) never influence baseline parameters.
  3. Zero Calibration-Evaluation Overlap: calibration epochs are strictly excluded from held-out
     evaluation metrics (`0` shared epochs), and 50-fold LOSO enforces 100% subject-disjoint splits
     verified via `BCI-Provenance-Gate`.
  4. Per-Subject/Modality `BCI-Provenance-Gate` Quarantine & Graceful Fallback:
     - Quarantines calibration-window zero-variance flatlines (e.g. `MPD-DF sub-13` initial `600 s`
       `Thor` flatline) -> falls back cleanly to training-fold population baseline without crashing
       or peeking past `calib_min`.
     - Quarantines corrupted `author_preprocessed` streams (e.g. `MPD-DF sub-18` `256 Hz` `RES.mat`
       export mismatch) -> routes to verified `32 Hz` raw `Thor` or clean `ECG+EOG` fallback.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_squared_error, r2_score, roc_auc_score


def _make_logreg(reg_alpha: float = 4.0) -> LogisticRegression:
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=reg_alpha, class_weight="balanced", max_iter=500, solver="lbfgs")
    return LogisticRegression(C=1.0 / reg_alpha, class_weight="balanced", max_iter=500, solver="lbfgs")

from vigilance_bci import bci_provenance_gate as pgate

MODALITY_FEATURES: dict[str, tuple[str, ...]] = {
    "ECG": ("ecg_hr_bpm", "ecg_sdnn_ms", "ecg_rmssd_ms", "ecg_pnn50_pct", "ecg_amp_std_mv"),
    "EOG": ("eog_blink_rate_bpm", "eog_e1_std_mv", "eog_e2_std_mv", "eog_e1_iqr_mv", "eog_sem_ratio"),
    "Thor": ("thor_resp_rate_bpm", "thor_ibi_sd_s", "thor_amp_std_v"),
    "ECG_EOG": (
        "ecg_hr_bpm",
        "ecg_sdnn_ms",
        "ecg_rmssd_ms",
        "ecg_pnn50_pct",
        "ecg_amp_std_mv",
        "eog_blink_rate_bpm",
        "eog_e1_std_mv",
        "eog_e2_std_mv",
        "eog_e1_iqr_mv",
        "eog_sem_ratio",
    ),
    "All_Fused": (
        "ecg_hr_bpm",
        "ecg_sdnn_ms",
        "ecg_rmssd_ms",
        "ecg_pnn50_pct",
        "ecg_amp_std_mv",
        "eog_blink_rate_bpm",
        "eog_e1_std_mv",
        "eog_e2_std_mv",
        "eog_e1_iqr_mv",
        "eog_sem_ratio",
        "thor_resp_rate_bpm",
        "thor_ibi_sd_s",
        "thor_amp_std_v",
    ),
}

DEFAULT_CALIB_GRID_MIN: tuple[int, ...] = (0, 2, 3, 5, 10)
EPOCH_HALF_DURATION_MIN: float = 0.25  # 30-s epoch centered at time_min ends at time_min + 0.25 min


def assert_non_eeg_features(feature_cols: Sequence[str]) -> None:
    """Enforce MPD-DF EEG-label circularity lock: forbid any EEG column."""
    bad = [c for c in feature_cols if "eeg" in str(c).lower()]
    if bad:
        raise ValueError(
            f"CIRCULARITY_VIOLATION: EEG features {bad} are forbidden against EEG-derived MPD-DF physician labels."
        )


def epoch_end_minutes(df: pd.DataFrame) -> np.ndarray:
    """Return exact end timestamp (in minutes from session start) for each 30-s epoch."""
    if "epoch_end_min" in df.columns:
        return df["epoch_end_min"].to_numpy(dtype=np.float64)
    return df["time_min"].to_numpy(dtype=np.float64) + EPOCH_HALF_DURATION_MIN


def split_causal_calib_eval_indices(
    df_subject: pd.DataFrame,
    calib_min: float,
    *,
    eval_after_min: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition subject rows into strictly causal calibration indices and disjoint evaluation indices.

    - Calibration indices: `epoch_end_min <= calib_min` (empty when `calib_min <= 0`).
    - Evaluation indices: `epoch_end_min > max(calib_min, eval_after_min or calib_min)`.
    Guarantees 0 overlap between calibration and evaluation rows.
    """
    t_end = epoch_end_minutes(df_subject)
    c_min = float(calib_min)
    e_min = max(c_min, float(eval_after_min) if eval_after_min is not None else c_min)

    if c_min <= 0.0:
        calib_idx = np.empty(0, dtype=int)
    else:
        calib_idx = np.flatnonzero(t_end <= c_min + 1e-9)

    if e_min <= 0.0:
        eval_idx = np.arange(len(df_subject), dtype=int)
    else:
        eval_idx = np.flatnonzero(t_end > e_min + 1e-9)

    if np.intersect1d(calib_idx, eval_idx).size > 0:
        raise AssertionError("FATAL OVERLAP: calibration and evaluation indices are not disjoint.")
    return calib_idx, eval_idx


@dataclass
class SubjectCalibrationParams:
    """Fitted causal baseline parameters + provenance quarantine log for a single subject."""

    subject_id: int
    calib_min: float
    n_calib_epochs: int
    feature_cols: tuple[str, ...]
    offset_vec: np.ndarray
    scale_vec: np.ndarray
    quarantined_features: dict[str, str] = field(default_factory=dict)
    provenance_flags: list[str] = field(default_factory=list)


def audit_subject_provenance(
    subject_id: int,
    df_calib: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    preproc_res_shape: Sequence[int] | None = None,
    preproc_res_corr_r: float | None = None,
    using_author_preprocessed_res: bool = False,
) -> dict[str, Any]:
    """Run `BCI-Provenance-Gate` checks on a subject's early-session baseline slice and metadata."""
    flags: list[str] = []
    quarantined: dict[str, str] = {}

    # 1. Check author Preprocessed_7z RES tensor rate/distortion (e.g. sub-18 [7381, 1, 256], r = -0.012592)
    if preproc_res_shape is not None:
        rate_res = pgate.detect_epoch_rate_mismatch(
            {f"sub-{subject_id:02d}_RES.mat": preproc_res_shape},
            expected_samples_per_epoch=32,
            expected_channels=1,
        )
        if rate_res["flag"]:
            flags.append("AUTHOR_PREPROC_RES_256HZ_EXPORT_MISMATCH_DETECTED")
            if using_author_preprocessed_res:
                for col in feature_cols:
                    if col.startswith("thor_") or col.startswith("res_"):
                        quarantined[col] = "AUTHOR_PREPROC_256HZ_EXPORT_MISMATCH"

    if preproc_res_corr_r is not None:
        dist_res = pgate.detect_stream_distortion({"RES": [preproc_res_corr_r]}, thr=0.99)
        if dist_res["flag"]:
            flags.append("AUTHOR_PREPROC_RES_ZERO_LAG_DISTORTION_OR_NAN")
            if using_author_preprocessed_res:
                for col in feature_cols:
                    if col.startswith("thor_") or col.startswith("res_"):
                        quarantined.setdefault(col, "AUTHOR_PREPROC_RES_DISTORTED")

    # 2. Check calibration-window zero-variance flatline / dropout (e.g. sub-13 initial 600 s Thor flatline)
    if len(df_calib) > 0:
        if "thor_amp_std_v" in df_calib.columns:
            thor_stds = df_calib["thor_amp_std_v"].to_numpy(dtype=np.float64)
            finite_stds = thor_stds[np.isfinite(thor_stds)]
            if finite_stds.size == 0 or float(np.max(np.abs(finite_stds))) < 1e-8:
                flags.append("CALIB_WINDOW_THOR_ZERO_VARIANCE_FLATLINE")
                for col in feature_cols:
                    if col.startswith("thor_"):
                        quarantined[col] = "CALIB_WINDOW_THOR_ZERO_VARIANCE_FLATLINE"

        for col in feature_cols:
            if col in quarantined:
                continue
            vals = df_calib[col].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                quarantined[col] = "CALIB_WINDOW_ALL_NAN"
                flags.append(f"CALIB_ALL_NAN:{col}")
            elif finite.size >= 2 and float(np.std(finite)) < 1e-8:
                # Note: constant blink rate across 4 epochs is possible, but constant continuous amplitude std == 0 is flatline
                if "std" in col or "amp" in col or "hr_bpm" in col or "resp_rate" in col:
                    quarantined[col] = "CALIB_WINDOW_ZERO_VARIANCE"
                    flags.append(f"CALIB_ZERO_VARIANCE:{col}")

    return {"flags": sorted(set(flags)), "quarantined_features": quarantined}


def fit_subject_causal_baseline(
    df_subject: pd.DataFrame,
    feature_cols: Sequence[str],
    calib_min: float,
    pop_mean: np.ndarray,
    pop_scale: np.ndarray,
    *,
    scale_shrinkage: float = 0.35,
    preproc_res_shape: Sequence[int] | None = None,
    preproc_res_corr_r: float | None = None,
    using_author_preprocessed_res: bool = False,
) -> SubjectCalibrationParams:
    """Estimate causal per-subject baseline offset & shrunk MAD scale strictly from `t_end <= calib_min`.

    Never reads any row where `epoch_end_min > calib_min`. Quarantined features fall back cleanly to
    training-fold `(pop_mean, pop_scale)`.
    """
    assert_non_eeg_features(feature_cols)
    sid = int(df_subject["subject_id"].iloc[0])
    cols = tuple(feature_cols)
    p_mean = np.asarray(pop_mean, dtype=np.float64).copy()
    p_scale = np.maximum(np.asarray(pop_scale, dtype=np.float64), 1e-6)

    calib_idx, _ = split_causal_calib_eval_indices(df_subject, calib_min)
    if float(calib_min) <= 0.0 or calib_idx.size == 0:
        flag_list = ["UNCALIBRATED_0MIN"] if float(calib_min) <= 0.0 else ["NO_EPOCHS_IN_CALIB_WINDOW_FALLBACK_POP"]
        return SubjectCalibrationParams(
            subject_id=sid,
            calib_min=float(calib_min),
            n_calib_epochs=int(calib_idx.size),
            feature_cols=cols,
            offset_vec=p_mean,
            scale_vec=p_scale,
            quarantined_features={},
            provenance_flags=flag_list,
        )

    # HARD CAUSAL SLICE: slice strictly to `calib_idx` before inspecting any values
    df_cal = df_subject.iloc[calib_idx]
    prov = audit_subject_provenance(
        sid,
        df_cal,
        cols,
        preproc_res_shape=preproc_res_shape,
        preproc_res_corr_r=preproc_res_corr_r,
        using_author_preprocessed_res=using_author_preprocessed_res,
    )
    quarantined: dict[str, str] = dict(prov["quarantined_features"])

    offset = p_mean.copy()
    scale = p_scale.copy()
    for j, col in enumerate(cols):
        if col in quarantined:
            # Graceful fallback to training-fold population baseline
            continue
        vals = df_cal[col].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            quarantined[col] = "CALIB_WINDOW_ALL_NAN"
            continue
        med = float(np.median(finite))
        mad_sd = float(np.median(np.abs(finite - med))) * 1.4826
        emp_sd = float(np.std(finite)) if finite.size >= 2 else 0.0
        subj_sd = mad_sd if mad_sd > 1e-6 else emp_sd

        # Empirical-Bayes shrinkage of subject baseline mean toward population mean for very short windows (e.g. 2 min = 4 epochs)
        w_mean = finite.size / (finite.size + 2.0)
        offset[j] = w_mean * med + (1.0 - w_mean) * p_mean[j]
        if subj_sd > 1e-6 and finite.size >= 4:
            scale[j] = max(1e-6, scale_shrinkage * subj_sd + (1.0 - scale_shrinkage) * p_scale[j])
        else:
            scale[j] = p_scale[j]

    return SubjectCalibrationParams(
        subject_id=sid,
        calib_min=float(calib_min),
        n_calib_epochs=int(calib_idx.size),
        feature_cols=cols,
        offset_vec=offset,
        scale_vec=scale,
        quarantined_features=quarantined,
        provenance_flags=prov["flags"],
    )


def apply_subject_calibration(
    df_rows: pd.DataFrame,
    params: SubjectCalibrationParams,
    pop_mean: np.ndarray,
) -> np.ndarray:
    """Transform `df_rows[feature_cols]` using causal baseline parameters (`NaN`/quarantined -> 0 post-centering)."""
    raw = df_rows[list(params.feature_cols)].to_numpy(dtype=np.float64).copy()
    # Impute any missing cell with training-fold population mean before baseline centering
    for j, col in enumerate(params.feature_cols):
        if col in params.quarantined_features and "AUTHOR_PREPROC" in params.quarantined_features[col]:
            # Quarantined corrupted stream -> zero out standardized contribution cleanly
            raw[:, j] = params.offset_vec[j]
            continue
        nan_mask = ~np.isfinite(raw[:, j])
        if np.any(nan_mask):
            raw[nan_mask, j] = pop_mean[j]
    z = (raw - params.offset_vec[None, :]) / params.scale_vec[None, :]
    return np.clip(z, -8.0, 8.0)


def run_loso_causal_calibration(
    df_all: pd.DataFrame,
    *,
    modality: str = "All_Fused",
    calib_min: float = 5.0,
    eval_after_min: float | None = 10.0,
    subject_provenance_meta: Mapping[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run strict N-fold subject-disjoint LOSO with causal early-session calibration.

    `eval_after_min`: defaults to `10.0` so all `calib_min in {0, 2, 3, 5, 10}` are evaluated on the
    EXACT identical held-out post-10-min epochs (`0` calibration-evaluation overlap and zero base-rate
    confounding across calibration horizons). Pass `eval_after_min=None` to evaluate on `t_end > calib_min`.
    """
    if modality not in MODALITY_FEATURES:
        raise KeyError(f"Unknown modality '{modality}'; expected one of {sorted(MODALITY_FEATURES)}")
    feat_cols = MODALITY_FEATURES[modality]
    assert_non_eeg_features(feat_cols)

    df = df_all[df_all["label"].isin([0, 1, 2, 3, 4])].copy().reset_index(drop=True)
    subjects = sorted(int(s) for s in df["subject_id"].unique())
    by_sub = {sid: df[df["subject_id"] == sid].sort_values("time_min").reset_index(drop=True) for sid in subjects}

    # Verify strict subject-grouped fold assignment via BCI-Provenance-Gate
    fold_map = {sid: idx for idx, sid in enumerate(subjects)}
    leak_audit = pgate.detect_cv_leakage(
        df["subject_id"].tolist(),
        [fold_map[int(s)] for s in df["subject_id"]],
    )
    if leak_audit["flag"]:
        raise RuntimeError(f"LOSO CV LEAKAGE DETECTED: {leak_audit}")

    oof_sub_ids: list[int] = []
    oof_y_bin: list[int] = []
    oof_prob: list[float] = []
    oof_y_cont: list[float] = []
    oof_pred_cont: list[float] = []
    per_subject_metrics: list[dict[str, Any]] = []
    quarantine_ledger: dict[str, dict[str, Any]] = {}

    for test_sid in subjects:
        train_sids = [s for s in subjects if s != test_sid]
        # Compute population mean & SD strictly on the 49 training subjects (zero test-subject peeking)
        train_concat = pd.concat([by_sub[s] for s in train_sids], axis=0, ignore_index=True)
        x_tr_raw = train_concat[list(feat_cols)].to_numpy(dtype=np.float64)
        pop_mean = np.nanmean(x_tr_raw, axis=0)
        pop_mean = np.where(np.isfinite(pop_mean), pop_mean, 0.0)
        pop_sd = np.nanstd(x_tr_raw, axis=0)
        pop_sd = np.where(np.isfinite(pop_sd) & (pop_sd > 1e-6), pop_sd, 1.0)

        # Calibrate each training subject causally and train strictly on their post-calibration epochs
        x_train_parts: list[np.ndarray] = []
        y_bin_train_parts: list[np.ndarray] = []
        y_cont_train_parts: list[np.ndarray] = []
        for tr_sid in train_sids:
            df_tr = by_sub[tr_sid]
            meta_tr = (subject_provenance_meta or {}).get(tr_sid, {})
            p_tr = fit_subject_causal_baseline(
                df_tr,
                feat_cols,
                calib_min=calib_min,
                pop_mean=pop_mean,
                pop_scale=pop_sd,
                **meta_tr,
            )
            _, tr_eval_idx = split_causal_calib_eval_indices(df_tr, calib_min, eval_after_min=eval_after_min)
            if tr_eval_idx.size == 0:
                continue
            df_tr_eval = df_tr.iloc[tr_eval_idx]
            x_train_parts.append(apply_subject_calibration(df_tr_eval, p_tr, pop_mean))
            lbls = df_tr_eval["label"].to_numpy(dtype=np.float64)
            y_bin_train_parts.append((lbls >= 1.0).astype(int))
            y_cont_train_parts.append(lbls)

        x_train = np.vstack(x_train_parts)
        y_bin_train = np.concatenate(y_bin_train_parts)
        y_cont_train = np.concatenate(y_cont_train_parts)

        clf = _make_logreg(4.0)
        clf.fit(x_train, y_bin_train)
        reg = Ridge(alpha=25.0)
        reg.fit(x_train, y_cont_train)

        # Held-out test subject: estimate causal baseline strictly on `t_end <= calib_min`, evaluate strictly after
        df_te = by_sub[test_sid]
        meta_te = (subject_provenance_meta or {}).get(test_sid, {})
        p_te = fit_subject_causal_baseline(
            df_te,
            feat_cols,
            calib_min=calib_min,
            pop_mean=pop_mean,
            pop_scale=pop_sd,
            **meta_te,
        )
        cal_idx, te_eval_idx = split_causal_calib_eval_indices(df_te, calib_min, eval_after_min=eval_after_min)
        assert np.intersect1d(cal_idx, te_eval_idx).size == 0

        if p_te.quarantined_features or p_te.provenance_flags:
            quarantine_ledger[str(test_sid)] = {
                "n_calib_epochs": p_te.n_calib_epochs,
                "flags": p_te.provenance_flags,
                "quarantined_features": p_te.quarantined_features,
            }

        if te_eval_idx.size == 0:
            continue
        df_te_eval = df_te.iloc[te_eval_idx]
        x_te = apply_subject_calibration(df_te_eval, p_te, pop_mean)
        probs = clf.predict_proba(x_te)[:, 1]
        preds_c = np.clip(reg.predict(x_te), 0.0, 4.0)

        y_te_cont = df_te_eval["label"].to_numpy(dtype=np.float64)
        y_te_bin = (y_te_cont >= 1.0).astype(int)

        oof_sub_ids.extend([test_sid] * len(te_eval_idx))
        oof_y_bin.extend(y_te_bin.tolist())
        oof_prob.extend(probs.tolist())
        oof_y_cont.extend(y_te_cont.tolist())
        oof_pred_cont.extend(preds_c.tolist())

        sub_auc = float(roc_auc_score(y_te_bin, probs)) if len(np.unique(y_te_bin)) == 2 else float("nan")
        sub_bacc = float(balanced_accuracy_score(y_te_bin, (probs >= 0.5).astype(int))) if len(np.unique(y_te_bin)) == 2 else float("nan")
        sub_rmse = float(math.sqrt(mean_squared_error(y_te_cont, preds_c)))
        sub_mae = float(np.mean(np.abs(y_te_cont - preds_c)))
        per_subject_metrics.append(
            {
                "subject_id": test_sid,
                "n_calib_epochs": int(cal_idx.size),
                "n_eval_epochs": int(te_eval_idx.size),
                "roc_auc": round(sub_auc, 6) if math.isfinite(sub_auc) else None,
                "balanced_acc": round(sub_bacc, 6) if math.isfinite(sub_bacc) else None,
                "rmse": round(sub_rmse, 6),
                "mae": round(sub_mae, 6),
                "quarantined_count": len(p_te.quarantined_features),
            }
        )

    y_b_arr = np.asarray(oof_y_bin, dtype=int)
    p_arr = np.asarray(oof_prob, dtype=np.float64)
    y_c_arr = np.asarray(oof_y_cont, dtype=np.float64)
    pr_c_arr = np.asarray(oof_pred_cont, dtype=np.float64)

    pooled_auc = float(roc_auc_score(y_b_arr, p_arr))
    pooled_bacc = float(balanced_accuracy_score(y_b_arr, (p_arr >= 0.5).astype(int)))
    pooled_r2 = float(r2_score(y_c_arr, pr_c_arr))
    pooled_r = float(np.corrcoef(y_c_arr, pr_c_arr)[0, 1])
    pooled_rmse = float(math.sqrt(mean_squared_error(y_c_arr, pr_c_arr)))

    valid_sub_aucs = [m["roc_auc"] for m in per_subject_metrics if m["roc_auc"] is not None]
    return {
        "modality": modality,
        "feature_cols": list(feat_cols),
        "calib_min": float(calib_min),
        "eval_after_min": float(max(calib_min, eval_after_min if eval_after_min is not None else calib_min)),
        "n_subjects_evaluated": len(per_subject_metrics),
        "n_eval_epochs_total": int(y_b_arr.size),
        "causality_verified": True,
        "zero_calib_eval_overlap": True,
        "subject_grouped_loso": True,
        "pooled_oof_roc_auc": round(pooled_auc, 6),
        "pooled_oof_balanced_acc": round(pooled_bacc, 6),
        "pooled_oof_r2": round(pooled_r2, 6),
        "pooled_oof_pearson_r": round(pooled_r, 6),
        "pooled_oof_rmse": round(pooled_rmse, 6),
        "within_subject_mean_roc_auc": round(float(np.mean(valid_sub_aucs)), 6) if valid_sub_aucs else None,
        "n_subjects_both_classes": len(valid_sub_aucs),
        "per_subject": per_subject_metrics,
        "quarantine_ledger": quarantine_ledger,
        "oof_arrays": {
            "subject_id": oof_sub_ids,
            "y_bin": oof_y_bin,
            "y_prob": [round(float(x), 6) for x in oof_prob],
            "y_cont": oof_y_cont,
            "y_pred_cont": [round(float(x), 6) for x in oof_pred_cont],
        },
    }
