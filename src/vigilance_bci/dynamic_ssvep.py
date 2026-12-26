"""Innovation 2 + H2 Challenger: Strictly Causal 100-ms Dynamic-Window SSVEP Controller.

Guarantees:
  1. Strict forward-in-time causality: uses stateful forward IIR filtering (`scipy.signal.sosfilt`)
     and prefix-only spatial/harmonic projection (`t <= t_now`). Zero `filtfilt` across full trials;
     future samples (`t > t_now`) are never read or touched.
  2. Supports training-free `FBCCAScorer` and nested leave-one-block-out `EnsembleTRCAScorer`
     (with hard assertion forbidding held-out block leakage).
  3. Computes normalized top-1 vs top-2 margin, normalized softmax entropy, and strictly causal
     comb-masked occipital-parietal aperiodic `1/f` spectral slope (`L2 -> L4` Challenger, H2).
  4. Emits `COMMIT(target)` when confidence threshold is crossed, `EXTEND` otherwise, and safe
     `ABSTAIN` at `t == t_max` when safety floor or vigilance gate fails (zero forced guesses).
  5. Includes exact wall-clock CPU packet latency profiler (`p50 / p95 / p99 ms` per `100 ms` packet).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import linalg, signal

DEFAULT_PACKET_GRID_S: tuple[float, ...] = tuple(round(0.5 + 0.1 * i, 2) for i in range(16))  # 0.5 .. 2.0 s
VISUAL_LATENCY_FLOOR_S: float = 0.13
DEFAULT_GAZE_SHIFT_S: float = 0.50


def wolpaw_bits_per_selection(acc: float, n_classes: int) -> float:
    """Information transferred per committed selection (bits), clamped to 0 at/below chance."""
    if n_classes <= 1:
        return 0.0
    p = float(np.clip(acc, 0.0, 1.0))
    if p <= 1.0 / n_classes:
        return 0.0
    if p >= 1.0 - 1e-12:
        return math.log2(n_classes)
    q = (1.0 - p) / (n_classes - 1)
    return math.log2(n_classes) + p * math.log2(p) + (1.0 - p) * math.log2(q)


def dynamic_wolpaw_itr_bpm(
    committed_mask: Sequence[bool],
    correct_mask: Sequence[bool],
    stop_times_s: Sequence[float],
    n_classes: int,
    gaze_shift_s: float = DEFAULT_GAZE_SHIFT_S,
) -> dict[str, float]:
    """Compute effective Wolpaw ITR (bits/min) under variable stopping times and safe abstentions.

    Abstained trials transfer 0 bits (and execute 0 erroneous commands) while consuming their full
    elapsed duration `t_stop + gaze_shift_s`. Reduces identically to fixed-window Wolpaw ITR when
    `committed_mask` is all True and `stop_times_s` is constant.
    """
    comm = np.asarray(committed_mask, dtype=bool)
    corr = np.asarray(correct_mask, dtype=bool)
    t_stop = np.asarray(stop_times_s, dtype=np.float64)
    n_total = int(comm.size)
    if n_total == 0:
        return {
            "n_trials": 0,
            "coverage": 0.0,
            "abstain_rate": 0.0,
            "committed_acc_pct": 0.0,
            "overall_utility_acc_pct": 0.0,
            "mean_stop_s": 0.0,
            "itr_bpm": 0.0,
        }
    n_comm = int(np.sum(comm))
    coverage = n_comm / n_total
    comm_acc = float(np.mean(corr[comm])) if n_comm > 0 else 0.0
    bits_per_comm = wolpaw_bits_per_selection(comm_acc, n_classes) if n_comm > 0 else 0.0
    total_bits = n_comm * bits_per_comm
    total_minutes = float(np.sum(t_stop + gaze_shift_s)) / 60.0
    itr = total_bits / total_minutes if total_minutes > 1e-12 else 0.0
    return {
        "n_trials": n_total,
        "n_committed": n_comm,
        "n_abstained": n_total - n_comm,
        "coverage": round(coverage, 6),
        "abstain_rate": round(1.0 - coverage, 6),
        "committed_acc_pct": round(comm_acc * 100.0, 4),
        "overall_correct_pct": round(float(np.sum(corr & comm)) / n_total * 100.0, 4),
        "committed_error_rate_pct": round((1.0 - comm_acc) * 100.0, 4) if n_comm > 0 else 0.0,
        "overall_wrong_command_pct": round(float(np.sum((~corr) & comm)) / n_total * 100.0, 4),
        "mean_stop_s": round(float(np.mean(t_stop)), 4),
        "itr_bpm": round(float(itr), 4),
    }


def design_causal_fb_filters(
    srate: float,
    n_bands: int = 5,
    base_low_hz: float = 8.0,
    high_hz: float = 90.0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Design causal Chebyshev-I filter-bank SOS matrices and FBCCA sub-band weights."""
    nyq = 0.5 * float(srate)
    hi = min(float(high_hz), nyq * 0.92)
    filters: list[np.ndarray] = []
    for m in range(1, n_bands + 1):
        lo = max(2.0, m * base_low_hz - 2.0)
        if lo >= hi - 2.0:
            break
        sos = signal.cheby1(4, 1.0, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        filters.append(sos)
    weights = np.array([(m + 1) ** (-1.25) + 0.25 for m in range(len(filters))], dtype=np.float64)
    return filters, weights


def causal_filter_bank_prefix(x_prefix: np.ndarray, filters: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Filter `(n_ch, n_samp_prefix)` strictly forward-in-time using `sosfilt` initialized at sample 0."""
    x = np.asarray(x_prefix, dtype=np.float64)
    out: list[np.ndarray] = []
    x0 = x[:, :1]
    for sos in filters:
        zi_unit = signal.sosfilt_zi(sos)  # (n_sections, 2)
        zi = zi_unit[:, None, :] * x0[None, :, :]  # (n_sections, n_ch, 2)
        # Transpose zi to (n_sections, n_ch, 2) matching axis=1 filtering
        y, _ = signal.sosfilt(sos, x, axis=1, zi=zi)
        out.append(y)
    return out


class CausalFilterBankState:
    """Incremental packet-by-packet causal filter bank (`O(packet_samples)` per `100 ms` update)."""

    def __init__(self, filters: Sequence[np.ndarray], n_ch: int, first_sample: np.ndarray) -> None:
        self.filters = list(filters)
        self.n_ch = int(n_ch)
        x0 = np.asarray(first_sample, dtype=np.float64).reshape(self.n_ch, 1)
        self._zis = [signal.sosfilt_zi(sos)[:, None, :] * x0[None, :, :] for sos in self.filters]
        self._buffers: list[list[np.ndarray]] = [[] for _ in self.filters]
        self.n_samples_seen: int = 0

    def push_packet(self, pkt: np.ndarray) -> list[np.ndarray]:
        """Filter a new `(n_ch, n_pkt)` packet strictly forward and return causal band buffers up to now."""
        arr = np.asarray(pkt, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != self.n_ch:
            raise ValueError(f"Expected packet shape ({self.n_ch}, n_pkt), got {arr.shape}")
        if arr.shape[1] > 0:
            for m, sos in enumerate(self.filters):
                y, self._zis[m] = signal.sosfilt(sos, arr, axis=1, zi=self._zis[m])
                self._buffers[m].append(y)
            self.n_samples_seen += int(arr.shape[1])
        return [np.concatenate(buf, axis=1) if buf else np.empty((self.n_ch, 0)) for buf in self._buffers]


def build_harmonic_ref_cache(
    freqs_hz: Sequence[float],
    max_samples: int,
    srate: float,
    step_samples_list: Sequence[int],
    n_harmonics: int = 5,
) -> dict[int, np.ndarray]:
    """Precompute orthonormal harmonic reference stacks `(n_classes, n_len, 2*n_harm)` for each packet length."""
    freqs = np.asarray(freqs_hz, dtype=np.float64).reshape(-1)
    t = np.arange(max_samples, dtype=np.float64) / float(srate)
    raw_refs: list[np.ndarray] = []
    for f in freqs:
        cols = []
        for h in range(1, n_harmonics + 1):
            ang = 2.0 * np.pi * h * f * t
            cols.append(np.sin(ang))
            cols.append(np.cos(ang))
        raw_refs.append(np.stack(cols, axis=1))  # (max_samples, 2*n_harm)

    cache: dict[int, np.ndarray] = {}
    for n_len in sorted(set(int(s) for s in step_samples_list if int(s) > 0)):
        q_list = []
        for basis in raw_refs:
            seg = basis[:n_len]
            seg = seg - seg.mean(axis=0, keepdims=True)
            q, _ = np.linalg.qr(seg, mode="reduced")
            q_list.append(q)
        cache[n_len] = np.stack(q_list, axis=0)  # (n_classes, n_len, rank)
    return cache


class FBCCAScorer:
    """Training-free causal Filter-Bank CCA scorer."""

    def __init__(
        self,
        freqs_hz: Sequence[float],
        srate: float,
        packet_grid_s: Sequence[float] = DEFAULT_PACKET_GRID_S,
        n_bands: int = 5,
        n_harmonics: int = 5,
    ) -> None:
        self.freqs_hz = np.asarray(freqs_hz, dtype=np.float64).reshape(-1)
        self.n_classes = int(self.freqs_hz.size)
        self.srate = float(srate)
        self.filters, self.weights = design_causal_fb_filters(self.srate, n_bands=n_bands)
        step_lens = [int(round(t * self.srate)) for t in packet_grid_s]
        self._ref_cache = build_harmonic_ref_cache(
            self.freqs_hz,
            max_samples=max(step_lens) + 8,
            srate=self.srate,
            step_samples_list=step_lens,
            n_harmonics=n_harmonics,
        )

    def _refs_for_len(self, n_len: int) -> np.ndarray:
        if n_len not in self._ref_cache:
            extra = build_harmonic_ref_cache(self.freqs_hz, n_len, self.srate, [n_len])
            self._ref_cache.update(extra)
        return self._ref_cache[n_len]

    def score_bands(self, band_prefixes: Sequence[np.ndarray]) -> np.ndarray:
        """Compute K-class FBCCA scores strictly from causal band prefixes `(n_ch, eff_n)`."""
        eff_n = int(band_prefixes[0].shape[1])
        r_stack = self._refs_for_len(eff_n)
        scores = np.zeros(self.n_classes, dtype=np.float64)
        for m, seg in enumerate(band_prefixes):
            xc = seg - seg.mean(axis=1, keepdims=True)
            qx, _ = np.linalg.qr(xc.T, mode="reduced")
            sv = np.linalg.svd(np.matmul(qx.T[None, :, :], r_stack), compute_uv=False)
            rho = np.clip(sv[:, 0], 0.0, 1.0)
            scores += self.weights[m] * (rho * rho)
        return scores


def _trca_fit_band(x_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit TRCA spatial filters & templates on causal-filtered training tensor `(n_ch, n_samp, n_train_blk, n_cls)`."""
    n_ch, n_samp, n_blk, n_cls = x_band.shape
    if n_blk < 2:
        raise ValueError("TRCA requires >= 2 training blocks.")
    xc = x_band - np.mean(x_band, axis=1, keepdims=True)
    xc = xc / (np.std(xc, axis=1, keepdims=True) + 1e-12)
    w_all = np.zeros((n_ch, n_cls), dtype=np.float64)
    templates = np.zeros((n_cls, n_ch, n_samp), dtype=np.float64)
    reg = 1e-4 * np.eye(n_ch, dtype=np.float64)
    for c in range(n_cls):
        xk = xc[:, :, :, c]  # (n_ch, n_samp, n_blk)
        templates[c] = np.mean(xk, axis=2)
        x_sum = np.sum(xk, axis=2)
        x_flat = xk.transpose(0, 2, 1).reshape(n_ch, n_blk * n_samp)
        q_mat = (x_flat @ x_flat.T) / float(n_samp) + reg
        s_mat = (x_sum @ x_sum.T) / float(n_samp) - q_mat
        s_mat = 0.5 * (s_mat + s_mat.T)
        q_mat = 0.5 * (q_mat + q_mat.T)
        evals, evecs = linalg.eigh(s_mat, q_mat)
        w_all[:, c] = evecs[:, int(np.argmax(evals))]
    return w_all, templates


class EnsembleTRCAScorer:
    """Strictly causal Leave-One-Block-Out Ensemble TRCA scorer with hard anti-leakage check."""

    def __init__(self, srate: float, n_bands: int = 5) -> None:
        self.srate = float(srate)
        self.filters, self.weights = design_causal_fb_filters(self.srate, n_bands=n_bands)
        self.n_classes: int = 0
        self.max_train_samples: int = 0
        self._w_bands: list[np.ndarray] = []
        self._proj_templates: list[np.ndarray] = []  # each: (n_cls, n_cls_filters, max_samples)
        self._tp_cumsum: list[np.ndarray] = []  # each: (n_cls, max_samples)
        self._tp_cumsq: list[np.ndarray] = []  # each: (n_cls, max_samples)
        self.train_block_ids: tuple[int, ...] = ()
        self.heldout_block_id: int | None = None

    def fit(
        self,
        train_eeg: np.ndarray,
        *,
        train_block_ids: Sequence[int],
        heldout_block_id: int,
        idx0: int = 0,
        max_window_samples: int | None = None,
    ) -> "EnsembleTRCAScorer":
        """Fit eTRCA strictly on `train_block_ids`, asserting `heldout_block_id` is absent.

        `train_eeg`: shape `(n_ch, n_total_samp, n_train_blocks, n_classes)`.
        Filtering runs causally forward from sample 0 before slicing `[idx0 : idx0 + max_window_samples]`.
        """
        t_ids = tuple(int(b) for b in train_block_ids)
        h_id = int(heldout_block_id)
        if h_id in t_ids:
            raise ValueError(f"BLOCK LEAKAGE VIOLATION: heldout_block_id={h_id} present in train_block_ids={t_ids}")
        arr = np.asarray(train_eeg, dtype=np.float64)
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D training tensor (n_ch, n_samp, n_blk, n_cls), got {arr.shape}")
        if arr.shape[2] != len(t_ids):
            raise ValueError(f"train_eeg has {arr.shape[2]} blocks vs {len(t_ids)} train_block_ids")

        n_ch, n_tot, n_blk, n_cls = arr.shape
        end_idx = n_tot if max_window_samples is None else min(n_tot, int(idx0) + int(max_window_samples))
        eff_max = end_idx - int(idx0)
        if eff_max <= 10:
            raise ValueError(f"Insufficient training window samples: {eff_max}")

        self.n_classes = int(n_cls)
        self.max_train_samples = int(eff_max)
        self.train_block_ids = t_ids
        self.heldout_block_id = h_id
        self._w_bands = []
        self._proj_templates = []
        self._tp_cumsum = []
        self._tp_cumsq = []

        # Causal forward filtering from sample 0 on each training trial
        flat_trials = arr[:, :end_idx, :, :]  # never touches anything past end_idx
        x0 = flat_trials[:, :1, :, :]
        for sos in self.filters:
            zi_u = signal.sosfilt_zi(sos)[:, None, :, None, None]
            zi = zi_u * x0[None, :, :, :, :]
            y_band, _ = signal.sosfilt(sos, flat_trials, axis=1, zi=zi)
            seg_band = y_band[:, idx0:end_idx, :, :]
            w_all, tmpls = _trca_fit_band(seg_band)  # w_all: (n_ch, n_cls), tmpls: (n_cls, n_ch, eff_max)
            # Project each class template through ensemble spatial filter bank W^T -> (n_cls, n_cls, eff_max)
            proj = np.einsum("cf,kct->kft", w_all, tmpls)
            self._w_bands.append(w_all)
            self._proj_templates.append(proj)
            self._tp_cumsum.append(np.cumsum(np.sum(proj, axis=1), axis=1))
            self._tp_cumsq.append(np.cumsum(np.sum(proj * proj, axis=1), axis=1))
        return self

    def new_incremental_state(self, *, channel_demean: bool = False) -> "IncrementalEnsembleTRCAState":
        """Create a fresh O(new samples) incremental pre-projected eTRCA scoring state for one trial."""
        if not self._w_bands:
            raise RuntimeError("EnsembleTRCAScorer must be fitted before creating incremental state.")
        return IncrementalEnsembleTRCAState(self, channel_demean=channel_demean)

    def score_bands(self, band_prefixes: Sequence[np.ndarray]) -> np.ndarray:
        """Score causal band prefixes `(n_ch, eff_n)` against causal prefix `[..., :eff_n]` of templates."""
        if not self._w_bands:
            raise RuntimeError("EnsembleTRCAScorer must be fitted before scoring.")
        eff_n = min(int(band_prefixes[0].shape[1]), self.max_train_samples)
        scores = np.zeros(self.n_classes, dtype=np.float64)
        for m, seg in enumerate(band_prefixes):
            w_all = self._w_bands[m]
            tp = self._proj_templates[m][:, :, :eff_n]
            tp_c = tp - np.mean(tp, axis=(1, 2), keepdims=True)
            tp_n = np.sqrt(np.sum(tp_c * tp_c, axis=(1, 2))) + 1e-12

            y_test = w_all.T @ seg[:, :eff_n]
            yc = y_test - float(np.mean(y_test))
            yn = float(np.sqrt(np.sum(yc * yc)))
            if yn > 1e-12:
                r_vec = np.tensordot(tp_c, yc, axes=([1, 2], [0, 1])) / (tp_n * yn)
            else:
                r_vec = np.zeros(self.n_classes, dtype=np.float64)
            scores += self.weights[m] * r_vec
        return scores


class IncrementalEnsembleTRCAState:
    """Exact O(new samples) incremental pre-projected LOBO eTRCA scorer for streaming 100-ms packets.

    Maintains per-band running channel sums, projected sums / sum-of-squares, and chunked dot products
    against pre-projected templates. Computes exact Pearson correlation across `[0, n_samples)` using
    algebraic centering identities (with optional exact algebraic channel-demeaning over the prefix),
    matching full-prefix `EnsembleTRCAScorer.score_bands` to machine precision without re-projecting
    historical samples.
    """

    def __init__(self, scorer: EnsembleTRCAScorer, *, channel_demean: bool = False) -> None:
        self.scorer = scorer
        self.channel_demean = bool(channel_demean)
        self.n_bands = len(scorer._w_bands)
        self.n_classes = scorer.n_classes
        self.n_filters = int(scorer._w_bands[0].shape[1])
        self.max_samples = scorer.max_train_samples
        self.n_samples: int = 0
        self._chan_sum: list[np.ndarray] = [
            np.zeros(int(w.shape[0]), dtype=np.float64) for w in scorer._w_bands
        ]
        self._y_sum: list[float] = [0.0 for _ in range(self.n_bands)]
        self._y_sq: list[float] = [0.0 for _ in range(self.n_bands)]
        self._dot: list[np.ndarray] = [
            np.zeros(self.n_classes, dtype=np.float64) for _ in range(self.n_bands)
        ]
        self._tp_f_sum: list[np.ndarray] = [
            np.zeros((self.n_classes, self.n_filters), dtype=np.float64) for _ in range(self.n_bands)
        ]
        self._last_scores: np.ndarray = np.zeros(self.n_classes, dtype=np.float64)

    def push_band_packets(self, band_pkts: Sequence[np.ndarray]) -> np.ndarray:
        """Ingest ONLY newly arrived `(n_ch, n_new)` packets per band and return exact prefix scores."""
        if len(band_pkts) != self.n_bands:
            raise ValueError(f"Expected {self.n_bands} band packets, got {len(band_pkts)}")
        n_new = int(band_pkts[0].shape[1])
        remain = self.max_samples - self.n_samples
        take = max(0, min(n_new, remain))
        if take > 0:
            t0 = self.n_samples
            t1 = t0 + take
            for m, pkt in enumerate(band_pkts):
                seg = np.asarray(pkt[:, :take], dtype=np.float64)
                w_all = self.scorer._w_bands[m]
                tp_slice = self.scorer._proj_templates[m][:, :, t0:t1]
                dy = w_all.T @ seg
                self._chan_sum[m] += np.sum(seg, axis=1)
                self._y_sum[m] += float(np.sum(dy))
                self._y_sq[m] += float(np.sum(dy * dy))
                self._dot[m] += np.tensordot(tp_slice, dy, axes=([1, 2], [0, 1]))
                if self.channel_demean:
                    self._tp_f_sum[m] += np.sum(tp_slice, axis=2)
            self.n_samples = t1

        eff_n = self.n_samples
        if eff_n == 0:
            return np.zeros(self.n_classes, dtype=np.float64)

        inv_m = 1.0 / float(self.n_filters * eff_n)
        scores = np.zeros(self.n_classes, dtype=np.float64)
        for m in range(self.n_bands):
            s_tp = self.scorer._tp_cumsum[m][:, eff_n - 1]
            q_tp = self.scorer._tp_cumsq[m][:, eff_n - 1]
            var_tp = np.maximum(0.0, q_tp - (s_tp * s_tp) * inv_m)
            tp_n = np.sqrt(var_tp) + 1e-12

            s_y = self._y_sum[m]
            q_y = self._y_sq[m]
            num = self._dot[m] - (s_tp * s_y) * inv_m
            var_y = q_y - (s_y * s_y) * inv_m

            if self.channel_demean:
                mu_x = self._chan_sum[m] / float(eff_n)
                c_vec = self.scorer._w_bands[m].T @ mu_x
                b_vec = c_vec - float(np.mean(c_vec))
                num = num - (self._tp_f_sum[m] @ b_vec)
                var_y = var_y - float(eff_n) * float(np.sum(b_vec * b_vec))

            var_y = max(0.0, float(var_y))
            yn = math.sqrt(var_y)
            if yn > 1e-12:
                r_vec = num / (tp_n * yn)
            else:
                r_vec = np.zeros(self.n_classes, dtype=np.float64)
            scores += self.scorer.weights[m] * r_vec

        self._last_scores = scores
        return scores.copy()



def estimate_causal_aperiodic_1f(
    eeg_causal_segment: np.ndarray,
    srate: float,
    f_range_hz: tuple[float, float] = (2.0, 40.0),
    exclude_bands_hz: Sequence[tuple[float, float]] = ((7.5, 13.0), (15.5, 22.5), (23.5, 33.5)),
) -> dict[str, float]:
    """Estimate aperiodic `1/f^chi` spectral exponent causally on occipital-parietal EEG (`L2 -> L4`, H2).

    `eeg_causal_segment`: `(n_ch, n_samples)` or `(n_samples,)` containing ONLY past/pre-trial samples
    (`t <= t_now`). Comb-masks narrowband alpha and SSVEP fundamental/harmonic bands before fitting
    `log10(PSD) = offset - exponent * log10(f)`. Higher positive `exponent` indicates steeper `1/f`
    roll-off (shift toward increased inhibition / reduced cortical arousal).
    """
    x = np.asarray(eeg_causal_segment, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    n_samp = x.shape[1]
    if n_samp < max(32, int(0.5 * srate)):
        return {"exponent": float("nan"), "offset": float("nan"), "r2": float("nan")}
    nperseg = min(n_samp, int(round(2.0 * srate)))
    freqs, psd = signal.welch(x, fs=float(srate), window="hann", nperseg=nperseg, axis=1)
    mean_psd = np.mean(psd, axis=0)

    mask = (freqs >= f_range_hz[0]) & (freqs <= f_range_hz[1]) & (mean_psd > 1e-20)
    for lo, hi in exclude_bands_hz:
        mask &= ~((freqs >= lo) & (freqs <= hi))
    if int(np.sum(mask)) < 5:
        return {"exponent": float("nan"), "offset": float("nan"), "r2": float("nan")}

    log_f = np.log10(freqs[mask])
    log_p = np.log10(mean_psd[mask])
    # Linear OLS: log_p = b0 + b1 * log_f, where exponent = -b1
    f_mean = float(np.mean(log_f))
    p_mean = float(np.mean(log_p))
    df = log_f - f_mean
    dp = log_p - p_mean
    denom = float(np.sum(df * df))
    if denom <= 1e-12:
        return {"exponent": float("nan"), "offset": float("nan"), "r2": float("nan")}
    b1 = float(np.sum(df * dp)) / denom
    b0 = p_mean - b1 * f_mean
    pred = b0 + b1 * log_f
    ss_res = float(np.sum((log_p - pred) ** 2))
    ss_tot = float(np.sum(dp * dp)) + 1e-12
    return {
        "exponent": round(-b1, 6),
        "offset": round(b0, 6),
        "r2": round(max(0.0, 1.0 - ss_res / ss_tot), 6),
    }


def score_confidence_metrics(scores: np.ndarray, softmax_beta: float = 12.0) -> dict[str, Any]:
    """Compute top-1 prediction, normalized top-1/top-2 margin, and normalized softmax entropy."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    k = s.size
    if k < 2:
        return {"top1": 0, "margin": 1.0, "prob_margin": 1.0, "norm_entropy": 0.0, "top1_prob": 1.0}
    order = np.argsort(s)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    s1, s2 = float(s[top1]), float(s[top2])
    norm_margin = (s1 - s2) / (abs(s1) + abs(s2) + 1e-9)

    z = softmax_beta * (s - s1)
    exp_z = np.exp(np.clip(z, -60.0, 0.0))
    probs = exp_z / np.sum(exp_z)
    ent = -float(np.sum(probs * np.log(probs + 1e-15))) / math.log(k)
    return {
        "top1": top1,
        "top1_score": s1,
        "top2_score": s2,
        "margin": float(norm_margin),
        "prob_margin": float(probs[top1] - probs[top2]),
        "norm_entropy": float(np.clip(ent, 0.0, 1.0)),
        "top1_prob": float(probs[top1]),
    }


@dataclass(frozen=True)
class ControllerPolicy:
    """Thresholds governing dynamic early stopping and safe abstention."""

    commit_margin_thr: float = 0.08
    commit_max_entropy: float = 0.88
    abstain_min_margin_at_tmax: float = 0.03
    abstain_max_entropy_at_tmax: float = 0.96
    vigilance_max_risk: float = 1.0  # < 1.0 activates causal vigilance/1/f abstention gate
    softmax_beta: float = 12.0
    packet_grid_s: tuple[float, ...] = DEFAULT_PACKET_GRID_S
    stim_onset_s: float = 0.50
    latency_floor_s: float = VISUAL_LATENCY_FLOOR_S
    gaze_shift_s: float = DEFAULT_GAZE_SHIFT_S


@dataclass
class PacketLatencyProfiler:
    """Wall-clock CPU packet latency profiler (`p50 / p95 / p99 ms` per `100 ms` packet)."""

    packet_durations_ms: list[float] = field(default_factory=list)

    def record_ns(self, elapsed_ns: int) -> None:
        self.packet_durations_ms.append(float(elapsed_ns) * 1e-6)

    def summary(self, budget_p95_ms: float = 100.0) -> dict[str, Any]:
        if not self.packet_durations_ms:
            return {"n_packets": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "passes_budget": True}
        arr = np.asarray(self.packet_durations_ms, dtype=np.float64)
        p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
        return {
            "n_packets": int(arr.size),
            "mean_ms": round(float(np.mean(arr)), 4),
            "p50_ms": round(float(p50), 4),
            "p95_ms": round(float(p95), 4),
            "p99_ms": round(float(p99), 4),
            "max_ms": round(float(np.max(arr)), 4),
            "budget_p95_ms": budget_p95_ms,
            "passes_budget": bool(p95 < budget_p95_ms),
        }


@dataclass
class PacketDecision:
    t_s: float
    action: str  # "EXTEND" | "COMMIT" | "ABSTAIN"
    predicted_target: int | None
    margin: float
    norm_entropy: float
    top1_prob: float
    vigilance_risk: float
    aperiodic_1f_exponent: float | None
    packet_latency_ms: float


class DynamicSSVEPController:
    """Strictly causal `100 ms` packet-by-packet SSVEP controller."""

    def __init__(
        self,
        scorer: FBCCAScorer | EnsembleTRCAScorer,
        policy: ControllerPolicy | None = None,
    ) -> None:
        self.scorer = scorer
        self.policy = policy or ControllerPolicy()

    def decide_at_time(
        self,
        trial_eeg: np.ndarray,
        t_now_s: float,
        *,
        vigilance_risk: float | None = None,
        compute_aperiodic_1f: bool = False,
    ) -> PacketDecision:
        """Evaluate causal prefix up to `t_now_s` ONLY (`trial_eeg[:, :idx_end]`).

        Never reads any sample at index `>= idx_end`. Identical bit-for-bit to sequential packet
        streaming up to `t_now_s`.
        """
        srate = self.scorer.srate
        idx0 = int(round((self.policy.stim_onset_s + self.policy.latency_floor_s) * srate))
        idx_end = int(round((self.policy.stim_onset_s + self.policy.latency_floor_s + float(t_now_s)) * srate))
        if idx_end > trial_eeg.shape[1]:
            raise ValueError(f"Requested t_now_s={t_now_s} needs {idx_end} samples; trial has {trial_eeg.shape[1]}")

        t0_ns = time.perf_counter_ns()
        # HARD CAUSAL SLICE: slice strictly to [:idx_end] before any filtering or feature extraction
        causal_raw = np.asarray(trial_eeg[:, :idx_end], dtype=np.float64)

        ap_exp: float | None = None
        if compute_aperiodic_1f:
            # Estimate strictly on causal pre-stimulus prefix [:idx0] if >= 0.5 s, else causal [:idx_end]
            pre_end = idx0 if idx0 >= int(round(0.5 * srate)) else idx_end
            ap = estimate_causal_aperiodic_1f(causal_raw[:, :pre_end], srate=srate)
            ap_exp = ap["exponent"] if math.isfinite(ap["exponent"]) else None

        eff_risk = float(vigilance_risk) if vigilance_risk is not None else 0.0
        state = CausalFilterBankState(self.scorer.filters, causal_raw.shape[0], causal_raw[:, :1])
        # Stream strictly forward in packet steps matching run_trial
        grid = [t for t in self.policy.packet_grid_s if t <= t_now_s + 1e-9]
        if not grid or abs(grid[-1] - t_now_s) > 1e-6:
            grid = [g for g in grid if g < t_now_s - 1e-9] + [float(t_now_s)]

        cursor = 0
        band_full: list[np.ndarray] = []
        for g_t in grid:
            step_end = int(round((self.policy.stim_onset_s + self.policy.latency_floor_s + g_t) * srate))
            band_full = state.push_packet(causal_raw[:, cursor:step_end])
            cursor = step_end

        band_stim = [b[:, idx0:idx_end] for b in band_full]
        scores = self.scorer.score_bands(band_stim)
        conf = score_confidence_metrics(scores, softmax_beta=self.policy.softmax_beta)

        t_max = max(self.policy.packet_grid_s)
        is_final = t_now_s >= t_max - 1e-9
        vig_ok = eff_risk <= self.policy.vigilance_max_risk
        if not is_final:
            if vig_ok and conf["margin"] >= self.policy.commit_margin_thr and conf["norm_entropy"] <= self.policy.commit_max_entropy:
                action = "COMMIT"
                pred: int | None = int(conf["top1"])
            else:
                action = "EXTEND"
                pred = None
        else:
            if (
                vig_ok
                and conf["margin"] >= self.policy.abstain_min_margin_at_tmax
                and conf["norm_entropy"] <= self.policy.abstain_max_entropy_at_tmax
            ):
                action = "COMMIT"
                pred = int(conf["top1"])
            else:
                action = "ABSTAIN"
                pred = None
        elapsed_ms = (time.perf_counter_ns() - t0_ns) * 1e-6
        return PacketDecision(
            t_s=round(float(t_now_s), 4),
            action=action,
            predicted_target=pred,
            margin=conf["margin"],
            norm_entropy=conf["norm_entropy"],
            top1_prob=conf["top1_prob"],
            vigilance_risk=eff_risk,
            aperiodic_1f_exponent=ap_exp,
            packet_latency_ms=elapsed_ms,
        )

    def run_trial(
        self,
        trial_eeg: np.ndarray,
        *,
        vigilance_risk: float | None = None,
        compute_aperiodic_1f: bool = False,
        profiler: PacketLatencyProfiler | None = None,
    ) -> dict[str, Any]:
        """Stream a single trial in causal `100 ms` packets until `COMMIT` or `ABSTAIN` at `t_max`."""
        srate = self.scorer.srate
        n_ch, n_tot = trial_eeg.shape
        idx0 = int(round((self.policy.stim_onset_s + self.policy.latency_floor_s) * srate))

        # Determine valid causal packet grid bounded by actual recording length (e.g. BETA S1-S15 2s = 750 samples)
        valid_grid = [
            t
            for t in self.policy.packet_grid_s
            if int(round((self.policy.stim_onset_s + self.policy.latency_floor_s + t) * srate)) <= n_tot
        ]
        if not valid_grid:
            max_avail_t = max(0.2, (n_tot - idx0) / srate)
            valid_grid = [round(max_avail_t, 3)]
        t_max_eff = valid_grid[-1]

        ap_exp: float | None = None
        if compute_aperiodic_1f and idx0 >= int(round(0.5 * srate)):
            ap = estimate_causal_aperiodic_1f(trial_eeg[:, :idx0], srate=srate)
            ap_exp = ap["exponent"] if math.isfinite(ap["exponent"]) else None

        eff_risk = float(vigilance_risk) if vigilance_risk is not None else 0.0
        vig_ok = eff_risk <= self.policy.vigilance_max_risk

        state = CausalFilterBankState(self.scorer.filters, n_ch, trial_eeg[:, :1])
        cursor = 0
        trajectory: list[PacketDecision] = []
        final_dec: PacketDecision | None = None

        for g_t in valid_grid:
            step_end = int(round((self.policy.stim_onset_s + self.policy.latency_floor_s + g_t) * srate))
            t0_ns = time.perf_counter_ns()
            pkt = np.asarray(trial_eeg[:, cursor:step_end], dtype=np.float64)
            band_full = state.push_packet(pkt)
            cursor = step_end

            band_stim = [b[:, idx0:step_end] for b in band_full]
            scores = self.scorer.score_bands(band_stim)
            conf = score_confidence_metrics(scores, softmax_beta=self.policy.softmax_beta)

            is_final = g_t >= t_max_eff - 1e-9
            if not is_final:
                if vig_ok and conf["margin"] >= self.policy.commit_margin_thr and conf["norm_entropy"] <= self.policy.commit_max_entropy:
                    action = "COMMIT"
                    pred: int | None = int(conf["top1"])
                else:
                    action = "EXTEND"
                    pred = None
            else:
                if (
                    vig_ok
                    and conf["margin"] >= self.policy.abstain_min_margin_at_tmax
                    and conf["norm_entropy"] <= self.policy.abstain_max_entropy_at_tmax
                ):
                    action = "COMMIT"
                    pred = int(conf["top1"])
                else:
                    action = "ABSTAIN"
                    pred = None
            dt_ns = time.perf_counter_ns() - t0_ns
            if profiler is not None:
                profiler.record_ns(dt_ns)

            dec = PacketDecision(
                t_s=round(float(g_t), 4),
                action=action,
                predicted_target=pred,
                margin=conf["margin"],
                norm_entropy=conf["norm_entropy"],
                top1_prob=conf["top1_prob"],
                vigilance_risk=eff_risk,
                aperiodic_1f_exponent=ap_exp,
                packet_latency_ms=dt_ns * 1e-6,
            )
            trajectory.append(dec)
            if action in ("COMMIT", "ABSTAIN"):
                final_dec = dec
                break

        assert final_dec is not None
        return {
            "final_action": final_dec.action,
            "predicted_target": final_dec.predicted_target,
            "stop_time_s": final_dec.t_s,
            "final_margin": final_dec.margin,
            "final_norm_entropy": final_dec.norm_entropy,
            "final_top1_prob": final_dec.top1_prob,
            "aperiodic_1f_exponent": ap_exp,
            "n_packets_evaluated": len(trajectory),
            "trajectory": trajectory,
        }
