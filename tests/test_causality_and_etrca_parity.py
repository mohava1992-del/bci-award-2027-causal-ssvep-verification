"""Standalone causality and incremental eTRCA parity tests for the public verification bundle."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vigilance_bci.dynamic_ssvep import (
    DEFAULT_PACKET_GRID_S,
    CausalFilterBankState,
    ControllerPolicy,
    DynamicSSVEPController,
    EnsembleTRCAScorer,
    FBCCAScorer,
    IncrementalEnsembleTRCAState,
    PacketLatencyProfiler,
    dynamic_wolpaw_itr_bpm,
    estimate_causal_aperiodic_1f,
)


def _make_synthetic_ssvep_dataset(
    n_ch: int = 9,
    srate: float = 250.0,
    dur_s: float = 3.0,
    n_blocks: int = 4,
    freqs_hz: tuple[float, ...] = (8.0, 10.0, 12.0, 14.0),
    snr_amp: float = 2.5,
    seed: int = 20261218,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_samp = int(round(dur_s * srate))
    t = np.arange(n_samp, dtype=np.float64) / srate
    n_cls = len(freqs_hz)
    data = rng.normal(0.0, 1.0, size=(n_ch, n_samp, n_blocks, n_cls))
    spatial = np.linspace(0.6, 1.3, n_ch)[:, None]
    onset_idx = int(round(0.63 * srate))
    for k, f in enumerate(freqs_hz):
        wave = snr_amp * (np.sin(2.0 * np.pi * f * t) + 0.45 * np.sin(2.0 * np.pi * 2.0 * f * t))
        wave[:onset_idx] = 0.0
        for b in range(n_blocks):
            data[:, :, b, k] += spatial * wave[None, :]
    return data, np.asarray(freqs_hz, dtype=np.float64)


def test_future_perturbation_invariance_fbcca_and_etrca() -> None:
    srate = 250.0
    data, freqs = _make_synthetic_ssvep_dataset(srate=srate)
    fb_scorer = FBCCAScorer(freqs, srate=srate)
    policy = ControllerPolicy(commit_margin_thr=0.10, abstain_min_margin_at_tmax=0.03)
    ctrl_fb = DynamicSSVEPController(fb_scorer, policy=policy)

    idx0 = int(round((policy.stim_onset_s + policy.latency_floor_s) * srate))
    max_win = int(round(2.0 * srate))
    trca_scorer = EnsembleTRCAScorer(srate=srate).fit(
        data[:, :, [0, 1, 2], :],
        train_block_ids=[0, 1, 2],
        heldout_block_id=3,
        idx0=idx0,
        max_window_samples=max_win,
    )
    ctrl_trca = DynamicSSVEPController(trca_scorer, policy=policy)

    clean_trial = data[:, :, 3, 2].copy()
    for t_now in (0.5, 0.8, 1.1, 1.5):
        cutoff = int(round((policy.stim_onset_s + policy.latency_floor_s + t_now) * srate))
        corrupted = clean_trial.copy()
        corrupted[:, cutoff:] = 1.0e6 * ((-1.0) ** np.arange(corrupted.shape[1] - cutoff))

        for ctrl in (ctrl_fb, ctrl_trca):
            d_clean = ctrl.decide_at_time(clean_trial, t_now, compute_aperiodic_1f=True)
            d_dirty = ctrl.decide_at_time(corrupted, t_now, compute_aperiodic_1f=True)
            assert d_clean.action == d_dirty.action
            assert d_clean.predicted_target == d_dirty.predicted_target
            assert d_clean.margin == d_dirty.margin
            assert d_clean.norm_entropy == d_dirty.norm_entropy
            assert d_clean.top1_prob == d_dirty.top1_prob
            assert d_clean.aperiodic_1f_exponent == d_dirty.aperiodic_1f_exponent


def test_etrca_rejects_heldout_block_leakage_and_ignores_heldout_corruption() -> None:
    srate = 250.0
    data, _ = _make_synthetic_ssvep_dataset(srate=srate)

    with pytest.raises(ValueError, match="BLOCK LEAKAGE VIOLATION"):
        EnsembleTRCAScorer(srate=srate).fit(
            data[:, :, [0, 1, 2], :],
            train_block_ids=[0, 1, 2],
            heldout_block_id=2,
            idx0=158,
            max_window_samples=500,
        )

    data_corrupted_holdout = data.copy()
    data_corrupted_holdout[:, :, 3, :] = 1.0e6
    m1 = EnsembleTRCAScorer(srate=srate).fit(
        data[:, :, [0, 1, 2], :], train_block_ids=[0, 1, 2], heldout_block_id=3, idx0=158, max_window_samples=500
    )
    m2 = EnsembleTRCAScorer(srate=srate).fit(
        data_corrupted_holdout[:, :, [0, 1, 2], :],
        train_block_ids=[0, 1, 2],
        heldout_block_id=3,
        idx0=158,
        max_window_samples=500,
    )
    probe = data[:, :, 3, 1]
    d1 = DynamicSSVEPController(m1).decide_at_time(probe, 1.0)
    d2 = DynamicSSVEPController(m2).decide_at_time(probe, 1.0)
    assert d1.margin == d2.margin
    assert d1.predicted_target == d2.predicted_target == 1


def test_commit_early_stop_safe_abstain_and_packet_latency_budget() -> None:
    srate = 250.0
    data, freqs = _make_synthetic_ssvep_dataset(srate=srate, snr_amp=3.5)
    scorer = FBCCAScorer(freqs, srate=srate)
    policy = ControllerPolicy(
        commit_margin_thr=0.12,
        commit_max_entropy=0.92,
        abstain_min_margin_at_tmax=0.10,
        abstain_max_entropy_at_tmax=0.92,
        vigilance_max_risk=0.70,
    )
    ctrl = DynamicSSVEPController(scorer, policy=policy)
    prof = PacketLatencyProfiler()

    res_hi = ctrl.run_trial(data[:, :, 0, 3], vigilance_risk=0.20, compute_aperiodic_1f=True, profiler=prof)
    assert res_hi["final_action"] == "COMMIT"
    assert res_hi["predicted_target"] == 3
    assert res_hi["stop_time_s"] < 2.0

    res_collapse = ctrl.run_trial(data[:, :, 0, 3], vigilance_risk=0.95, profiler=prof)
    assert res_collapse["final_action"] == "ABSTAIN"
    assert res_collapse["predicted_target"] is None
    assert res_collapse["stop_time_s"] == 2.0

    flat = np.zeros_like(data[:, :, 0, 0])
    res_flat = ctrl.run_trial(flat, vigilance_risk=0.10, profiler=prof)
    assert res_flat["final_action"] == "ABSTAIN"
    assert res_flat["predicted_target"] is None

    lat = prof.summary(budget_p95_ms=100.0)
    assert lat["n_packets"] >= 3
    assert lat["passes_budget"] is True
    assert lat["p95_ms"] < 100.0

    itr_summary = dynamic_wolpaw_itr_bpm(
        committed_mask=[True, True, False],
        correct_mask=[True, True, False],
        stop_times_s=[0.7, 0.8, 2.0],
        n_classes=40,
        gaze_shift_s=0.5,
    )
    assert itr_summary["n_abstained"] == 1
    assert itr_summary["committed_acc_pct"] == 100.0
    assert itr_summary["overall_wrong_command_pct"] == 0.0
    assert itr_summary["itr_bpm"] > 0.0


def test_causal_comb_masked_aperiodic_1f_recovers_slope() -> None:
    rng = np.random.default_rng(42)
    srate = 500.0
    n_samp = 2000
    freqs = np.fft.rfftfreq(n_samp, d=1.0 / srate)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(4, freqs.size))

    sigs = {}
    for label, chi in (("alert", 0.8), ("drowsy", 2.0)):
        amp = np.zeros_like(freqs)
        amp[1:] = freqs[1:] ** (-0.5 * chi)
        spec = amp[None, :] * np.exp(1j * phases)
        x = np.fft.irfft(spec, n=n_samp, axis=1)
        t = np.arange(n_samp) / srate
        x += 2.0 * np.sin(2.0 * np.pi * 10.0 * t)[None, :]
        sigs[label] = estimate_causal_aperiodic_1f(x, srate=srate)

    assert math.isfinite(sigs["alert"]["exponent"])
    assert math.isfinite(sigs["drowsy"]["exponent"])
    assert sigs["drowsy"]["exponent"] > sigs["alert"]["exponent"] + 0.6


def test_incremental_etrca_exact_parity_and_future_shock_invariance() -> None:
    srate = 250.0
    data, _ = _make_synthetic_ssvep_dataset(srate=srate)
    policy = ControllerPolicy()
    idx0 = int(round((policy.stim_onset_s + policy.latency_floor_s) * srate))
    max_win = int(round(max(DEFAULT_PACKET_GRID_S) * srate))

    scorer = EnsembleTRCAScorer(srate=srate).fit(
        data[:, :, [0, 1, 2], :],
        train_block_ids=[0, 1, 2],
        heldout_block_id=3,
        idx0=idx0,
        max_window_samples=max_win,
    )
    clean_trial = data[:, :, 3, 2].copy()

    inc_state = scorer.new_incremental_state(channel_demean=False)
    assert isinstance(inc_state, IncrementalEnsembleTRCAState)
    inc_demean_state = scorer.new_incremental_state(channel_demean=True)
    fb_state = CausalFilterBankState(scorer.filters, clean_trial.shape[0], clean_trial[:, :1])

    cursor = 0
    stim_cursor = idx0
    max_abs_diff = 0.0
    max_abs_diff_demean = 0.0
    assert len(DEFAULT_PACKET_GRID_S) == 16

    for g_t in DEFAULT_PACKET_GRID_S:
        step_end = int(round((policy.stim_onset_s + policy.latency_floor_s + g_t) * srate))
        band_full = fb_state.push_packet(clean_trial[:, cursor:step_end])
        cursor = step_end

        band_pkts = [b[:, stim_cursor:step_end] for b in band_full]
        band_prefixes = [b[:, idx0:step_end] for b in band_full]
        stim_cursor = step_end

        s_inc = inc_state.push_band_packets(band_pkts)
        s_full = scorer.score_bands(band_prefixes)
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(s_inc - s_full))))

        s_inc_dm = inc_demean_state.push_band_packets(band_pkts)
        s_full_dm = np.zeros(scorer.n_classes, dtype=np.float64)
        eff_n = band_prefixes[0].shape[1]
        for m, seg in enumerate(band_prefixes):
            w_all = scorer._w_bands[m]
            tp = scorer._proj_templates[m][:, :, :eff_n]
            tp_c = tp - np.mean(tp, axis=(1, 2), keepdims=True)
            tp_n = np.sqrt(np.sum(tp_c * tp_c, axis=(1, 2))) + 1e-12
            seg_dm = seg - np.mean(seg, axis=1, keepdims=True)
            y_test = w_all.T @ seg_dm
            yc = y_test - float(np.mean(y_test))
            yn = float(np.sqrt(np.sum(yc * yc)))
            if yn > 1e-12:
                s_full_dm += scorer.weights[m] * (np.tensordot(tp_c, yc, axes=([1, 2], [0, 1])) / (tp_n * yn))
        max_abs_diff_demean = max(max_abs_diff_demean, float(np.max(np.abs(s_inc_dm - s_full_dm))))

        shocked = clean_trial.copy()
        shocked[:, step_end:] = 1.0e6 * ((-1.0) ** np.arange(shocked.shape[1] - step_end))
        fb_shock = CausalFilterBankState(scorer.filters, shocked.shape[0], shocked[:, :1])
        inc_shock = scorer.new_incremental_state(channel_demean=False)
        c_sh, sc_sh = 0, idx0
        s_inc_shock = None
        for gt_sh in DEFAULT_PACKET_GRID_S:
            if gt_sh > g_t + 1e-9:
                break
            se_sh = int(round((policy.stim_onset_s + policy.latency_floor_s + gt_sh) * srate))
            bf_sh = fb_shock.push_packet(shocked[:, c_sh:se_sh])
            c_sh = se_sh
            s_inc_shock = inc_shock.push_band_packets([b[:, sc_sh:se_sh] for b in bf_sh])
            sc_sh = se_sh
        assert s_inc_shock is not None
        assert np.array_equal(s_inc, s_inc_shock)

    assert max_abs_diff < 1e-10
    assert max_abs_diff_demean < 1e-10
