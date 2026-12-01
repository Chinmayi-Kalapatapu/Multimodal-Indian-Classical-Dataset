"""Windowed and trial-level sEMG features."""
from __future__ import annotations
from typing import Dict, List

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from .config import Config
from .preprocess import Processed


# ---------------------------------------------------------------- windowed features
def window_features(p: Processed, cfg: Config) -> pd.DataFrame:
    """One row per window: time-domain + spectral features. Vectorised."""
    fs = p.fs
    w, h = int(cfg.win_s * fs), int(cfg.hop_s * fs)
    x = p.clean
    if len(x) < w:
        return pd.DataFrame()
    W = sliding_window_view(x, w)[::h]
    M = sliding_window_view(p.mask.astype(float), w)[::h].mean(axis=1)
    starts = np.arange(0, len(x) - w + 1, h)[: len(W)]

    # --- time domain
    rms = np.sqrt((W ** 2).mean(1))
    mav = np.abs(W).mean(1)
    wl = np.abs(np.diff(W, axis=1)).sum(1)                       # waveform length
    d = cfg.zc_slope_deadband
    s1, s2 = W[:, :-1], W[:, 1:]
    zc = ((s1 * s2 < 0) & (np.abs(s1 - s2) >= d)).sum(1)         # zero crossings
    dx = np.diff(W, axis=1)
    ssc = ((dx[:, :-1] * dx[:, 1:] < 0) &
           ((np.abs(dx[:, :-1]) >= d) | (np.abs(dx[:, 1:]) >= d))).sum(1)  # slope sign changes

    # --- spectral (Hann + zero-pad FFT)
    win = np.hanning(w)
    F = np.fft.rfft(W * win, n=cfg.nfft, axis=1)
    P = (np.abs(F) ** 2)
    f = np.fft.rfftfreq(cfg.nfft, 1 / fs)
    lo, hi = cfg.bandpass_hz
    sel = (f >= lo) & (f <= hi)
    Ps, fs_ = P[:, sel], f[sel]
    tot = Ps.sum(1) + 1e-12
    mnf = (Ps * fs_).sum(1) / tot
    cum = np.cumsum(Ps, axis=1) / tot[:, None]
    mdf = fs_[np.argmax(cum >= 0.5, axis=1)]
    pn = Ps / tot[:, None]
    sent = -(pn * np.log2(pn + 1e-12)).sum(1) / np.log2(Ps.shape[1])   # spectral entropy 0-1

    out = {
        "t_center_s": (starts + w / 2) / fs,
        "rms": rms, "mav": mav, "wl": wl, "zc": zc, "ssc": ssc,
        "mnf": mnf, "mdf": mdf, "spec_entropy": sent,
        "artifact_frac": M,
    }
    for name, b0, b1 in cfg.bands_hz:
        bs = (f >= b0) & (f < b1)
        out[f"bp_{name}"] = P[:, bs].sum(1) / tot
    df = pd.DataFrame(out)
    df["valid"] = df["artifact_frac"] <= cfg.max_window_artifact_frac
    return df


# ---------------------------------------------------------------- bursts
def detect_bursts(t: np.ndarray, rms: np.ndarray, valid: np.ndarray, cfg: Config, ref=None):
    """Relative-threshold activation detection (no rest recording available).

    thr = rest + f * (p95 - rest), rest = p10 of window RMS.  Short gaps merged,
    short bursts dropped.  If you later record a true rest baseline, pass it as
    `rest_override` through Config / run script.
    """
    if ref is not None:                       # (rest, thr) fixed from the WHOLE trial, e.g. for per-segment features
        rest, thr = ref
    else:
        v = rms[valid]
        rest = np.percentile(v, cfg.rest_percentile)
        top = np.percentile(v, cfg.active_percentile)
        thr = rest + cfg.activation_fraction * (top - rest)
    active = (rms > thr) & valid
    dt = np.median(np.diff(t))

    # merge short gaps
    gap = int(round(cfg.merge_gap_s / dt))
    idx = np.where(active)[0]
    bursts: List[tuple] = []
    for i in idx:
        if bursts and i - bursts[-1][1] <= gap + 1:
            bursts[-1][1] = i
        else:
            bursts.append([i, i])
    min_n = max(1, int(round(cfg.min_burst_s / dt)))
    bursts = [(a, b) for a, b in bursts if (b - a + 1) >= min_n]
    return bursts, thr, rest, active


# ---------------------------------------------------------------- trial-level features
def trial_features(p: Processed, win: pd.DataFrame, cfg: Config, ref=None) -> Dict[str, float]:
    f: Dict[str, float] = {}
    dur = len(p.clean) / p.fs
    v = win[win["valid"]]
    f["duration_s"] = dur
    f["valid_window_frac"] = float(win["valid"].mean())
    if len(v) < 5:
        return f

    # amplitude
    r = v["rms"].to_numpy()
    f.update(rms_mean=r.mean(), rms_median=np.median(r), rms_p05=np.percentile(r, 5),
             rms_p95=np.percentile(r, 95), rms_cv=r.std() / r.mean(),
             rms_dyn_range=np.percentile(r, 95) / max(np.percentile(r, 5), 1e-9),
             mav_mean=v["mav"].mean(),
             wl_per_s=v["wl"].mean() / cfg.win_s,
             zc_rate_hz=v["zc"].mean() / cfg.win_s,
             ssc_rate_hz=v["ssc"].mean() / cfg.win_s,
             iemg_per_s=v["mav"].mean())  # mean |x| == integrated |x| per second

    # spectral
    f.update(mnf_median=v["mnf"].median(), mdf_median=v["mdf"].median(),
             mnf_std=v["mnf"].std(), spec_entropy_mean=v["spec_entropy"].mean())
    for name, _, _ in cfg.bands_hz:
        f[f"bp_{name}"] = v[f"bp_{name}"].mean()
    # bursts
    t, rr, vv = win["t_center_s"].to_numpy(), win["rms"].to_numpy(), win["valid"].to_numpy()
    bursts, thr, rest, active = detect_bursts(t, rr, vv, cfg, ref=ref)
    dt = np.median(np.diff(t))
    durs = np.array([(b - a + 1) * dt for a, b in bursts]) if bursts else np.array([])
    ibi = np.array([(bursts[i + 1][0] - bursts[i][1]) * dt for i in range(len(bursts) - 1)]) if len(bursts) > 1 else np.array([])
    f.update(rest_rms=rest, burst_thr_rms=thr,
             duty_cycle=float(active[vv].mean()),
             n_bursts=len(bursts), burst_rate_per_min=len(bursts) / dur * 60,
             burst_dur_mean_s=durs.mean() if len(durs) else np.nan,
             burst_dur_median_s=np.median(durs) if len(durs) else np.nan,
             burst_ibi_mean_s=ibi.mean() if len(ibi) else np.nan)
    # burst-level amplitude vs rest
    if active.any():
        f["active_over_rest_rms"] = float(rr[active & vv].mean() / rest)
    # spectral compression over time, ACTIVE windows only (quiet windows are noise-floor and
    # would dominate the slope).  Theil-Sen = robust.  Treat as indicative only on ~20-30 s trials.
    a = active & vv
    f["mnf_active_median"] = float(np.median(win["mnf"].to_numpy()[a])) if a.any() else np.nan
    if a.sum() >= 30 and np.ptp(t[a]) > 5:
        f["mnf_slope_hz_per_min"] = float(stats.theilslopes(win["mnf"].to_numpy()[a], t[a])[0] * 60)
    return f


def burst_table(p: Processed, win: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    t, rr, vv = win["t_center_s"].to_numpy(), win["rms"].to_numpy(), win["valid"].to_numpy()
    bursts, thr, rest, _ = detect_bursts(t, rr, vv, cfg)
    dt = np.median(np.diff(t))
    rows = []
    for a, b in bursts:
        seg = win.iloc[a:b + 1]
        rows.append(dict(start_s=t[a] - cfg.win_s / 2, end_s=t[b] + cfg.win_s / 2,
                         dur_s=(b - a + 1) * dt, rms_mean=seg["rms"].mean(),
                         rms_peak=seg["rms"].max(), mnf_mean=seg["mnf"].mean()))
    return pd.DataFrame(rows)


def time_normalised_envelope(win: pd.DataFrame, n: int) -> np.ndarray:
    """z-scored window-RMS resampled to n points -> comparable across trials of different length."""
    v = win["rms"].to_numpy()
    x_old = np.linspace(0, 1, len(v))
    y = np.interp(np.linspace(0, 1, n), x_old, v)
    return (y - y.mean()) / (y.std() + 1e-9)
