"""
Estimate where sEMG t=0 falls on the audio/video clock by cross-correlating the sEMG activation
envelope with the audio loudness envelope (laryngeal activity tracks phonation loudness).

    audio_time = emg_time + offset_s

This is an ESTIMATE. Always look at the plot. Much better: put a deliberate sync event in every
recording (e.g. clap / sharp cough at the start, visible in audio AND as a big sEMG transient) and use that.
Output columns: offset_s, peak_corr, prominence (peak minus best peak >2 s away), usable (bool).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


def to_grid(t: np.ndarray, x: np.ndarray, fs: float, smooth_s: float = 0.15):
    """Mean-bin onto a regular grid, smooth, z-score. t starts at 0 (grid index 0 == t=0)."""
    n = int(np.floor(t[-1] * fs)) + 1
    idx = np.clip((t * fs).astype(int), 0, n - 1)
    s = np.bincount(idx, weights=x, minlength=n)
    c = np.bincount(idx, minlength=n)
    g = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    g = pd.Series(g).interpolate(limit_direction="both").to_numpy()
    g = gaussian_filter1d(g, smooth_s * fs)
    return (g - g.mean()) / (g.std() + 1e-12)


def lagged_corr(a: np.ndarray, e: np.ndarray, fs: float, max_off_s: float, min_overlap_s: float):
    """corr[k] for offset k/fs : compare e[i] with a[i+k]."""
    ks = np.arange(-int(max_off_s * fs), int(max_off_s * fs) + 1)
    out = np.full(len(ks), np.nan)
    for j, k in enumerate(ks):
        i0, i1 = max(0, -k), min(len(e), len(a) - k)
        if (i1 - i0) / fs < min_overlap_s:
            continue
        x, y = e[i0:i1], a[i0 + k:i1 + k]
        if x.std() > 0 and y.std() > 0:
            out[j] = np.corrcoef(x, y)[0, 1]
    return ks / fs, out


def estimate_offset(audio_t, audio_rms, emg_t, emg_env, fs=20.0, max_off_s=60.0, min_overlap_s=10.0):
    a = to_grid(np.asarray(audio_t), np.log(np.asarray(audio_rms) + 1e-6), fs)
    e = to_grid(np.asarray(emg_t), np.log(np.asarray(emg_env) + 1e-6), fs)
    offs, c = lagged_corr(a, e, fs, max_off_s, min_overlap_s)
    if np.all(np.isnan(c)):
        return dict(offset_s=np.nan, peak_corr=np.nan, prominence=np.nan, usable=False), offs, c
    j = np.nanargmax(c)
    far = np.abs(offs - offs[j]) > 2.0
    second = np.nanmax(c[far]) if np.any(far & ~np.isnan(c)) else np.nan
    res = dict(offset_s=float(offs[j]), peak_corr=float(c[j]), prominence=float(c[j] - second),
               usable=bool(c[j] > 0.3 and (c[j] - second) > 0.1))
    return res, offs, c


def run_sync(manifest: pd.DataFrame, out_dir: str | Path, max_off_s: float = 60.0) -> pd.DataFrame:
    out = Path(out_dir)
    (out / "sync").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in manifest[manifest.status == "complete"].itertuples():
        stem = f"{r.participant}{r.trial}_{r.raag}"
        fa = out / "audio" / "frames" / f"{stem}_frames.csv.gz"
        fe = out / "semg" / "processed" / f"{r.emg_folder}.csv.gz"
        if not (fa.exists() and fe.exists()):
            continue
        A, E = pd.read_csv(fa), pd.read_csv(fe)
        res, offs, c = estimate_offset(A.time_s.to_numpy(), A.rms.to_numpy(),
                                       E.time_s.to_numpy(), E.envelope.to_numpy(), max_off_s=max_off_s)
        res.update(session_key=r.session_key, audio_dur_s=A.time_s.iloc[-1], emg_dur_s=E.time_s.iloc[-1])
        rows.append(res)
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(offs, c); ax.axvline(res["offset_s"], color="r", ls="--")
        ax.set(title=f"{stem}: best offset {res['offset_s']:.2f}s, r={res['peak_corr']:.2f}, "
                     f"{'usable' if res['usable'] else 'NOT reliable'}",
               xlabel="offset (s):  audio_time = emg_time + offset", ylabel="corr")
        fig.tight_layout(); fig.savefig(out / "sync" / f"{stem}_sync.png", dpi=100); plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sync" / "sync_estimates.csv", index=False)
    return df
