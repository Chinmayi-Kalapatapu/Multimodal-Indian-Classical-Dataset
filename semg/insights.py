"""Plots + cross-repetition / cross-condition insights."""
from __future__ import annotations
from itertools import combinations
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from .config import Config
from .preprocess import Processed, welch_psd

# features used for group stats / reliability (all rep-comparable, unit-free or per-second)
KEY_FEATURES = ["rms_median", "rms_cv", "rms_dyn_range", "wl_per_s", "zc_rate_hz",
                "mnf_median", "mdf_median", "mnf_slope_hz_per_min",
                "duty_cycle", "burst_rate_per_min", "burst_dur_median_s",
                "bp_low_20_60", "bp_mid_60_120", "bp_high_120_250", "bp_vhigh_250_450"]


# ============================================================ single-trial figure
def plot_trial_overview(p: Processed, win: pd.DataFrame, bursts: pd.DataFrame,
                        thr: float, title: str, path: str, cfg: Config):
    fig, ax = plt.subplots(4, 1, figsize=(13, 13), constrained_layout=True)

    # 1. cleaned signal + artifacts + review events
    ax[0].plot(p.t, p.clean, lw=0.4, color="#1f77b4")
    if p.mask.any():
        ax[0].plot(p.t[p.mask], p.clean[p.mask], ".", color="red", ms=3, label="hard-masked artifact")
    for e in p.review_events:
        ax[0].axvspan(e["start_s"] - .05, e["end_s"] + .05, color="orange", alpha=.25)
    ax[0].plot([], [], color="orange", alpha=.4, lw=6, label="large transient (review vs video)")
    ax[0].set(title=f"{title}\nCleaned sEMG ({p.qc['notch_freqs']} Hz notch + "
                    f"{cfg.bandpass_hz[0]:g}-{cfg.bandpass_hz[1]:g} Hz band-pass)",
              ylabel="ADC counts", xlabel="Time (s)")
    ax[0].legend(loc="upper right")

    # 2. envelope + bursts
    ax[1].plot(win["t_center_s"], win["rms"], color="#2ca02c", label="window RMS")
    ax[1].axhline(thr, ls="--", color="k", lw=.8, label="activation threshold")
    for _, b in bursts.iterrows():
        ax[1].axvspan(b.start_s, b.end_s, color="#2ca02c", alpha=.18)
    ax[1].set(title=f"Muscle activation envelope  ({len(bursts)} bursts)", ylabel="RMS (counts)",
              xlabel="Time (s)")
    ax[1].legend(loc="upper right")

    # 3. spectrogram + MNF / MDF
    f, t, S = signal.spectrogram(p.clean, p.fs, nperseg=256, noverlap=192, nfft=512)
    sel = f <= 450
    im = ax[2].pcolormesh(t, f[sel], 10 * np.log10(S[sel] + 1e-9), shading="auto", cmap="magma")
    ax[2].plot(win["t_center_s"], win["mnf"], color="cyan", lw=.8, label="MNF")
    ax[2].plot(win["t_center_s"], win["mdf"], color="white", lw=.8, ls=":", label="MDF")
    ax[2].set(title="Spectrogram (dB)", ylabel="Hz", xlabel="Time (s)")
    ax[2].legend(loc="upper right")
    fig.colorbar(im, ax=ax[2], pad=0.01)

    # 4. PSD before/after
    f0, p0 = welch_psd(p.raw, p.fs)
    f1, p1 = welch_psd(p.clean, p.fs)
    ax[3].semilogy(f0, p0, label="DC-removed raw", color="#999999")
    ax[3].semilogy(f1, p1, label="cleaned", color="#d62728")
    for nf in p.notch_freqs:
        ax[3].axvline(nf, color="k", ls=":", lw=.7)
    ax[3].set(title=f"Power spectrum  (50 Hz peak ratio {p.qc['mains_ratio_before']:.1f}x raw)",
              xlabel="Hz", ylabel="PSD", xlim=(0, p.fs / 2))
    ax[3].legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================ cross-rep stats
def group_summary(df: pd.DataFrame, feats: List[str] = KEY_FEATURES) -> pd.DataFrame:
    """mean / SD / CV% across repetitions for each participant x raag x task."""
    feats = [f for f in feats if f in df]
    rows = []
    for (par, raag, task), g in df.groupby(["participant", "raag", "task"]):
        row = {"participant": par, "raag": raag, "task": task, "n_reps": len(g)}
        for f in feats:
            m, s = g[f].mean(), g[f].std(ddof=1) if len(g) > 1 else np.nan
            row[f"{f}_mean"], row[f"{f}_sd"] = m, s
            row[f"{f}_cv_pct"] = 100 * s / abs(m) if m and not np.isnan(s) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def icc_oneway(groups) -> float:
    """ICC(1,1) for UNBALANCED designs. groups: list of 1-D arrays (one per condition, >=2 reps each).
    = share of variance that is between-condition rather than between-repetition noise.
    >0.75 good, 0.5-0.75 moderate, <0.5 poor. Can be negative when reps differ more than conditions do."""
    groups = [np.asarray(g, float) for g in groups if len(g) >= 2]
    n = len(groups)
    if n < 2:
        return np.nan
    k = np.array([len(g) for g in groups]); N = k.sum()
    gm = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups) / (n - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - n)
    k0 = (N - (k ** 2).sum() / N) / (n - 1)
    den = msb + (k0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else np.nan


REL_COLS = ["feature", "n_conditions", "n_trials", "icc_1_1", "mean_within_cv_pct"]


def reliability(df: pd.DataFrame, feats: List[str] = KEY_FEATURES) -> pd.DataFrame:
    """Test-retest reliability of each feature across the repeated trials.

    Uses every participant x raag x task condition that has >=2 usable trials (unbalanced designs are fine).
    High ICC + low CV => the feature separates conditions more than it fluctuates between repeats
    (trustworthy model input). Low ICC => mostly trial-to-trial noise."""
    rows = []
    for f in [f for f in feats if f in df]:
        groups = [g.sort_values("rep")[f].dropna().to_numpy()
                  for _, g in df.groupby(["participant", "raag", "task"])]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            continue
        cv = np.mean([100 * g.std(ddof=1) / abs(g.mean()) for g in groups if g.mean() != 0])
        rows.append({"feature": f, "n_conditions": len(groups), "n_trials": int(sum(len(g) for g in groups)),
                     "icc_1_1": icc_oneway(groups), "mean_within_cv_pct": cv})
    out = pd.DataFrame(rows, columns=REL_COLS)
    return out.sort_values("icc_1_1", ascending=False) if len(out) else out


def rep_consistency(df: pd.DataFrame, envs: Dict[str, np.ndarray], cfg: Config) -> pd.DataFrame:
    """For each repetition: how similar is its (time-normalised) activation envelope to its siblings,
    and is any key feature a robust outlier within the condition?"""
    rows = []
    for (par, raag, task), g in df.groupby(["participant", "raag", "task"]):
        ids = g["trial_id"].tolist()
        for tid, rep in zip(ids, g["rep"]):
            others = [o for o in ids if o != tid]
            corrs = [np.corrcoef(envs[tid], envs[o])[0, 1] for o in others] if others else []
            rows.append({"trial_id": tid, "participant": par, "raag": raag, "task": task, "rep": rep,
                         "n_siblings": len(others),
                         "env_corr_mean": float(np.mean(corrs)) if corrs else np.nan})
        # outlier check on a few features (needs >=3 reps)
        if len(g) >= 3:
            for f in ["rms_median", "mnf_median", "duty_cycle", "duration_s"]:
                if f not in g:
                    continue
                v = g[f].to_numpy()
                med = np.median(v)
                mad = 1.4826 * np.median(np.abs(v - med)) or 1e-9
                for tid, val in zip(ids, v):
                    if abs(val - med) / mad > cfg.outlier_mad:
                        for r in rows:
                            if r["trial_id"] == tid:
                                r.setdefault("outlier_features", []).append(f)
    out = pd.DataFrame(rows)
    if "outlier_features" in out:
        out["outlier_features"] = out["outlier_features"].apply(
            lambda x: ",".join(x) if isinstance(x, list) else "")
    return out


# ============================================================ cross-condition plots
def plot_condition_comparison(df: pd.DataFrame, feats: List[str], path: str):
    """Strip/bar plot per feature: x = raag, colour = participant, dots = individual repetitions."""
    feats = [f for f in feats if f in df]
    n = len(feats)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), constrained_layout=True)
    axs = np.atleast_1d(axs).ravel()
    raags = sorted(df["raag"].unique())
    pars = sorted(df["participant"].unique())
    cmap = plt.get_cmap("tab10")
    for ax, f in zip(axs, feats):
        for j, par in enumerate(pars):
            for i, r in enumerate(raags):
                v = df[(df.participant == par) & (df.raag == r)][f].dropna()
                if v.empty:
                    continue
                x = i + (j - (len(pars) - 1) / 2) * 0.25
                ax.scatter(np.full(len(v), x), v, color=cmap(j), alpha=.6, s=22,
                           label=par if i == 0 else None)
                ax.hlines(v.mean(), x - .1, x + .1, color=cmap(j), lw=2)
        ax.set_xticks(range(len(raags)))
        ax.set_xticklabels(raags)
        ax.set_title(f, fontsize=10)
    for ax in axs[n:]:
        ax.axis("off")
    axs[0].legend(fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rep_overlay(envs: Dict[str, np.ndarray], df: pd.DataFrame, path: str):
    """Overlay of time-normalised envelopes for each condition (visual repeatability check)."""
    groups = list(df.groupby(["participant", "raag", "task"]))
    n = len(groups)
    fig, axs = plt.subplots(n, 1, figsize=(11, 2.6 * n), constrained_layout=True, squeeze=False)
    for ax, ((par, raag, task), g) in zip(axs.ravel(), groups):
        for tid, rep in zip(g["trial_id"], g["rep"]):
            ax.plot(np.linspace(0, 100, len(envs[tid])), envs[tid], label=f"rep{rep}", lw=1)
        ax.set(title=f"{par} | {raag} | {task}", ylabel="z-scored RMS")
        ax.legend(loc="upper right", ncol=3, fontsize=8)
    axs.ravel()[-1].set_xlabel("% of trial duration")
    fig.savefig(path, dpi=120)
    plt.close(fig)
