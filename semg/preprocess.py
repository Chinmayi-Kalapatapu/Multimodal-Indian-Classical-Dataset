"""Raw ADC counts -> clean sEMG + artifact mask + smooth envelope."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, binary_dilation

from .config import Config


@dataclass
class Processed:
    fs: float
    t: np.ndarray
    raw: np.ndarray            # DC-removed raw (ADC counts)
    clean: np.ndarray          # notch + band-pass, ADC counts (artifact samples NOT removed)
    mask: np.ndarray           # bool, True = hard artifact
    envelope: np.ndarray       # RMS envelope (counts), same length as signal
    notch_freqs: List[float]
    qc: Dict[str, float]
    review_events: List[Dict]  # large transients for manual (video) review


# ---------------------------------------------------------------- spectrum helpers
def welch_psd(x: np.ndarray, fs: float, nperseg: int = 1024):
    return signal.welch(x - np.mean(x), fs=fs, nperseg=min(nperseg, len(x)))


def peak_ratio(f: np.ndarray, p: np.ndarray, f0: float, guard: float = 2.0,
               lo: float = 5.0, hi: float = 15.0) -> float:
    """PSD at f0 divided by median PSD in the flanking bands (excluding +/-guard Hz)."""
    pk = p[(f >= f0 - 1.0) & (f <= f0 + 1.0)].max()
    flank = (((f >= f0 - hi) & (f <= f0 - lo)) | ((f >= f0 + lo) & (f <= f0 + hi)))
    return float(pk / np.median(p[flank]))


# ---------------------------------------------------------------- filters
def estimate_mains(x: np.ndarray, fs: float, cfg: Config) -> float:
    """Per-recording mains fundamental: comb score (sum of log PSD at harmonics 1,2,3,4,6,8) on a fine PSD.
    Falls back to cfg.mains_hz when the recording is too short or has no clear mains peak."""
    nominal = cfg.mains_hz
    if not cfg.estimate_mains or len(x) < 8192:
        return nominal
    f, p = signal.welch(x - np.mean(x), fs=fs, nperseg=min(32768, len(x)))
    grid = np.arange(nominal - cfg.mains_search_hz, nominal + cfg.mains_search_hz + 1e-9, 0.01)
    ks = [k for k in (1, 2, 3, 4, 6, 8) if k * grid.max() < 0.45 * fs]
    score = [sum(np.log(p[np.argmin(np.abs(f - g * k))] + 1e-12) for k in ks) for g in grid]
    best = float(grid[int(np.argmax(score))])
    return best if peak_ratio(f, p, best) > cfg.harmonic_peak_ratio or peak_ratio(f, p, 2 * best) > cfg.harmonic_peak_ratio else nominal


def _notch_sos(f0: float, q: float, fs: float):
    b, a = signal.iirnotch(f0, q, fs)
    return signal.tf2sos(b, a)


def detect_notch_freqs(x: np.ndarray, fs: float, cfg: Config) -> List[float]:
    """Mains fundamental always; harmonics only when a real narrow peak is present."""
    freqs = [cfg.mains_hz]
    if cfg.check_harmonics:
        f, p = welch_psd(x, fs)
        h = 2
        while cfg.mains_hz * h < 0.9 * fs / 2:
            f0 = cfg.mains_hz * h
            if peak_ratio(f, p, f0) > cfg.harmonic_peak_ratio:
                freqs.append(f0)
            h += 1
    return freqs


def apply_filters(x: np.ndarray, fs: float, cfg: Config):
    x = x - np.mean(x)
    notch_freqs = detect_notch_freqs(x, fs, cfg)
    y = x
    for f0 in notch_freqs:
        y = signal.sosfiltfilt(_notch_sos(f0, cfg.notch_q, fs), y)
    bp = signal.butter(cfg.bandpass_order, cfg.bandpass_hz, btype="band", fs=fs, output="sos")
    y = signal.sosfiltfilt(bp, y)
    return x, y, notch_freqs


# ---------------------------------------------------------------- artifacts
def robust_sigma(y: np.ndarray) -> float:
    return 1.4826 * np.median(np.abs(y - np.median(y)))


def find_artifacts(y: np.ndarray, adc: np.ndarray, fs: float, cfg: Config):
    sig = robust_sigma(y)
    hard = np.abs(y) > cfg.spike_sigma * sig
    clip = (adc <= cfg.adc_min) | (adc >= cfg.adc_max)
    mask = binary_dilation(hard | clip, iterations=int(cfg.spike_dilate_s * fs))

    # softer, review-only list (kept in the data!)
    soft = np.where(np.abs(y) > cfg.review_sigma * sig)[0]
    events: List[Dict] = []
    gap = int(cfg.review_min_gap_s * fs)
    for i in soft:
        if events and i - events[-1]["_last"] <= gap:
            e = events[-1]
            e["_last"] = i
            if abs(y[i]) > e["peak_counts"]:
                e["peak_counts"] = float(abs(y[i]))
        else:
            events.append({"start_s": i / fs, "_last": i, "peak_counts": float(abs(y[i]))})
    for e in events:
        e["end_s"] = e.pop("_last") / fs
        e["peak_sigma"] = e["peak_counts"] / sig
    return mask, events, sig


# ---------------------------------------------------------------- envelope
def rms_envelope(y: np.ndarray, mask: np.ndarray, fs: float, win_s: float) -> np.ndarray:
    z = np.where(mask, 0.0, y)
    n = max(3, int(win_s * fs))
    return np.sqrt(uniform_filter1d(z ** 2, size=n, mode="nearest"))


# ---------------------------------------------------------------- main entry
def preprocess(adc: np.ndarray, fs: float, cfg: Config) -> Processed:
    adc = np.asarray(adc, dtype=float)
    from dataclasses import replace
    mains_est = estimate_mains(adc, fs, cfg)
    cfg = replace(cfg, mains_hz=mains_est)            # every step below uses this recording's real mains frequency
    f, p = welch_psd(adc - adc.mean(), fs)
    mains_before = peak_ratio(f, p, cfg.mains_hz)

    raw0, y, notch_freqs = apply_filters(adc, fs, cfg)
    f2, p2 = welch_psd(y, fs)
    # compare 50 Hz after the notch vs the band-pass-free raw neighbourhood
    mains_after = peak_ratio(f2, p2, cfg.mains_hz)

    mask, events, sig = find_artifacts(y, adc, fs, cfg)
    env = rms_envelope(y, mask, fs, cfg.envelope_win_s)
    t = np.arange(len(adc)) / fs

    # crude SNR proxy: active-level / rest-level of the envelope
    rest = np.percentile(env[~mask], cfg.rest_percentile)
    act = np.percentile(env[~mask], cfg.active_percentile)
    qc = {
        "mains_ratio_before": mains_before,
        "mains_ratio_after": mains_after,
        "mains_hz_used": mains_est,
        "notch_freqs": ",".join(f"{v:g}" for v in notch_freqs),
        "robust_sigma_counts": sig,
        "artifact_frac": float(mask.mean()),
        "clip_frac": float(((adc <= cfg.adc_min) | (adc >= cfg.adc_max)).mean()),
        "adc_range_used": float(adc.max() - adc.min()),
        "snr_proxy_db": float(20 * np.log10(act / max(rest, 1e-9))),
        "n_review_events": len(events),
    }
    return Processed(fs, t, raw0, y, mask, env, notch_freqs, qc, events)
