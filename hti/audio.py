"""
Audio pipeline (replaces the audio half of processing.ipynb / audiopreprocessing.py).

Changes vs. the notebook, and why:
 * NO silence trimming: trimming shifts t=0 and would break alignment with video and sEMG.
   Lead/trail silence is reported as a feature instead.
 * Tonic (Sa) is estimated per PARTICIPANT from all their trials pooled (the 3 trials share one Sa),
   not per recording; per-trial estimates are kept as a consistency diagnostic. Manual override file supported.
 * mean_pitch_change is computed only between consecutive voiced frames (the notebook diff'd across
   unvoiced gaps, counting every phrase-to-phrase jump as 'instability').
 * Frame-level table (f0, cents, rms, spectral features on one time grid) is saved for later joins.
 * No plt.show(); runs headless / locally on Windows.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .media import extract_audio

SWARAS = {"Sa": 0, "re": 100, "Re": 200, "ga": 300, "Ga": 400, "Ma": 500, "Ma#": 600,
          "Pa": 700, "dha": 800, "Dha": 900, "ni": 1000, "Ni": 1100, "Sa'": 1200}


@dataclass
class AudioCfg:
    sr: int = 44100
    hpf_hz: float = 100.0          # slides + audiopreprocessing.py say 100; the notebook used 60 -> pick one!
    peak_target: float = 0.95
    fmin_note: str = "C3"
    fmax_note: str = "C6"
    hop: int = 256
    frame: int = 2048
    voiced_prob_thresh: float = 0.60
    praat_floor: float = 75.0
    praat_ceiling: float = 600.0
    silence_db: float = -45.0      # for lead/trail silence report
    tonic_warn_cents: float = 50.0


# ---------------------------------------------------------------- per-recording analysis
def preprocess(y: np.ndarray, cfg: AudioCfg) -> np.ndarray:
    y = y - np.mean(y)
    sos = signal.butter(4, cfg.hpf_hz, btype="highpass", fs=cfg.sr, output="sos")
    y = signal.sosfiltfilt(sos, y)
    peak = np.max(np.abs(y))
    return y / peak * cfg.peak_target if peak > 0 else y


def analyse_recording(wav_path: Path, cfg: AudioCfg) -> dict:
    """Pitch + frame features. Tonic-independent (cents are added later)."""
    import librosa
    y, _ = librosa.load(str(wav_path), sr=cfg.sr, mono=True)
    y = preprocess(y, cfg)
    f0, vflag, vprob = librosa.pyin(y, fmin=librosa.note_to_hz(cfg.fmin_note),
                                    fmax=librosa.note_to_hz(cfg.fmax_note), sr=cfg.sr,
                                    frame_length=cfg.frame, hop_length=cfg.hop)
    f0 = np.where(vprob < cfg.voiced_prob_thresh, np.nan, f0)
    kw = dict(n_fft=cfg.frame, hop_length=cfg.hop)
    rms = librosa.feature.rms(y=y, frame_length=cfg.frame, hop_length=cfg.hop)[0]
    cen = librosa.feature.spectral_centroid(y=y, sr=cfg.sr, **kw)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=cfg.sr, **kw)[0]
    ro = librosa.feature.spectral_rolloff(y=y, sr=cfg.sr, **kw)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=cfg.frame, hop_length=cfg.hop)[0]
    n = min(len(f0), len(rms), len(cen), len(bw), len(ro), len(zcr))
    t = librosa.times_like(f0, sr=cfg.sr, hop_length=cfg.hop)[:n]
    frames = pd.DataFrame({"time_s": t, "f0_hz": f0[:n], "voiced_prob": vprob[:n], "rms": rms[:n],
                           "spectral_centroid_hz": cen[:n], "spectral_bandwidth_hz": bw[:n],
                           "spectral_rolloff_hz": ro[:n], "zcr": zcr[:n]})
    return {"y": y, "frames": frames, "duration_s": len(y) / cfg.sr}


# ---------------------------------------------------------------- tonic
def pitch_class_hist(f0: np.ndarray, bins: int = 120, smooth_bins: float = 1.5) -> np.ndarray:
    v = f0[~np.isnan(f0)]
    if len(v) == 0:
        return np.zeros(bins)
    pc = ((69 + 12 * np.log2(v / 440.0)) % 12) * 100            # 0..1200 cents, A=0 reference folded
    h, _ = np.histogram(pc, bins=bins, range=(0, 1200))
    return gaussian_filter1d(h.astype(float), smooth_bins, mode="wrap")  # circular smoothing


def tonic_from_f0(f0: np.ndarray, bins: int = 120) -> Optional[float]:
    """Mode of the folded pitch-class histogram, placed in the octave just below the median pitch.
    ROUGH: in a raag the most-sung note is not always Sa. Prefer a recorded tanpura/shruti reference."""
    v = f0[~np.isnan(f0)]
    if len(v) == 0:
        return None
    h = pitch_class_hist(f0, bins)
    pc_cents = (np.argmax(h) + 0.5) * (1200 / bins)
    med_midi = np.median(69 + 12 * np.log2(v / 440.0))
    tonic_midi = 12 * np.floor(med_midi / 12) + pc_cents / 100
    return float(440.0 * 2 ** ((tonic_midi - 69) / 12))


def circ_diff_cents(a_hz: float, b_hz: float) -> float:
    d = (1200 * np.log2(a_hz / b_hz)) % 1200
    return d - 1200 if d > 600 else d


def resolve_tonics(per_trial_f0: Dict[str, np.ndarray], keys_df: pd.DataFrame,
                   overrides: Optional[pd.DataFrame], cfg: AudioCfg):
    """Returns ({session_key: tonic_hz}, diagnostics DataFrame)."""
    tonic: Dict[str, float] = {}
    diag = []
    ov = {}
    if overrides is not None and len(overrides):
        for r in overrides.itertuples():
            ov[(str(r.participant).lower(), str(getattr(r, "raag", "") or "").lower())] = float(r.tonic_hz)
    for p, g in keys_df.groupby("participant"):
        keys = [k for k in g["session_key"] if k in per_trial_f0]
        pooled = np.concatenate([per_trial_f0[k] for k in keys]) if keys else np.array([])
        pooled_t = tonic_from_f0(pooled)
        for k, raag in zip(g["session_key"], g["raag"]):
            if k not in per_trial_f0:
                continue
            own = tonic_from_f0(per_trial_f0[k])
            o = ov.get((p, raag)) or ov.get((p, ""))
            chosen, src = (o, "override") if o else (pooled_t, "pooled_over_trials")
            tonic[k] = chosen
            dev = circ_diff_cents(own, chosen) if own and chosen else np.nan
            diag.append({"session_key": k, "participant": p, "raag": raag, "tonic_used_hz": chosen,
                         "tonic_source": src, "tonic_this_trial_hz": own,
                         "dev_from_used_cents": dev,
                         "flag": bool(pd.notna(dev) and abs(dev) > cfg.tonic_warn_cents)})
    return tonic, pd.DataFrame(diag)


# ---------------------------------------------------------------- summaries
def praat_voice_quality(wav_path: Path, cfg: AudioCfg) -> dict:
    """Jitter(local/rap/ppq5) over the whole recording - same settings as the notebook."""
    nan = dict(jitter_local_percent=np.nan, jitter_rap_percent=np.nan, ppq5_percent=np.nan)
    try:
        import parselmouth
        from parselmouth.praat import call
        snd = parselmouth.Sound(str(wav_path))
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=cfg.praat_floor, pitch_ceiling=cfg.praat_ceiling)
        pp = call([snd, pitch], "To PointProcess (cc)")
        a = (0, 0, 0.0001, 0.02, 1.3)
        return dict(jitter_local_percent=100 * call(pp, "Get jitter (local)", *a),
                    jitter_rap_percent=100 * call(pp, "Get jitter (rap)", *a),
                    ppq5_percent=100 * call(pp, "Get jitter (ppq5)", *a))
    except Exception as e:
        print("  voice-quality (Praat) failed:", str(e)[:100])
        return nan


def hz_to_cents(f0: np.ndarray, tonic: float) -> np.ndarray:
    c = np.full_like(f0, np.nan, dtype=float)
    ok = ~np.isnan(f0) & (f0 > 0)
    c[ok] = 1200 * np.log2(f0[ok] / tonic)
    return c


def summarise(frames: pd.DataFrame, duration_s: float, tonic: float, cfg: AudioCfg) -> dict:
    f0 = frames["f0_hz"].to_numpy()
    cents = frames["cents_rel_sa"].to_numpy()
    valid = ~np.isnan(f0)
    vf = f0[valid]
    both = ~np.isnan(cents[1:]) & ~np.isnan(cents[:-1])          # consecutive voiced frames only
    step = np.abs(np.diff(cents))[both]
    rms_db = 20 * np.log10(frames["rms"].to_numpy() / (frames["rms"].max() + 1e-12) + 1e-12)
    loud = np.where(rms_db > cfg.silence_db)[0]
    t = frames["time_s"].to_numpy()
    vt = t[valid]
    return {
        "duration_s": duration_s, "tonic_hz": tonic,
        "lead_silence_s": float(t[loud[0]]) if len(loud) else np.nan,
        "trail_silence_s": float(duration_s - t[loud[-1]]) if len(loud) else np.nan,
        "first_voiced_s": float(vt[0]) if len(vt) else np.nan,
        "last_voiced_s": float(vt[-1]) if len(vt) else np.nan,
        "voiced_fraction": float(valid.mean()),
        "mean_f0_hz": float(vf.mean()) if len(vf) else np.nan,
        "std_f0_hz": float(vf.std()) if len(vf) else np.nan,
        "min_f0_hz": float(vf.min()) if len(vf) else np.nan,
        "max_f0_hz": float(vf.max()) if len(vf) else np.nan,
        "pitch_variability_cents": float(np.nanstd(cents)) if valid.sum() > 1 else np.nan,
        "mean_pitch_change_cents": float(step.mean()) if len(step) else np.nan,
        "mean_rms": float(frames["rms"].mean()),
        "mean_spectral_centroid_hz": float(frames["spectral_centroid_hz"].mean()),
        "mean_spectral_bandwidth_hz": float(frames["spectral_bandwidth_hz"].mean()),
        "mean_spectral_rolloff_hz": float(frames["spectral_rolloff_hz"].mean()),
        "mean_zcr": float(frames["zcr"].mean()),
    }


def plot_trial(y, frames, tonic, title, path_overview, path_swara, cfg: AudioCfg):
    import librosa, librosa.display
    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    librosa.display.waveshow(y, sr=cfg.sr, ax=ax[0]); ax[0].set_title(f"{title} - waveform")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=512)), ref=np.max)
    im = librosa.display.specshow(S, sr=cfg.sr, hop_length=512, x_axis="time", y_axis="log", ax=ax[1])
    ax[1].set_title("log-frequency spectrogram"); fig.colorbar(im, ax=ax[1])
    ax[2].plot(frames.time_s, frames.f0_hz, lw=1.1)
    ax[2].axhline(tonic, color="r", ls="--", alpha=.6, label=f"Sa ~ {tonic:.1f} Hz"); ax[2].legend(loc="upper right")
    ax[2].set_title("F0 (Hz)")
    ax[3].plot(frames.time_s, librosa.amplitude_to_db(frames.rms, ref=np.max), color="g")
    ax[3].set(title="RMS (dB)", xlabel="Time (s)")
    fig.tight_layout(); fig.savefig(path_overview, dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(frames.time_s, frames.cents_rel_sa, color="tab:purple", lw=1.1)
    for n, c in SWARAS.items():
        ax.axhline(c, color="gray", ls=":", lw=.6); ax.text(frames.time_s.iloc[-1] * 1.005, c, n, va="center", fontsize=8)
    ax.set(title=f"{title} - pitch relative to Sa", xlabel="Time (s)", ylabel="cents")
    fig.tight_layout(); fig.savefig(path_swara, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- stage driver
def run_audio(manifest: pd.DataFrame, out_dir: str | Path, cfg: AudioCfg | None = None,
              tonic_overrides_csv: str | None = None, make_plots: bool = True) -> pd.DataFrame:
    cfg = cfg or AudioCfg()
    out = Path(out_dir) / "audio"
    for sub in ("wav", "frames", "plots"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    overrides = pd.read_csv(tonic_overrides_csv) if tonic_overrides_csv else None

    # pass 1: extract + pitch for every trial
    store = {}
    for r in manifest.itertuples():
        stem = f"{r.participant}{r.trial}_{r.raag}"
        wav = out / "wav" / f"{stem}.wav"
        print(f"[audio] {stem}")
        if not wav.exists():
            extract_audio(r.video_path, wav, cfg.sr)
        res = analyse_recording(wav, cfg)
        res["wav"], res["stem"], res["row"] = wav, stem, r
        store[r.session_key] = res

    # tonic: pooled per participant
    tonic, diag = resolve_tonics({k: v["frames"]["f0_hz"].to_numpy() for k, v in store.items()},
                                 manifest[["session_key", "participant", "raag"]], overrides, cfg)
    diag.to_csv(out / "tonic_diagnostics.csv", index=False)

    # pass 2: cents, summary, plots
    rows = []
    for k, res in store.items():
        r, fr = res["row"], res["frames"]
        fr["cents_rel_sa"] = hz_to_cents(fr["f0_hz"].to_numpy(), tonic[k])
        fr.to_csv(out / "frames" / f"{res['stem']}_frames.csv.gz", index=False)
        s = summarise(fr, res["duration_s"], tonic[k], cfg)
        s.update(praat_voice_quality(res["wav"], cfg))
        s.update(session_key=k, participant=r.participant, raag=r.raag, task="Complete_Raag", rep=int(r.trial))
        rows.append(s)
        if make_plots:
            plot_trial(res["y"], fr, tonic[k], res["stem"], out / "plots" / f"{res['stem']}_overview.png",
                       out / "plots" / f"{res['stem']}_swara.png", cfg)
    df = pd.DataFrame(rows)
    df.to_csv(out / "audio_trial_features.csv", index=False)
    if diag["flag"].any():
        print("[audio] WARNING: per-trial tonic disagrees with the pooled tonic by >%g cents for: %s"
              % (cfg.tonic_warn_cents, ", ".join(diag[diag.flag].session_key)))
    return df
