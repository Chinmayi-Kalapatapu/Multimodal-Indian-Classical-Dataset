"""Join modalities per trial and quantify 3-trial repeatability for each feature."""
from __future__ import annotations
from pathlib import Path

import pandas as pd

from semg.insights import group_summary, reliability

AUDIO_FEATS = ["duration_s", "voiced_fraction", "mean_f0_hz", "std_f0_hz", "pitch_variability_cents",
               "mean_pitch_change_cents", "mean_rms", "mean_spectral_centroid_hz", "mean_spectral_bandwidth_hz",
               "mean_zcr", "jitter_local_percent", "jitter_rap_percent", "ppq5_percent"]
POSE_FEATS = ["pose_detect_frac", "shoulder_tilt_deg_mean", "shoulder_tilt_deg_std", "head_roll_deg_std",
              "head_speed_mean", "left_wrist_speed_mean", "right_wrist_speed_mean", "body_movement_energy",
              "left_hand_raised_frac", "right_hand_raised_frac", "head_lateral_offset_sw_std"]
SEMG_FEATS = ["rms_median", "rms_cv", "duty_cycle", "burst_rate_per_min", "burst_dur_median_s",
              "mnf_median", "wl_per_s", "bp_high_120_250"]


def _read(p: Path, prefix: str):
    if not p.exists():
        return None
    d = pd.read_csv(p)
    keep = ["session_key", "participant", "raag", "task", "rep"]
    return d.rename(columns={c: f"{prefix}_{c}" for c in d.columns if c not in keep})


def aggregate(out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    parts = [_read(out / "audio" / "audio_trial_features.csv", "audio"),
             _read(out / "video" / "pose_trial_features.csv", "pose"),
             _read(out / "semg" / "trial_features.csv", "semg")]
    parts = [p for p in parts if p is not None]
    if not parts:
        raise SystemExit("No modality outputs found to aggregate.")
    ident = ["participant", "raag", "task", "rep"]
    df = parts[0]
    for p in parts[1:]:
        df = df.merge(p, on="session_key", how="outer", suffixes=("", "_r"))
        for c in ident:                                   # rows that exist in only one modality keep their identity
            if c + "_r" in df:
                df[c] = df[c].fillna(df[c + "_r"])
                df = df.drop(columns=[c + "_r"])
    df["rep"] = df["rep"].astype(int)
    df = df.sort_values(["participant", "raag", "rep"]).reset_index(drop=True)
    df.to_csv(out / "all_trial_features.csv", index=False)

    for name, pref, feats in (("audio", "audio", AUDIO_FEATS), ("pose", "pose", POSE_FEATS), ("semg", "semg", SEMG_FEATS)):
        cols = [f"{pref}_{f}" for f in feats if f"{pref}_{f}" in df]
        if not cols:
            continue
        sub = df.dropna(subset=cols, how="all")
        group_summary(sub, cols).to_csv(out / f"repeatability_{name}_group_summary.csv", index=False)
        rel = reliability(sub, cols)
        rel.to_csv(out / f"repeatability_{name}_reliability.csv", index=False)
    return df
