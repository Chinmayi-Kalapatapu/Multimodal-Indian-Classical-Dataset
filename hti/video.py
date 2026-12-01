"""
Pose pipeline (replaces the MediaPipe half of processing.ipynb).

Changes vs. the notebook, and why:
 * SHOULDER ANGLE BUG: arctan2(rs_y-ls_y, rs_x-ls_x) sits near +/-180 deg for a front-facing camera and wraps,
   so mean/std were meaningless (std ~150-177 deg in your output). Tilt is now measured relative to horizontal.
 * Frames where no pose is found are KEPT as NaN rows (the notebook dropped them, then np.diff() bridged the gap
   and produced fake 'speeds').
 * Timestamps come from the decoder (CAP_PROP_POS_MSEC), not frame_idx/fps -> correct for variable-frame-rate phone video.
 * Movement is in shoulder-widths per second (camera distance and fps independent). The notebook reported
   raw normalised-image units per frame, which can't be compared across videos.
 * Landmarks with low visibility are masked; short gaps interpolated; median-filtered before differentiating.
 * RunningMode.VIDEO (tracking + smoothing, faster) instead of detecting every frame from scratch.
"""
from __future__ import annotations
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

# MediaPipe pose landmark indices
NOSE, L_EAR, R_EAR, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 0, 7, 8, 11, 12, 15, 16, 23, 24
N_LM = 33


# ---------------------------------------------------------------- extraction
def ensure_model(models_dir: str | Path) -> Path:
    p = Path(models_dir) / "pose_landmarker_lite.task"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"[pose] downloading model -> {p}")
        urllib.request.urlretrieve(MODEL_URL, p)
    return p


def make_detector(model_path: str | Path):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    opts = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    det = vision.PoseLandmarker.create_from_options(opts)

    def detect(rgb: np.ndarray, ts_ms: int):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = det.detect_for_video(img, ts_ms)
        return res.pose_landmarks[0] if res.pose_landmarks else None   # list of landmarks or None
    return detect


def extract_pose(video_path: str | Path, detect: Callable, max_frames: Optional[int] = None) -> pd.DataFrame:
    """One row per decoded frame (NaN where no pose). `detect(rgb, ts_ms) -> landmarks|None` is injectable
    so the loop can be tested without a model."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video_path} (file missing, still online-only in OneDrive, or unsupported codec)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, last_ts, i = [], -1, 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if not t_ms or t_ms <= 0:                       # some containers don't report it
            t_ms = i * 1000.0 / fps
        ts = int(round(t_ms))
        ts = max(ts, last_ts + 1)                        # MediaPipe needs strictly increasing timestamps
        last_ts = ts
        lms = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ts)
        row = {"frame": i, "time_s": ts / 1000.0, "detected": lms is not None}
        for j in range(N_LM):
            if lms is not None:
                lm = lms[j]
                row[f"x{j}"], row[f"y{j}"], row[f"z{j}"], row[f"v{j}"] = lm.x, lm.y, lm.z, lm.visibility
            else:
                row[f"x{j}"] = row[f"y{j}"] = row[f"z{j}"] = row[f"v{j}"] = np.nan
        rows.append(row)
        i += 1
    cap.release()
    if not rows:
        raise RuntimeError(f"OpenCV decoded 0 frames from {video_path} (codec not supported or file not fully downloaded). "
                           "Convert it to H.264 .mp4 or make the file available offline.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- derived signals
def _clean(arr: np.ndarray, vis: np.ndarray, min_vis: float, max_gap: int, med: int) -> np.ndarray:
    a = arr.astype(float).copy()
    a[vis < min_vis] = np.nan
    s = pd.Series(a).interpolate(limit=max_gap, limit_area="inside").to_numpy()
    ok = ~np.isnan(s)
    if ok.sum() > med:
        f = s.copy(); f[ok] = median_filter(s[ok], size=med, mode="nearest"); s = f
    return s


def line_tilt_deg(xa, ya, xb, yb):
    """Tilt of the line between two points relative to horizontal, orientation-independent.
    Points are ordered left->right in the image; positive = the image-RIGHT point is LOWER (y points down)."""
    swap = xa > xb
    x1, y1 = np.where(swap, xb, xa), np.where(swap, yb, ya)
    x2, y2 = np.where(swap, xa, xb), np.where(swap, ya, yb)
    return np.degrees(np.arctan2(y2 - y1, np.abs(x2 - x1) + 1e-9))


def derive_signals(df: pd.DataFrame, min_vis: float = 0.5, max_gap: int = 5, med: int = 5) -> pd.DataFrame:
    """Per-frame, body-size-normalised signals."""
    g = lambda c, j: _clean(df[f"{c}{j}"].to_numpy(), df[f"v{j}"].to_numpy(), min_vis, max_gap, med)
    P = {j: (g("x", j), g("y", j)) for j in (NOSE, L_EAR, R_EAR, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP)}
    t = df["time_s"].to_numpy()
    sw = np.hypot(P[L_SH][0] - P[R_SH][0], P[L_SH][1] - P[R_SH][1])        # shoulder width (image units)
    sw_ref = np.nanmedian(sw) if np.isfinite(sw).any() else np.nan
    mid = ((P[L_SH][0] + P[R_SH][0]) / 2, (P[L_SH][1] + P[R_SH][1]) / 2)
    hip = ((P[L_HIP][0] + P[R_HIP][0]) / 2, (P[L_HIP][1] + P[R_HIP][1]) / 2)

    out = {"time_s": t, "shoulder_width": sw}
    out["shoulder_tilt_deg"] = line_tilt_deg(*P[L_SH], *P[R_SH])
    out["head_roll_deg"] = line_tilt_deg(*P[L_EAR], *P[R_EAR])
    out["head_lateral_offset_sw"] = (P[NOSE][0] - mid[0]) / sw_ref            # nose vs shoulder midpoint
    out["head_height_sw"] = (mid[1] - P[NOSE][1]) / sw_ref                    # drops when head bows
    dx, dy = mid[0] - hip[0], hip[1] - mid[1]
    out["torso_incl_deg"] = np.degrees(np.arctan2(dx, dy))                    # 0 = upright (needs hips visible)

    dt = np.diff(t, prepend=np.nan)
    for name, (x, y) in {"head": P[NOSE], "left_wrist": P[L_WR], "right_wrist": P[R_WR], "shoulder_mid": mid}.items():
        step = np.hypot(np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan))
        sp = step / np.where((dt > 0) & (dt < 0.2), dt, np.nan) / sw_ref       # shoulder-widths / s
        out[f"{name}_speed_sw_per_s"] = sp
    out["left_wrist_height_sw"] = (mid[1] - P[L_WR][1]) / sw_ref              # wrist height above shoulder line
    out["right_wrist_height_sw"] = (mid[1] - P[R_WR][1]) / sw_ref
    return pd.DataFrame(out)


def pose_features(raw: pd.DataFrame, der: pd.DataFrame) -> dict:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN signals (e.g. hips not in frame) -> NaN features
        return _pose_features(raw, der)


def _pose_features(raw: pd.DataFrame, der: pd.DataFrame) -> dict:
    f = {"n_frames": len(raw), "pose_detect_frac": float(raw["detected"].mean()),
         "duration_s": float(raw["time_s"].iloc[-1]) if len(raw) else np.nan}
    if len(raw) < 10 or der.empty:
        return f
    nm, ns, p95 = np.nanmean, np.nanstd, lambda a: np.nanpercentile(a, 95) if np.isfinite(a).any() else np.nan
    for c in ("shoulder_tilt_deg", "head_roll_deg", "torso_incl_deg", "head_lateral_offset_sw", "head_height_sw"):
        f[f"{c}_mean"], f[f"{c}_std"] = nm(der[c]), ns(der[c])
    for c in ("head", "left_wrist", "right_wrist", "shoulder_mid"):
        col = der[f"{c}_speed_sw_per_s"].to_numpy()
        f[f"{c}_speed_mean"], f[f"{c}_speed_p95"] = nm(col), p95(col)
    for c in ("left_wrist_height_sw", "right_wrist_height_sw"):
        f[f"{c}_range"] = (np.nanpercentile(der[c], 95) - np.nanpercentile(der[c], 5)) if np.isfinite(der[c]).any() else np.nan
    # fraction of time each hand is raised above the shoulder line (gesture usage)
    f["left_hand_raised_frac"] = float(np.nanmean(der["left_wrist_height_sw"] > 0))
    f["right_hand_raised_frac"] = float(np.nanmean(der["right_wrist_height_sw"] > 0))
    f["body_movement_energy"] = float(np.nanmean([f["head_speed_mean"], f["shoulder_mid_speed_mean"]]))
    return f


# ---------------------------------------------------------------- stage driver
def run_video(manifest: pd.DataFrame, out_dir: str | Path, models_dir: str | Path = "models",
              detector_factory: Optional[Callable[[], Callable]] = None,
              max_frames: Optional[int] = None) -> pd.DataFrame:
    """detector_factory() must return a NEW detect(rgb, ts_ms) per video: in MediaPipe VIDEO mode timestamps
    must increase for the whole lifetime of a detector, so one detector cannot be reused across videos."""
    out = Path(out_dir) / "video"
    for sub in ("pose_raw", "pose_derived"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if detector_factory is None:
        model = ensure_model(models_dir)
        detector_factory = lambda: make_detector(model)
    rows = []
    for r in manifest.itertuples():
        stem = f"{r.participant}{r.trial}_{r.raag}"
        raw_p = out / "pose_raw" / f"{stem}_pose.csv.gz"
        print(f"[pose] {stem}")
        raw = None
        if raw_p.exists():
            raw = pd.read_csv(raw_p)                       # resume: skip finished videos
            if "x0" not in raw.columns or raw.empty:       # leftover empty/failed file -> redo
                raw = None
        if raw is None:
            raw = extract_pose(r.video_path, detector_factory(), max_frames)
            raw.astype({c: "float32" for c in raw.columns if c[0] in "xyzv" and c[1:].isdigit()}).to_csv(raw_p, index=False)
        der = derive_signals(raw)
        der.to_csv(out / "pose_derived" / f"{stem}_pose_derived.csv.gz", index=False)
        f = pose_features(raw, der)
        f.update(session_key=r.session_key, participant=r.participant, raag=r.raag, task="Complete_Raag", rep=int(r.trial))
        rows.append(f)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pose_trial_features.csv", index=False)
    return df