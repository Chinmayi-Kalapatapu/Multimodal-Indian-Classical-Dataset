"""
Per-segment features (aaroh / avroh / pakad / bandish).

Segment times are on the VIDEO clock.  Audio is extracted from the video, so audio time == video time.
sEMG was recorded simultaneously but its t=0 is not exactly the video's t=0, so sEMG windows are
shifted with the offset from the `sync` stage:      video_time = emg_time + offset_s
(--emg-offset auto: use the sync estimate if it is flagged usable, else 0;  --emg-offset zero: always 0).

Two things to know about Segments.xlsx:
 * Excel turned times typed as mm:ss into hh:mm:ss ("1:37" -> 01:37:00).  We undo that:
   a time cell 00:08:00 means 8 s, 01:37:00 means 97 s.  Plain numbers are taken as seconds.
 * raag + trial may be merged in one cell ("yaman1", "Bhupali2"); we split them.

Outputs (analysis/segments/):
    segments_clean.csv        tidy table actually used (seconds)
    segments_issues.txt       everything that was skipped / looks wrong - READ IT
    segment_features.csv      one row per trial x segment; audio_ / pose_ / semg_ prefixed columns
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .identity import canon_raag, KNOWN_RAAGS, EXPECTED_TRIALS
from .audio import AudioCfg, summarise
from .video import pose_features
from semg.config import DEFAULT as SEMG_CFG
from semg.features import trial_features, detect_bursts

EXPECTED_SEGMENTS = ["aaroh", "avroh", "pakad", "bandish"]


# ------------------------------------------------------------------ cleaning the sheet
def to_seconds(v, issues: list, ctx: str) -> float:
    """Excel time / number / 'm:ss' string -> seconds (see module docstring for the mm:ss rule)."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
        return np.nan
    if isinstance(v, pd.Timestamp):
        v = v.to_pydatetime()
    if isinstance(v, dt.datetime):
        v = v.time()
    if isinstance(v, dt.time):
        if v.second:                      # genuinely h:mm:ss -> read literally
            issues.append(f"[time] {ctx}: {v} has non-zero seconds, read literally as h:mm:ss")
            return v.hour * 3600 + v.minute * 60 + v.second
        return float(v.hour * 60 + v.minute)          # Excel read 'mm:ss' as 'hh:mm'
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        parts = v.strip().split(":")
        try:
            nums = [float(x) for x in parts]
        except ValueError:
            issues.append(f"[time] {ctx}: cannot parse '{v}'")
            return np.nan
        if len(nums) == 1:
            return nums[0]
        if len(nums) == 2:
            return nums[0] * 60 + nums[1]
        return nums[0] * 60 + nums[1] if nums[2] == 0 else nums[0] * 3600 + nums[1] * 60 + nums[2]
    issues.append(f"[time] {ctx}: unsupported value {v!r}")
    return np.nan


def load_segments(path: str | Path):
    """Segments.xlsx/.csv -> (clean DataFrame, issues list)."""
    path = Path(path)
    raw = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xlsm", ".xls") else pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    issues: list[str] = []
    rows = []
    for i, r in raw.iterrows():
        xl = f"row {i + 2}"
        core = [r.get(c) for c in ("participant", "raag", "segment_label", "start_s", "end_s")]
        if all(pd.isna(x) for x in core):
            continue                                              # blank spacer row
        if pd.isna(r.get("participant")) or pd.isna(r.get("raag")) or pd.isna(r.get("segment_label")):
            issues.append(f"[sheet] {xl}: missing participant/raag/segment_label -> skipped")
            continue
        part = str(r["participant"]).strip().lower()
        m = re.fullmatch(r"([a-z]+)[\s_-]*(\d+)?", str(r["raag"]).strip().lower())
        if not m:
            issues.append(f"[sheet] {xl}: cannot read raag '{r['raag']}' -> skipped")
            continue
        raag, t_from_raag = canon_raag(m.group(1)), (int(m.group(2)) if m.group(2) else None)
        t_col = None if pd.isna(r.get("trial")) else int(r["trial"])
        if t_col is not None and t_from_raag is not None and t_col != t_from_raag:
            issues.append(f"[sheet] {xl}: trial column {t_col} disagrees with raag cell '{r['raag']}' -> using column")
        trial = t_col if t_col is not None else t_from_raag
        if trial is None:
            issues.append(f"[sheet] {xl}: no trial number for {part}/{raag} -> skipped")
            continue
        if raag not in KNOWN_RAAGS:
            issues.append(f"[sheet] {xl}: unknown raag '{raag}'")
        seg = str(r["segment_label"]).strip().lower()
        ctx = f"{xl} {part}/{raag}{trial}/{seg}"
        rows.append(dict(session_key=f"{part}|{raag}|{trial}", participant=part, raag=raag, trial=trial,
                         segment=seg, start_s=to_seconds(r["start_s"], issues, ctx),
                         end_s=to_seconds(r["end_s"], issues, ctx), sheet_row=i + 2))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No usable rows in {path}")

    for _, r in df.iterrows():
        ctx = f"row {r.sheet_row} {r.session_key}/{r.segment}"
        if r.segment not in EXPECTED_SEGMENTS:
            issues.append(f"[sheet] {ctx}: unexpected segment label")
        if pd.isna(r.start_s) or pd.isna(r.end_s):
            issues.append(f"[time] {ctx}: missing start/end")
        elif r.end_s <= r.start_s:
            issues.append(f"[time] {ctx}: end {r.end_s:g}s <= start {r.start_s:g}s")
    for k, g in df.groupby("session_key"):
        if g.segment.duplicated().any():
            issues.append(f"[sheet] {k}: duplicate segment labels {g.segment[g.segment.duplicated()].tolist()}")
        g2 = g.dropna(subset=["start_s", "end_s"]).sort_values("start_s")
        for (_, a), (_, b) in zip(g2.iloc[:-1].iterrows(), g2.iloc[1:].iterrows()):
            if b.start_s < a.end_s:
                issues.append(f"[time] {k}: '{b.segment}' starts ({b.start_s:g}s) before '{a.segment}' ends ({a.end_s:g}s)")
        missing = [s for s in EXPECTED_SEGMENTS if s not in set(g.segment)]
        if missing:
            issues.append(f"[sheet] {k}: missing segments {missing}")
        tr = int(g.trial.iloc[0])
        if not 1 <= tr <= EXPECTED_TRIALS:
            issues.append(f"[sheet] {k}: trial {tr} outside 1..{EXPECTED_TRIALS} (no matching recording is possible)")
    df = df[(df.end_s > df.start_s)].reset_index(drop=True)
    return df, issues


# ------------------------------------------------------------------ feature extraction
def _slice(df: pd.DataFrame, col: str, a: float, b: float) -> pd.DataFrame:
    t = df[col].to_numpy()
    return df[(t >= a) & (t < b)].reset_index(drop=True)


def _audio_seg(frames, snd, tonic, a, b, cfg: AudioCfg) -> dict:
    fr = _slice(frames, "time_s", a, b)
    if len(fr) < 10:
        return {}
    s = summarise(fr, b - a, tonic, cfg)
    for k in ("duration_s", "lead_silence_s", "trail_silence_s", "first_voiced_s", "last_voiced_s"):
        s.pop(k, None)                    # whole-recording notions, meaningless for a segment
    s.update(jitter_local_percent=np.nan, jitter_rap_percent=np.nan, ppq5_percent=np.nan)
    if snd is not None:
        try:
            from parselmouth.praat import call
            part = snd.extract_part(from_time=a, to_time=min(b, snd.xmax), preserve_times=False)
            pitch = part.to_pitch(time_step=0.01, pitch_floor=cfg.praat_floor, pitch_ceiling=cfg.praat_ceiling)
            pp = call([part, pitch], "To PointProcess (cc)")
            args = (0, 0, 0.0001, 0.02, 1.3)
            s.update(jitter_local_percent=100 * call(pp, "Get jitter (local)", *args),
                     jitter_rap_percent=100 * call(pp, "Get jitter (rap)", *args),
                     ppq5_percent=100 * call(pp, "Get jitter (ppq5)", *args))
        except Exception:
            pass                          # too few voiced periods in the segment
    return s


def _pose_seg(raw, der, a, b) -> dict:
    r, d = _slice(raw, "time_s", a, b), _slice(der, "time_s", a, b)
    f = pose_features(r, d)
    f.pop("duration_s", None)
    return f


def _semg_seg(win, proc, fs, ref, a_e, b_e, cfg, min_cov=0.5) -> dict:
    cov_t = max(0.0, min(b_e, proc.time_s.iloc[-1]) - max(a_e, proc.time_s.iloc[0])) / (b_e - a_e)
    out = {"emg_coverage_frac": cov_t}
    if cov_t < min_cov:
        return out
    h = cfg.win_s / 2
    t = win["t_center_s"].to_numpy()
    w = win[(t - h >= a_e) & (t + h <= b_e)].reset_index(drop=True)      # windows fully inside the segment
    pt = proc["time_s"].to_numpy()
    m = (pt >= a_e) & (pt < b_e)
    if len(w) == 0 or m.sum() == 0:
        return out
    p = SimpleNamespace(clean=proc["clean"].to_numpy()[m], fs=fs)
    out.update(trial_features(p, w, cfg, ref=ref))
    out["artifact_frac"] = float(proc["artifact"].to_numpy()[m].mean())
    return out


def run_segments(manifest: pd.DataFrame, segments: pd.DataFrame, out_dir: str | Path,
                 emg_offset: str = "auto", audio_cfg: AudioCfg | None = None, semg_cfg=SEMG_CFG,
                 issues: list | None = None) -> pd.DataFrame:
    out = Path(out_dir)
    sdir = out / "segments"
    sdir.mkdir(parents=True, exist_ok=True)
    issues = list(issues or [])
    acfg = audio_cfg or AudioCfg()

    sync = {}
    sp = out / "sync" / "sync_estimates.csv"
    if sp.exists():
        sync = {r.session_key: (r.offset_s, bool(r.usable)) for r in pd.read_csv(sp).itertuples()}
    elif emg_offset == "auto":
        issues.append("[sync] no sync_estimates.csv -> sEMG offset assumed 0 for every trial (run the sync stage)")
    atf = out / "audio" / "audio_trial_features.csv"
    tonics = dict(pd.read_csv(atf)[["session_key", "tonic_hz"]].values) if atf.exists() else {}

    known = set(manifest.session_key)
    for k in sorted(set(segments.session_key) - known):
        issues.append(f"[match] segments for {k} but no usable recording in manifest -> skipped")

    try:
        import parselmouth
    except Exception:
        parselmouth = None

    rows = []
    for r in manifest.itertuples():
        segs = segments[segments.session_key == r.session_key]
        if segs.empty:
            issues.append(f"[match] {r.session_key}: in manifest but no segments in sheet")
            continue
        stem = f"{r.participant}{r.trial}_{r.raag}"
        print(f"[segments] {stem}: {len(segs)} segments")

        frames = snd = raw = der = win = proc = None
        fa = out / "audio" / "frames" / f"{stem}_frames.csv.gz"
        if fa.exists():
            frames = pd.read_csv(fa)
            wav = out / "audio" / "wav" / f"{stem}.wav"
            snd = parselmouth.Sound(str(wav)) if parselmouth and wav.exists() else None
        fr_, fd_ = out / "video" / "pose_raw" / f"{stem}_pose.csv.gz", out / "video" / "pose_derived" / f"{stem}_pose_derived.csv.gz"
        if fr_.exists() and fd_.exists():
            raw, der = pd.read_csv(fr_), pd.read_csv(fd_)
        emg_folder = getattr(r, "emg_folder", None)
        fw = out / "semg" / "window_features" / f"{emg_folder}.csv"
        fp = out / "semg" / "processed" / f"{emg_folder}.csv.gz"
        fs = ref = None
        if isinstance(emg_folder, str) and fw.exists() and fp.exists():
            win, proc = pd.read_csv(fw), pd.read_csv(fp)
            fs = 1.0 / float(np.median(np.diff(proc.time_s.to_numpy())))
            _, thr, rest, _ = detect_bursts(win["t_center_s"].to_numpy(), win["rms"].to_numpy(),
                                            win["valid"].to_numpy().astype(bool), semg_cfg)
            ref = (rest, thr)                       # burst threshold from the whole trial, shared by all its segments

        off, src = 0.0, "zero"
        if emg_offset == "auto" and r.session_key in sync:
            o, usable = sync[r.session_key]
            if usable and np.isfinite(o):
                off, src = float(o), "sync"
            else:
                src = "zero (sync unreliable)"
        elif emg_offset == "auto":
            src = "zero (no sync)"

        vdur = getattr(r, "video_duration_s", np.nan)
        for s in segs.itertuples():
            if pd.notna(vdur) and s.end_s > vdur + 1:
                issues.append(f"[time] {r.session_key}/{s.segment}: ends at {s.end_s:g}s but video is {vdur:.1f}s long")
            row = dict(session_key=r.session_key, participant=r.participant, raag=r.raag, trial=int(r.trial),
                       segment=s.segment, start_s=s.start_s, end_s=s.end_s, seg_dur_s=s.end_s - s.start_s,
                       emg_offset_s=off, emg_offset_source=src)
            parts = {}
            if frames is not None:
                parts["audio"] = _audio_seg(frames, snd, tonics.get(r.session_key, np.nan), s.start_s, s.end_s, acfg)
            if raw is not None:
                parts["pose"] = _pose_seg(raw, der, s.start_s, s.end_s)
            if win is not None:
                parts["semg"] = _semg_seg(win, proc, fs, ref, s.start_s - off, s.end_s - off, semg_cfg)
            for pre, d in parts.items():
                row.update({f"{pre}_{k}": v for k, v in d.items()})
            rows.append(row)

    df = pd.DataFrame(rows)
    segments.to_csv(sdir / "segments_clean.csv", index=False)
    df.to_csv(sdir / "segment_features.csv", index=False)
    (sdir / "segments_issues.txt").write_text("\n".join(issues) if issues else "none")
    print(f"segment_features.csv: {len(df)} rows; {len(issues)} issue(s) -> {sdir / 'segments_issues.txt'}")
    return df
