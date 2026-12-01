"""
Scan the repo and build manifest.csv: ONE ROW PER (participant, raag, trial) linking
video file <-> sEMG folder, with consistency checks.

manifest.csv is meant to be edited by hand: set `use` to 0 to drop a bad trial, or fix a wrong
match, then re-run any stage. Re-running `manifest` keeps your `use` / `notes` edits.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .identity import parse_video_name, parse_emg
from .media import probe_video
from semg.io_utils import discover_trials

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def _rel(p, root: Path) -> str:
    """Path relative to the data root, with forward slashes, so manifest.csv works on every teammate's machine."""
    try:
        return Path(os.path.relpath(os.path.abspath(p), os.path.abspath(root))).as_posix()   # abspath, NOT resolve: do not follow symlinks / Drive junctions
    except ValueError:                       # different drive on Windows -> keep absolute
        return str(p)


def scan_videos(root: Path, skip: List[Path]) -> list[Path]:
    vids = []
    for d, dirs, files in os.walk(root):
        dp = Path(d).resolve()
        dirs[:] = [x for x in dirs if not x.startswith(".") and (dp / x).resolve() not in skip]
        for f in files:
            if Path(f).suffix.lower() in VIDEO_EXT:
                vids.append(Path(d) / f)
    return sorted(vids)


def build_manifest(root: str | Path, out_dir: str | Path, probe: bool = True,
                   expected_trials: int = 3) -> pd.DataFrame:
    root, out_dir = Path(root), Path(out_dir)
    skip = [out_dir.resolve()]
    issues: list[str] = []
    rows: dict[str, dict] = {}
    dup_keys: set = set()

    # ---- videos
    for v in scan_videos(root, skip):
        ident = parse_video_name(v)
        if not ident.ok:
            issues.append(f"[video] cannot use {v.name}: {ident.issue}")
            continue
        if ident.issue:
            issues.append(f"[video] {v.name}: {ident.issue}")
        r = rows.setdefault(ident.key, dict(session_key=ident.key, participant=ident.participant,
                                            raag=ident.raag, trial=ident.trial))
        if "video_path" in r:
            dup_keys.add(ident.key)
            issues.append(f"[video] DUPLICATE for {ident.key}: {Path(r['video_path']).name} / {v.name} -> trial set to use=0")
            if v.stat().st_mtime < (root / r["video_path"]).stat().st_mtime:
                continue
        r["video_path"] = _rel(v, root)
        r["video_ext"] = v.suffix.lower()

    # ---- sEMG
    for t in discover_trials(root):
        ident = t.ident
        if not ident.ok:
            issues.append(f"[emg] skipped folder '{t.trial_id}': {ident.issue} (pilot/test recording?)")
            continue
        if ident.issue:
            issues.append(f"[emg] {t.trial_id}: {ident.issue}")
        r = rows.setdefault(ident.key, dict(session_key=ident.key, participant=ident.participant,
                                            raag=ident.raag, trial=ident.trial))
        if "emg_path" in r:
            dup_keys.add(ident.key)
            issues.append(f"[emg] DUPLICATE for {ident.key}: trial set to use=0")
            if str(t.timestamp) < str(r.get("emg_timestamp")):
                continue
        r["emg_path"] = _rel(t.source, root)
        r["emg_inner"] = t.inner
        r["emg_folder"] = t.trial_id
        r["emg_timestamp"] = t.timestamp
        r["emg_duration_s"] = t.meta.get("duration_seconds", np.nan)

    df = pd.DataFrame(rows.values())
    if df.empty:
        raise SystemExit(f"Nothing found under {root}")

    # ---- video probing + cross-modality checks
    if probe:
        for i, r in df.iterrows():
            if isinstance(r.get("video_path"), str):
                try:
                    p = probe_video(str(root / r["video_path"]))
                except Exception as e:
                    issues.append(f"[video] probe failed {r['video_path']}: {e}")
                    continue
                for k, v in p.items():
                    df.loc[i, f"video_{k}" if not k.startswith("video") else k] = v
                if p.get("avg_fps_ffprobe") and p.get("r_fps_ffprobe") and \
                        abs(p["avg_fps_ffprobe"] - p["r_fps_ffprobe"]) > 0.5:
                    issues.append(f"[video] {Path(r['video_path']).name}: variable frame rate "
                                  f"(avg {p['avg_fps_ffprobe']:.2f} vs {p['r_fps_ffprobe']:.2f}) - "
                                  "pose timestamps use real frame times, so this is handled")
    for c in ("video_path", "emg_path"):
        if c not in df:
            df[c] = np.nan
    df["has_video"] = df["video_path"].notna()
    df["has_emg"] = df["emg_path"].notna()
    df["status"] = np.select([df.has_video & df.has_emg, df.has_video, df.has_emg],
                             ["complete", "video_only", "emg_only"], "none")
    if "video_duration_s" in df:
        df["duration_diff_s"] = df["emg_duration_s"].astype(float) - df["video_duration_s"].astype(float)

    # ---- design check: trials per participant x raag
    for (p, rg), g in df.groupby(["participant", "raag"]):
        tr = sorted(g["trial"].astype(int))
        if tr != list(range(1, len(tr) + 1)):
            issues.append(f"[design] {p}/{rg}: trials {tr} are not consecutive from 1")
    for _, r in df[df.status != "complete"].iterrows():
        issues.append(f"[match] {r.session_key}: {r.status}")
    for _, r in df.iterrows():
        d = r.get("duration_diff_s", np.nan)
        if pd.notna(d) and abs(d) > 5:
            issues.append(f"[duration] {r.session_key}: sEMG {r.emg_duration_s:.1f}s vs video "
                          f"{r.video_duration_s:.1f}s (diff {d:+.1f}s) - sEMG may not cover the whole performance")

    # ---- keep user edits from a previous manifest
    mpath = out_dir / "manifest.csv"
    df["use"] = 1
    df["notes"] = ""
    if mpath.exists():
        old = pd.read_csv(mpath).set_index("session_key")
        for c in ("use", "notes"):
            if c in old:
                df[c] = df["session_key"].map(old[c]).fillna(df[c])
    for k in dup_keys:                      # duplicates are skipped: never silently pick one recording
        df.loc[df["session_key"] == k, "use"] = 0
        df.loc[df["session_key"] == k, "notes"] = "duplicate recording - skipped"
    df = df.sort_values(["participant", "raag", "trial"]).reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(mpath, index=False)
    (out_dir / "manifest_issues.txt").write_text("\n".join(issues) if issues else "none")
    return df, issues


def load_manifest(out_dir: str | Path, need: str | None = None, root: str | Path | None = None) -> pd.DataFrame:
    """need: 'video' | 'emg' | None -> rows with use==1 and that modality present.
    root: folder that holds video/ and the EMG recordings ON THIS MACHINE; relative manifest paths are
    resolved against it (absolute paths from an older manifest are left alone)."""
    df = pd.read_csv(Path(out_dir) / "manifest.csv")
    df = df[df["use"].astype(int) == 1]
    for c in ("video_path", "emg_path"):
        if c in df:
            def res(p):
                if not isinstance(p, str) or Path(p).is_absolute():
                    return p
                if root is None and need is None:
                    return p                  # sync / segments / aggregate never open the media files
                if root is None:
                    raise SystemExit(f"manifest has relative paths ({p}); pass --root <your data folder> or set HTI_ROOT")
                return str(Path(root) / p)
            df[c] = df[c].map(res)
    if need == "video":
        df = df[df["video_path"].notna()]
    elif need == "emg":
        df = df[df["emg_path"].notna()]
    return df.reset_index(drop=True)
