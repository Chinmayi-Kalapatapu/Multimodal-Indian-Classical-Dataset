"""Discover and load trial folders / zips.

Expected trial layout (one folder, or one .zip of that folder):

    <participant>_<raag>_<task>_rep<N>_<YYYYMMDD>_<HHMMSS>/
        raw_signal.csv        time_s, timer_counter, adc_counts, status
        filtered_signal.csv   (old 100 Hz-notch output - IGNORED, we re-filter from raw)
        metadata.json         participant, raag, task, repetition, stats, ...
        *.png

Metadata.json is the primary source of identity; the folder name is the fallback.
"""
from __future__ import annotations
import io, json, re, zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

FOLDER_RE = re.compile(
    r"^(?P<participant>[^_]+)_(?P<raag>[^_]+)_(?P<task>.+)_rep(?P<rep>\d+)_(?P<ts>\d{8}_\d{6})$")


@dataclass
class Trial:
    trial_id: str
    participant: str
    raag: str
    task: str
    rep: int
    timestamp: Optional[str]
    source: Path                       # folder or zip
    inner: str = ""                    # sub-folder inside zip ("" for folders)
    meta: dict = field(default_factory=dict)
    ident: object = None               # hti.identity.Identity

    @property
    def group(self):
        return (self.participant, self.raag, self.task)


def _parse_name(name: str) -> dict:
    m = FOLDER_RE.match(name)
    return m.groupdict() if m else {}


def _make_trial(name: str, meta: dict, source: Path, inner: str) -> Trial:
    """Identity comes from hti.identity: 'ayushma2' -> participant 'ayushma', trial 2.
    (The 'rep1' in the folder name is the acquisition counter, always 1 in this repo.)"""
    from hti.identity import parse_emg
    ident = parse_emg(name, meta)
    t = Trial(
        trial_id=name,
        participant=ident.participant or "unparsed",
        raag=ident.raag or "unknown",
        task=str(meta.get("task", _parse_name(name).get("task", "unknown"))),
        rep=ident.trial if ident.trial is not None else 0,
        timestamp=meta.get("recording_timestamp", _parse_name(name).get("ts")),
        source=source, inner=inner, meta=meta)
    t.ident = ident
    return t


def discover_trials(root: str | Path) -> List[Trial]:
    """Find every trial under `root` (folders and/or .zip files, any depth)."""
    root = Path(root)
    trials: List[Trial] = []
    seen = set()

    # 1) plain folders
    for raw in root.rglob("raw_signal.csv"):
        d = raw.parent
        meta_path = d / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else {}
        trials.append(_make_trial(d.name, meta, d, ""))
        seen.add(d.name)

    # 2) zip archives (read in memory, nothing is extracted to disk)
    zips = [root] if root.suffix == ".zip" else root.rglob("*.zip")
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith("raw_signal.csv"):
                    inner = n[: -len("raw_signal.csv")].rstrip("/")
                    name = Path(inner).name or z.stem
                    if name in seen:
                        continue
                    mp = f"{inner}/metadata.json" if inner else "metadata.json"
                    meta = json.loads(zf.read(mp).decode("utf-8-sig")) if mp in zf.namelist() else {}
                    trials.append(_make_trial(name, meta, z, inner))
                    seen.add(name)

    trials.sort(key=lambda t: (t.participant, t.raag, t.task, t.rep))
    return trials


def load_raw(trial: Trial) -> pd.DataFrame:
    """Return DataFrame[time_s, timer_counter, adc_counts, status] from raw_signal.csv."""
    if trial.source.suffix == ".zip":
        with zipfile.ZipFile(trial.source) as zf:
            p = f"{trial.inner}/raw_signal.csv" if trial.inner else "raw_signal.csv"
            df = pd.read_csv(io.BytesIO(zf.read(p)))
    else:
        df = pd.read_csv(trial.source / "raw_signal.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


def sampling_rate(df: pd.DataFrame, meta: dict, default: float) -> float:
    """Prefer the nominal rate in metadata; sanity check against timestamps."""
    fs = float(meta.get("nominal_sampling_rate_hz", default))
    t = df["time_s"].to_numpy()
    if len(t) > 10:
        fs_t = 1.0 / np.median(np.diff(t))
        if abs(fs_t - fs) / fs > 0.02:      # >2 % disagreement -> trust the timestamps
            return float(fs_t)
    return fs


def timing_qc(df: pd.DataFrame) -> dict:
    """Dropped / duplicated samples from the hardware timer counter."""
    c = df["timer_counter"].to_numpy()
    steps = np.diff(c)
    return {
        "missing_ticks": int(np.sum(steps[steps > 1] - 1)),
        "duplicate_ticks": int(np.sum(steps <= 0)),
        "nonzero_status": int((df["status"] != 0).sum()) if "status" in df else 0,
    }
