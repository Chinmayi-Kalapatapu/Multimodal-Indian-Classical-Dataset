"""
One place that decides "which recording is this?" for every modality.

Naming rule (confirmed): every video/audio/EMG label contains NAME + TRIAL NUMBER (1-3) + RAAG,
in ANY order and with any separator (_ - space).  All of these are the same recording:

    Ayushma3_Yaman.mp4   Yaman_Ayushma3.mp4   yaman-ayushma-3.MOV   3_Ayushma_Yaman

Raags: bhupali, bhairav, yaman (spelling aliases below).  Trials: 1..EXPECTED_TRIALS.

session_key = "participant|raag|trial" is the join key across audio, pose and sEMG.

EMG folders written by the acquisition app use numeric ids in metadata.json
(participant "1", raag "1", repetition 1).  Those need a lookup table, id_map.csv
(columns: kind,id,name   e.g.  participant,1,ayushma   raag,1,yaman).  Without it the
trial is flagged, never guessed.
"""
from __future__ import annotations
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

RAAG_ALIASES = {
    "bhupali": "bhupali", "bhopali": "bhupali", "bhoopali": "bhupali", "bhupaali": "bhupali",
    "yaman": "yaman", "yeman": "yaman", "yamann": "yaman",
    "bhairav": "bhairav", "bhairon": "bhairav",     # NOT bhairavi: that is a different raag
}
KNOWN_RAAGS = {"bhupali", "yaman", "bhairav"}
EXPECTED_TRIALS = 4
_FILLER = {"complete", "raag", "rep", "trial", "video", "emg", "audio", "t"}


def canon_raag(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = s.strip().lower()
    return RAAG_ALIASES.get(s, s)


@dataclass
class Identity:
    participant: Optional[str]
    raag: Optional[str]
    trial: Optional[int]
    raw: str
    trial_inferred: bool = False
    ok: bool = True
    issue: str = ""

    @property
    def key(self) -> str:
        return f"{self.participant}|{self.raag}|{self.trial}"

    @property
    def stem(self) -> str:
        return f"{self.participant}{self.trial}_{self.raag}"


def parse_label(label: str) -> Identity:
    """Order-agnostic parse of a name like 'Ayushma3_Yaman' or '2-bhairav-Hiyanshi'."""
    stem = Path(label).stem if re.search(r"\.\w{2,4}$", label) else label
    # split letters from digits, then on any non-alphanumeric
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", "_", stem)) if t]
    raag, trial, names, issues = None, None, [], []
    for t in toks:
        tl = t.lower()
        if tl in RAAG_ALIASES:
            if raag and canon_raag(tl) != raag:
                issues.append("two different raags in label")
            raag = canon_raag(tl)
        elif tl.isdigit():
            if trial is not None and int(tl) != trial:
                issues.append("more than one number in label")
            trial = int(tl)
        elif tl in _FILLER:
            continue
        else:
            names.append(tl)
    if len(names) > 1:
        issues.append(f"more than one name-like token: {names}")
    name = names[0] if names else None
    if raag is None:
        issues.append("no known raag (bhupali/bhairav/yaman)")
    if name is None:
        issues.append("no participant name")
    inferred = trial is None
    if inferred:
        issues.append("no trial number -> assumed 1")
        trial = 1
    elif not 1 <= trial <= EXPECTED_TRIALS:
        issues.append(f"trial {trial} outside 1..{EXPECTED_TRIALS}")
    hard = name is None or raag is None or any("more than" in i or "two different" in i or "outside" in i for i in issues)
    return Identity(name, raag, trial, label, trial_inferred=inferred, ok=not hard, issue="; ".join(issues))


def parse_video_name(path: str | Path) -> Identity:
    return parse_label(Path(path).stem)


def load_id_map(path: str | Path = "id_map.csv") -> Dict[str, Dict[str, str]]:
    m: Dict[str, Dict[str, str]] = {"participant": {}, "raag": {}}
    p = Path(path)
    if p.exists():
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                m[r["kind"].strip().lower()][str(r["id"]).strip()] = r["name"].strip().lower()
    return m


def parse_emg(folder_name: str, meta: dict | None = None, id_map: dict | None = None) -> Identity:
    """Folder name / metadata.json -> Identity.
    Named labels ('ayushma2_bhopali_...') parse like videos.  Numeric acquisition ids
    (participant '1', raag '1', repetition 1) are resolved through id_map.csv."""
    meta = meta or {}
    id_map = id_map or load_id_map()
    ptag, rtag = str(meta.get("participant", "")).strip(), str(meta.get("raag", "")).strip()
    if ptag.isdigit() or rtag.isdigit() or folder_name.split("_")[0].isdigit():
        ptag = ptag or folder_name.split("_")[0]
        rtag = rtag or folder_name.split("_")[1]
        name, raag = id_map["participant"].get(ptag), id_map["raag"].get(rtag)
        trial = meta.get("repetition")
        if not (name and raag and trial):
            return Identity(name, canon_raag(raag), trial, folder_name, ok=False,
                            issue=f"numeric ids participant={ptag} raag={rtag} rep={trial}: add them to id_map.csv")
        trial = int(trial)
        iss = "" if 1 <= trial <= EXPECTED_TRIALS else f"trial {trial} outside 1..{EXPECTED_TRIALS}"
        return Identity(name, canon_raag(raag), trial, folder_name, ok=not iss, issue=iss)
    toks = folder_name.split("_")          # timestamp / rep digits in the folder name must not be parsed
    return parse_label(f"{ptag}_{rtag}" if ptag and rtag else "_".join(toks[:2]))
