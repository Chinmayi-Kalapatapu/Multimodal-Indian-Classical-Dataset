"""
All tunable parameters live here so the scripts stay free of magic numbers.
Edit this file (or pass a modified Config) rather than editing the logic.
"""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Config:
    # ---- acquisition -------------------------------------------------------
    fs: float = 1000.0              # nominal sampling rate (Hz); overridden by metadata if present
    adc_max: float = 1023.0         # 10-bit ADC (used only for clipping detection)
    adc_min: float = 0.0

    # ---- filtering ---------------------------------------------------------
    mains_hz: float = 50.0          # India = 50 Hz.  (Old pipeline notched 100 Hz -> wrong.)
    estimate_mains: bool = True     # find the real mains frequency per recording (measured 50.24 Hz, not 50.00)
    mains_search_hz: float = 0.6    # search 50 +/- this
    notch_q: float = 30.0
    check_harmonics: bool = True    # only notch a harmonic if a real peak is found
    harmonic_peak_ratio: float = 4.0  # peak PSD / local-median PSD to count as interference
    bandpass_hz: Tuple[float, float] = (20.0, 450.0)   # fs=1 kHz -> Nyquist 500 Hz
    bandpass_order: int = 4

    # ---- artifact handling -------------------------------------------------
    spike_sigma: float = 15.0       # |x| > k * robust sigma => hard-masked (extreme transients only)
    spike_dilate_s: float = 0.025   # grow mask by +/- this many seconds
    review_sigma: float = 8.0       # softer level: listed for manual review (video check), NOT removed
    review_min_gap_s: float = 0.5   # merge review events closer than this

    # ---- windowing ---------------------------------------------------------
    win_s: float = 0.250
    hop_s: float = 0.125
    max_window_artifact_frac: float = 0.02   # windows above this are excluded from trial stats
    zc_slope_deadband: float = 1.0  # ADC counts; ignores noise-level zero crossings / slope changes

    # ---- spectral ----------------------------------------------------------
    nfft: int = 512
    bands_hz: List[Tuple[str, float, float]] = field(default_factory=lambda: [
        ("low_20_60", 20, 60), ("mid_60_120", 60, 120),
        ("high_120_250", 120, 250), ("vhigh_250_450", 250, 450)])

    # ---- activation / bursts (no rest recording available -> relative to trial) --
    rest_percentile: float = 10.0
    active_percentile: float = 95.0
    activation_fraction: float = 0.25  # thr = rest + f*(p95 - rest)
    min_burst_s: float = 0.100
    merge_gap_s: float = 0.100

    # ---- envelope ----------------------------------------------------------
    envelope_win_s: float = 0.100

    # ---- cross-trial -------------------------------------------------------
    norm_len: int = 200             # points for time-normalised envelope
    low_corr_flag: float = 0.30     # rep flagged if mean envelope corr with its siblings < this
    outlier_mad: float = 3.0
    expected_reps: int = 3


DEFAULT = Config()
