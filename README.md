# Multimodal Indian Classical Singing Analysis

This project processes singing-session video and surface EMG (sEMG) recordings, extracts interpretable audio, pose, and muscle-activity features, and joins the resulting trial summaries. An optional analysis compares those features with human ratings.

The pipeline uses signal processing, handcrafted features, and MediaPipe pose landmarks. The rating comparison uses Ridge regression; it is not an end-to-end neural network trained on raw recordings.

## What the pipeline does

- **Audio:** Extracts audio from video, estimates pitch with `librosa.pyin`, estimates or applies the singer's tonic (Sa), and calculates pitch, loudness, spectral, and voice-quality summaries.
- **Video:** Uses the pretrained MediaPipe Pose Landmarker Lite to track 33 body landmarks and derive posture, head/wrist movement, and gesture features.
- **sEMG:** Removes mains interference, band-pass filters the signal, flags artifacts, and calculates windowed signal, spectral, and activation-burst features.
- **Trial-level fusion:** Joins audio, pose, and sEMG summaries using a shared `participant|raag|trial` session key.
- **Optional segment analysis:** Calculates modality features over named sections such as aaroh, avroh, pakad, and bandish.
- **Optional rating comparison:** Selects features within training folds and evaluates Ridge regression using leave-one-singer-out validation.

## Expected input layout

The `--root` directory should contain video recordings and sEMG trial folders. For example:

```text
<data-root>\
  video\
    Ayushma1_Bhupali.mp4
    Hiyanshi4_Yaman.MOV
  Candy_BioAmp_Recordings\
    ayushma1_bhopali_Complete_Raag_rep1_<timestamp>\
      raw_signal.csv
      metadata.json
```

The identity parser uses trailing digits in the participant tag as the trial number (`ayushma2` means participant `ayushma`, trial 2). The `rep1` in an sEMG folder is the acquisition counter, not the singing trial number. Raag spellings are canonicalized (for example, `bhopali` becomes `bhupali`).

## Setup

Use a supported Python environment and install the listed dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On the first video-processing run, the pose model is downloaded into the models directory. Audio is extracted from the video files, so separate audio recordings are not required by the standard pipeline.

## Run the feature pipeline

Quote Windows paths that contain spaces. Replace `<data-root>` with the local recordings directory:

```powershell
python run_pipeline.py manifest --root "<data-root>" --out analysis
```

Review `analysis/manifest_issues.txt` and `analysis/manifest.csv`. The manifest can be edited to exclude trials by setting `use` to `0`. Then run the stages:

```powershell
python run_pipeline.py audio --out analysis
python run_pipeline.py video --out analysis
python run_pipeline.py semg --root "<data-root>" --out analysis
python run_pipeline.py sync --out analysis
python run_pipeline.py aggregate --out analysis
```

Or run the main stages in order with:

```powershell
python run_pipeline.py all --root "<data-root>" --out analysis
```

For a subset, add options such as `--participant ayushma --raag yaman`. For a quick pose test, use `--max-frames 300`.

## Feature extraction details

### Audio

Audio is converted to mono at 44.1 kHz, high-pass filtered at 100 Hz, and peak-normalized. pYIN estimates pitch between C3 and C6 using 2,048-sample frames and a 256-sample hop. Frames below the configured voiced-probability threshold are treated as unvoiced. Tonic estimates are pooled across a participant's trials unless an override is supplied. Pitch features are expressed relative to Sa where applicable.

Trial summaries include voiced fraction, pitch variability and change, RMS loudness, spectral centroid/bandwidth/rolloff, zero-crossing rate, and Praat jitter measures. Frame-level pitch and spectral tracks are also saved.

### Video pose

MediaPipe Pose Landmarker Lite detects one pose per frame. Low-visibility landmarks are masked; short gaps are interpolated and coordinates are median-filtered. Derived signals include shoulder/head tilt, torso inclination, head position, wrist height, and movement speed. Movement is normalized by shoulder width and elapsed time.

### sEMG

Sampling rate is read from metadata when available (configured fallback: 1,000 Hz). Mains frequency is estimated around 50 Hz; notch filtering is followed by a 20-450 Hz bandpass. Extreme transients and clipped samples are masked, while review-level events are retained for inspection.

Features are calculated in 250 ms windows with a 125 ms hop. They include RMS, mean absolute value, waveform length, zero crossings, slope-sign changes, mean/median frequency, spectral entropy, frequency-band power, and activation-burst summaries. Burst detection uses a relative threshold because a separate resting baseline is not available.

## Main outputs

Generated files go under the selected output directory (usually `analysis/`):

- `manifest.csv` and `manifest_issues.txt`: trial matching and data-quality issues.
- `audio/audio_trial_features.csv` and `audio/frames/`: trial summaries and frame-level audio features.
- `video/pose_trial_features.csv`, `video/pose_raw/`, and `video/pose_derived/`: pose summaries and tracks.
- `semg/trial_features.csv`, `semg/window_features/`, `semg/bursts/`, and `semg/report.md`: sEMG features, intermediate signals, and QC report.
- `sync/sync_estimates.csv`: estimated offset between sEMG and the audio/video clock.
- `all_trial_features.csv`: outer-joined trial-level feature table with modality-prefixed columns.
- `repeatability_*_reliability.csv` and `repeatability_*_group_summary.csv`: feature repeatability summaries.
- `segments/segment_features.csv`: optional segment-level features.

Read the corresponding `*_issues.txt` files and the sEMG report before interpreting results.

## Optional segment analysis

Run after audio, video, sEMG, and sync have been processed:

```powershell
python run_pipeline.py segments --out analysis --segments "Segments.xlsx" --emg-offset auto
```

Segment times are on the video clock. Audio is extracted from that video and uses the same clock. sEMG is shifted only when its sync estimate is marked usable; otherwise the offset is zero. Check `emg_offset_s`, `emg_offset_source`, and `semg_emg_coverage_frac` in the output, and review `segments_issues.txt`.

## Optional rating comparison

The comparison script expects aggregated trial features plus rating and swara-summary files produced by the associated rating-analysis workflow:

```powershell
python compare_modalities.py --analysis analysis --mistakes mistakes --out compare2 --annotator mukund
```

For each rating target and leave-one-singer-out fold, it selects the five most associated features from the training singers using absolute Spearman correlation, imputes missing values using training medians, standardizes features, and fits Ridge regression (`alpha=10`). The comparison reports MAE against a training-mean baseline, skill, rank/concordance measures, and permutation tests.

The current saved comparison is small (21 complete rated trials from four singers). Treat its results as exploratory, not as evidence of broad generalization. The script defaults to one annotator; combining annotators averages their ratings per trial and can change the target labels.

## Data handling

Raw recordings, participant identifiers, rating files, and participant-level generated outputs may contain sensitive information. Do not commit or publish them unless sharing is explicitly authorized and consistent with participant consent. Keep local data and generated analysis outputs out of version control; share code and non-identifying documentation instead.
