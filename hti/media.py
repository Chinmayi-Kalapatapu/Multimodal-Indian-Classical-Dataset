"""ffmpeg / video helpers that work on Windows without ffmpeg on PATH."""
from __future__ import annotations
import shutil, subprocess, json
from pathlib import Path


def find_ffmpeg() -> str:
    """System ffmpeg if present, else the binary bundled with `pip install imageio-ffmpeg`."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError("ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`.") from e


def extract_audio(video_path: str | Path, out_wav: str | Path, sr: int = 44100) -> Path:
    """Mono PCM wav at a fixed sample rate. Uses subprocess (safe with spaces in Windows paths)."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [find_ffmpeg(), "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sr),
           "-acodec", "pcm_s16le", str(out_wav), "-loglevel", "error"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"ffmpeg failed for {video_path}: {r.stderr.strip()[:300]}")
    return out_wav


def probe_video(path: str | Path) -> dict:
    """fps / frames / size / duration (OpenCV) + creation_time & rotation (ffprobe, if available)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    info["duration_s"] = info["n_frames"] / info["fps"] if info["fps"] else float("nan")
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            r = subprocess.run([ffprobe, "-v", "quiet", "-print_format", "json", "-show_format",
                                "-show_streams", str(path)], capture_output=True, text=True, timeout=30)
            j = json.loads(r.stdout)
            info["creation_time"] = j.get("format", {}).get("tags", {}).get("creation_time")
            v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
            # variable frame rate check: avg vs real base rate
            def fr(x):
                try:
                    a, b = x.split("/"); return float(a) / float(b)
                except Exception:
                    return float("nan")
            info["avg_fps_ffprobe"], info["r_fps_ffprobe"] = fr(v.get("avg_frame_rate", "")), fr(v.get("r_frame_rate", ""))
            info["audio_start_s"] = next((float(s.get("start_time", 0)) for s in j.get("streams", [])
                                          if s.get("codec_type") == "audio"), float("nan"))
            info["video_start_s"] = float(v.get("start_time", 0) or 0)
        except Exception:
            pass
    return info
