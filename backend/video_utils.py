"""Video helpers for large CCTV files, unsupported codec conversion, and safe frame reading."""

from __future__ import annotations

import json
import logging
import queue
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".dav", ".asf", ".ts", ".m4v", ".webm"}


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def ffprobe_info(video_path: Path) -> Dict[str, Any]:
    """Query container/stream metadata via ffprobe when OpenCV returns incomplete metadata."""
    if not has_ffprobe() or not video_path.exists():
        return {}
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return {}
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    vstream = streams[0] if streams else {}
    fmt = data.get("format", {})

    fps = 0.0
    for rate_key in ("avg_frame_rate", "r_frame_rate"):
        raw = str(vstream.get(rate_key, "0/1"))
        if "/" in raw:
            num, den = raw.split("/", 1)
            try:
                if float(den) > 0:
                    cand = float(num) / float(den)
                    if 1.0 <= cand <= 120.0:
                        fps = cand
                        break
            except ValueError:
                pass

    duration_sec = 0.0
    for d in (vstream.get("duration"), fmt.get("duration")):
        try:
            if d is not None and float(d) > 0:
                duration_sec = float(d)
                break
        except (TypeError, ValueError):
            pass

    nb_frames = 0
    try:
        nb_frames = int(vstream.get("nb_frames") or 0)
    except (TypeError, ValueError):
        nb_frames = 0
    if nb_frames <= 0 and duration_sec > 0 and fps > 0:
        nb_frames = int(round(duration_sec * fps))

    return {
        "codec_name": vstream.get("codec_name", ""),
        "width": int(vstream.get("width") or 0),
        "height": int(vstream.get("height") or 0),
        "fps": fps,
        "duration_sec": duration_sec,
        "total_frames": nb_frames,
    }


def probe_video_cv2(video_path: Path, default_fps: float = 25.0) -> Tuple[bool, float, int, int, int, str]:
    """Return (readable, fps, total_frames, width, height, err_reason)."""
    if not video_path.exists():
        return False, 0.0, 0, 0, 0, f"File does not exist: {video_path}"
    if video_path.stat().st_size == 0:
        return False, 0.0, 0, 0, 0, f"File is empty (0 bytes): {video_path.name}"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, 0.0, 0, 0, 0, f"OpenCV could not open container/codec: {video_path.name}"

    ok, frame = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    if not ok or frame is None or frame.size == 0:
        return False, 0.0, 0, 0, 0, f"First frame is unreadable or corrupted in: {video_path.name}"

    if w <= 0 or h <= 0:
        h, w = frame.shape[:2]

    if fps < 1.0 or fps > 120.0:
        fps = 0.0

    # Supplement missing metadata via ffprobe (common in Dahua ch2 .dav files!)
    if total_frames <= 0 or fps <= 0.0:
        pinfo = ffprobe_info(video_path)
        if fps <= 0.0 and pinfo.get("fps", 0) > 0:
            fps = float(pinfo["fps"])
        if total_frames <= 0 and pinfo.get("total_frames", 0) > 0:
            total_frames = int(pinfo["total_frames"])

    return True, fps, total_frames, w, h, ""


def convert_to_mp4(src_path: Path, cache_dir: Path, fast_remux: bool = True, default_fps: float = 25.0) -> Path:
    """Remux or transcode an unsupported/.dav video to standard H.264 MP4 via ffmpeg."""
    if not has_ffmpeg():
        raise RuntimeError(
            f"Cannot decode '{src_path.name}' directly with OpenCV and ffmpeg is not installed. "
            "Install ffmpeg (e.g., `winget install Gyan.FFmpeg`) or convert the video to .mp4 first."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = cache_dir / f"{src_path.stem}_{src_path.stat().st_size}.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 0:
        ok, fps, _, _, _, _ = probe_video_cv2(out_mp4, default_fps=default_fps)
        if ok:
            return out_mp4

    if fast_remux:
        cmd_copy = [
            "ffmpeg", "-y",
            "-fflags", "+genpts+igndts+discardcorrupt",
            "-err_detect", "ignore_err",
            "-i", str(src_path),
            "-map", "0:v:0",
            "-c:v", "copy",
            "-an",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        logger.info("Remuxing %s -> %s (monotonic DTS stream copy)", src_path.name, out_mp4.name)
        res = subprocess.run(cmd_copy, capture_output=True, text=True)
        if res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            ok, fps, total_f, _, _, _ = probe_video_cv2(out_mp4, default_fps=default_fps)
            if ok and fps > 0 and total_f > 0:
                return out_mp4

    # Fallback: re-encode to H.264 MP4 (handles proprietary headers or broken frames)
    cmd_trans = [
        "ffmpeg", "-y", "-err_detect", "ignore_err", "-i", str(src_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-an", "-movflags", "+faststart",
        str(out_mp4),
    ]
    logger.info("Transcoding %s -> %s (libx264)", src_path.name, out_mp4.name)
    res2 = subprocess.run(cmd_trans, capture_output=True, text=True)
    if res2.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        err_tail = (res2.stderr or "").strip()[-400:]
        raise RuntimeError(f"Video file '{src_path.name}' appears corrupted or unsupported (ffmpeg failed): {err_tail}")
    ok, _, _, _, _, err = probe_video_cv2(out_mp4, default_fps=default_fps)
    if not ok:
        raise RuntimeError(f"Converted video is unreadable ({err})")
    return out_mp4


def prepare_video_for_opencv(
    video_path: Path,
    cache_dir: Path,
    default_fps: float = 25.0,
) -> Tuple[Path, Dict[str, Any]]:
    """Ensure a video (including .dav or unsupported codecs) is readable by OpenCV."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if video_path.stat().st_size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {video_path.name}")

    readable, fps, total_frames, w, h, err_reason = probe_video_cv2(video_path, default_fps=default_fps)
    converted = False

    # Always remux .dav files so Dahua mid-stream timestamp discontinuities never cut videos short!
    is_dav = video_path.suffix.lower() == ".dav"
    if is_dav and readable and not has_ffmpeg():
        logger.warning("ffmpeg is not installed: reading '%s' directly. Installing ffmpeg makes .dav reading safer.", video_path.name)
    elif not readable or is_dav:
        video_path = convert_to_mp4(video_path, cache_dir, default_fps=default_fps)
        readable, fps, total_frames, w, h, err_reason = probe_video_cv2(video_path, default_fps=default_fps)
        converted = True
        if not readable:
            raise RuntimeError(f"Video remains unreadable after conversion: {err_reason}")

    fps_assumed = False
    if fps <= 0.0:
        fps = default_fps
        fps_assumed = True
        logger.warning("'%s' lacks FPS metadata; using configured fallback %.1f fps.", video_path.name, fps)

    return video_path, {
        "converted": converted,
        "fps": fps,
        "fps_assumed": fps_assumed,
        "total_frames": total_frames,
        "width": w,
        "height": h,
    }


def list_local_videos(path_str: str) -> List[Path]:
    """Resolve a local file path or folder path into sorted video paths."""
    p = Path(path_str.strip().strip('"'))
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")
    if p.is_file():
        return [p]
    vids = sorted(
        f for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTS
    )
    if not vids:
        raise FileNotFoundError(f"No video files ({', '.join(sorted(SUPPORTED_VIDEO_EXTS))}) found in: {p}")
    return vids


def is_frame_valid(frame: Optional[np.ndarray]) -> bool:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if frame.ndim != 3 or frame.shape[0] < 16 or frame.shape[1] < 16:
        return False
    return True


class PrefetchCapture:
    """cv2.VideoCapture that decodes ahead in a second thread. Same frames in the same order."""

    def __init__(self, path: str, ahead: int = 16) -> None:
        self._path, self._cap, self._ahead = path, cv2.VideoCapture(path), ahead
        self._q: "queue.Queue[Tuple[bool, Any]]" = queue.Queue(ahead)
        self._stop, self._thread = threading.Event(), None

    def isOpened(self) -> bool:
        return self._cap.isOpened()

    def _run(self, q: Any, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                item = self._cap.read()
            except Exception:
                item = (False, None)
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def _halt(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._thread, self._q, self._stop = None, queue.Queue(self._ahead), threading.Event()

    def read(self) -> Tuple[bool, Any]:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, args=(self._q, self._stop), daemon=True)
            self._thread.start()
        return self._q.get()

    def set(self, prop: int, value: float) -> bool:
        self._halt()
        return self._cap.set(prop, value)

    def skip(self, n: int, stop: Optional[threading.Event] = None, tell: Any = None) -> bool:
        """Go to picture n by reading over the ones before it. Jumping there lands on another picture in
        recordings with small time gaps, and then vehicles are counted twice or lost. False = not possible."""
        self._halt()
        self._cap.release()
        self._cap = cv2.VideoCapture(self._path)
        for i in range(n):
            if i % 500 == 0:
                if stop is not None and stop.is_set():
                    return True
                if tell is not None:
                    tell(i / n)
            if not self._cap.grab():
                return False
        return True

    def release(self) -> None:
        self._halt()
        self._cap.release()


def detect_visibility_mode(frame_bgr: Optional[np.ndarray]) -> str:
    """"normal" (day), "night" or "foggy", from one picture."""
    if not is_frame_valid(frame_bgr):
        return "normal"
    f = cv2.resize(frame_bgr, (480, 540), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray[:200])) < 88.0:  # upper part of the picture: sky and trees, away from headlights on the road
        return "night"
    # Haze lifts the darkest spots everywhere, flattens contrast and washes out colour
    dark = float(cv2.erode(f.min(axis=2), np.ones((15, 15), np.uint8)).mean())
    sat = float(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean())
    return "foggy" if dark > 95.0 and float(gray.std()) < 42.0 and sat < 50.0 else "normal"


def enhance_frame_for_fog_or_night(frame_bgr: np.ndarray) -> np.ndarray:
    """Fast dehaze + low-light contrast enhancement for foggy or night CCTV frames.

    1. Adaptive gamma lift when mean brightness is low (helps night footage without clipping lights).
    2. Mild percentile contrast stretch to clear flat grey haze/fog.
    3. LAB CLAHE local contrast + gentle sharpening so vehicle edges pop for detection.
    """
    out = frame_bgr
    mean_luma = float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean())
    if mean_luma < 95.0:
        gamma = float(np.clip(np.log(120.0 / 255.0) / np.log(max(mean_luma, 8.0) / 255.0), 0.45, 0.90))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    lo, hi = np.percentile(l_ch, (2, 98))
    if hi - lo > 12:
        l_ch = np.clip((l_ch.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(out, (0, 0), 1.4)
    return cv2.addWeighted(out, 1.25, blur, -0.25, 0)
