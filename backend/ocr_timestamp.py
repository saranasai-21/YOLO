"""Automatic CCTV timestamp localization, multi-frame OCR validation, and interval manager.

Key behaviors:
- Automatically locates the burned-in timestamp OSD region across corner bands
  using outlined-stroke & low-saturation ranking (or uses a user-drawn ROI).
- Restores anamorphic aspect ratio (e.g., 960x1080 -> 16:9), enlarges to ~85px height,
  and cleans the region with multiple OSD filters.
- Reads several frames and reconciles timestamps against video frame timing
  (never shifts digits silently; rejects unanchored mid-number matches!).
- If OCR stays unreadable, continues counting using elapsed video time, marks
  intervals "Time unverified", and supports regenerating Excel reports later
  without reprocessing the video.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OCRReading:
    frame_idx: int
    video_elapsed_sec: float
    raw_text: str
    parsed_dt: Optional[datetime]
    expected_dt: Optional[datetime]
    drift_sec: Optional[float]
    flag: str  # "", "OCR_UNREADABLE", "TIME_UNVERIFIED", "JUMP_FORWARD", "JUMP_BACKWARD", "VIDEO_GAP"


def parse_filename_datetime(filename: str) -> Optional[datetime]:
    """Extract YYYYMMDDHHMMSS timestamp commonly embedded in DVR/.dav filenames."""
    m = re.search(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])([01]\d|2[0-3])([0-5]\d)([0-5]\d)(?!\d)", filename)
    if not m:
        return None
    try:
        return datetime(
            int(m.group(1)), int(m.group(2)), int(m.group(3)),
            int(m.group(4)), int(m.group(5)), int(m.group(6)),
        )
    except ValueError:
        return None


class TimestampOCR:
    """Automatic burned-in CCTV timestamp locator and multi-frame reader."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        ocfg = cfg.get("ocr", {})
        self.enabled: bool = bool(ocfg.get("enabled", True))
        self.engine_name: str = str(ocfg.get("engine", "easyocr")).lower()
        self.languages: List[str] = list(ocfg.get("languages", ["en"]))
        self.auto_locate_osd: bool = bool(ocfg.get("auto_locate_osd", True))
        self.multi_frame_count: int = max(1, int(ocfg.get("multi_frame_count", 6)))
        self.multi_frame_step_seconds: float = float(ocfg.get("multi_frame_step_seconds", 1.0))
        self.sample_every_n_seconds: float = float(ocfg.get("sample_every_n_seconds", 15.0))
        self.max_drift_seconds: float = float(ocfg.get("max_drift_seconds", 5.0))
        self.max_video_gap_seconds: float = float(ocfg.get("max_video_gap_seconds", 10.0))
        self.unverified_time_label: str = str(ocfg.get("unverified_time_label", "Time unverified"))
        self.allowlist: str = str(ocfg.get("allowlist", "0123456789/-: "))
        self.formats: List[str] = list(
            ocfg.get(
                "datetime_formats",
                [
                    "%Y-%m-%d %H:%M:%S",
                    "%d-%m-%Y %H:%M:%S",
                    "%d/%m/%Y %H:%M:%S",
                    "%Y/%m/%d %H:%M:%S",
                    "%d-%m-%Y %I:%M:%S %p",
                    "%d/%m/%Y %I:%M:%S %p",
                ],
            )
        )
        self.preprocess_scale: float = float(ocfg.get("preprocess_scale", 3.0))
        self.use_clahe: bool = bool(ocfg.get("use_clahe", True))
        self._reader = None

    def _get_reader(self):
        if self._reader is not None:
            return self._reader
        if self.engine_name == "easyocr":
            import easyocr  # Apache-2.0

            use_gpu = False
            try:
                import torch
                use_gpu = torch.cuda.is_available()
            except Exception:
                use_gpu = False
            self._reader = easyocr.Reader(self.languages, gpu=use_gpu, verbose=False)
            return self._reader
        if self.engine_name == "pytesseract":
            import pytesseract  # Apache-2.0
            self._reader = pytesseract
            return self._reader
        raise ValueError(f"Unsupported OCR engine: {self.engine_name}")

    def _build_candidates(self, roi_bgr: np.ndarray, full_frame_shape: Tuple[int, int]) -> List[np.ndarray]:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        fh, fw = full_frame_shape
        bh = max(1, gray.shape[0])
        # Target ~90px character height; restore 16:9 aspect ratio if frame is horizontally squeezed (e.g. 960x1080)
        fy = max(1.5, min(4.5, 90.0 / bh))
        fx = fy * (1.85 if fw <= fh else 1.0)
        up = cv2.resize(gray, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)

        candidates: List[np.ndarray] = []

        # 1. White-core binary inverted (195 and 210)
        for thresh in (195, 210):
            _, mask = cv2.threshold(up, thresh, 255, cv2.THRESH_BINARY)
            inv = cv2.bitwise_not(mask)
            candidates.append(cv2.copyMakeBorder(inv, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255))

        # 2. Inverted raw grayscale (preserves anti-aliased strokes + black outline on bright sky!)
        candidates.append(cv2.copyMakeBorder(cv2.bitwise_not(up), 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255))

        # 3. Otsu inverted
        _, otsu = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidates.append(cv2.copyMakeBorder(cv2.bitwise_not(otsu), 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255))

        # 4. CLAHE enhanced grayscale
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            up_c = clahe.apply(up)
            candidates.append(cv2.copyMakeBorder(up_c, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=0))

        return candidates

    def _run_ocr_on_image(self, proc: np.ndarray) -> str:
        reader = self._get_reader()
        if self.engine_name == "easyocr":
            results = reader.readtext(proc, detail=0, paragraph=True, allowlist=self.allowlist)
            return " ".join(str(r) for r in results).strip()
        return str(reader.image_to_string(proc, config="--psm 7")).strip()

    def parse_datetime(self, raw_text: str) -> Optional[datetime]:
        """Parse timestamp strictly using word boundaries and cleaned separator spacing."""
        if not raw_text:
            return None
        cleaned = raw_text.replace("|", "1").replace("*", ":").replace("_", "/")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        # Normalize spaces around ':', '/', '-' (e.g., "17: 00: 00" -> "17:00:00")
        cleaned = re.sub(r"\s*([/:\-])\s*", r"\1", cleaned)

        # 1. Try formats WITH seconds first (never truncate '17:01 45' into '17:01:00'!)
        sec_formats = [f for f in self.formats if "%S" in f]
        min_formats = [f for f in self.formats if "%S" not in f]

        candidates = [cleaned]
        m = re.search(
            r"(?<!\d)(\d{2,4}[-/]\d{1,2}[-/]\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)(?!\d)",
            cleaned,
        )
        if m:
            candidates.insert(0, m.group(1))
        for cand in candidates:
            for fmt in sec_formats:
                try:
                    dt = datetime.strptime(cand, fmt)
                    if 2000 <= dt.year <= 2100:
                        return dt
                except ValueError:
                    continue

        # 2. Boundary-anchored fallback when '/' or ':' was dropped as a space or '-'
        m_dd = re.search(
            r"(?<!\d)(\d{2})[/\-\s]+(\d{2})[/\-\s]+(20\d{2})\s+(\d{2})[:\-\s]+(\d{2})[:\-\s]+(\d{2})(?!\d)",
            cleaned,
        )
        if m_dd:
            dd, mm, yyyy, hh, mi, ss = [int(g) for g in m_dd.groups()]
            try:
                return datetime(yyyy, mm, dd, hh, mi, ss)
            except ValueError:
                pass

        # Also allow missing second slash ONLY when day/month are unambiguous 2-digit groups separated by slash/space before 20xx
        m_dd2 = re.search(
            r"(?<!\d)(\d{2})[/\-](\d{2})(20\d{2})\s+(\d{2})[:\-\s]+(\d{2})[:\-\s]+(\d{2})(?!\d)",
            cleaned,
        )
        if m_dd2:
            dd, mm, yyyy, hh, mi, ss = [int(g) for g in m_dd2.groups()]
            try:
                return datetime(yyyy, mm, dd, hh, mi, ss)
            except ValueError:
                pass

        m_iso = re.search(
            r"(?<!\d)(20\d{2})[/\-\s]+(\d{2})[/\-\s]+(\d{2})\s+(\d{2})[:\-\s]+(\d{2})[:\-\s]+(\d{2})(?!\d)",
            cleaned,
        )
        if m_iso:
            yyyy, mm, dd, hh, mi, ss = [int(g) for g in m_iso.groups()]
            try:
                return datetime(yyyy, mm, dd, hh, mi, ss)
            except ValueError:
                pass

        # 3. Minute-only formats only if no seconds digits exist at end
        for cand in candidates:
            for fmt in min_formats:
                try:
                    dt = datetime.strptime(cand, fmt)
                    if 2000 <= dt.year <= 2100:
                        return dt
                except ValueError:
                    continue

        return None

    def read_datetime(self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]) -> Tuple[str, Optional[datetime]]:
        if not self.enabled:
            return "", None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in roi]
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return "", None

        crop = frame_bgr[y1:y2, x1:x2]
        first_raw = ""
        try:
            for proc in self._build_candidates(crop, (h, w)):
                raw = self._run_ocr_on_image(proc)
                if not first_raw and raw:
                    first_raw = raw
                dt = self.parse_datetime(raw)
                if dt is not None:
                    return raw, dt
        except Exception as exc:
            logger.warning("OCR read failed: %s", exc)
        return first_raw, None

    def find_osd_candidate_rois(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Locate tight bounding boxes around white+dark-outlined OSD text in the 4 corners."""
        h, w = frame_bgr.shape[:2]
        corners = [
            ("TR", (int(w * 0.50), 0, w, int(h * 0.16)), (w, 0)),
            ("TL", (0, 0, int(w * 0.50), int(h * 0.16)), (0, 0)),
            ("BR", (int(w * 0.50), int(h * 0.84), w, h), (w, h)),
            ("BL", (0, int(h * 0.84), int(w * 0.50), h), (0, h)),
        ]

        per_corner_best: List[Tuple[float, Tuple[int, int, int, int]]] = []
        for idx_c, (_, (cx1, cy1, cx2, cy2), (anchor_x, anchor_y)) in enumerate(corners):
            patch = frame_bgr[cy1:cy2, cx1:cx2]
            if patch.size == 0:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]

            white = (gray >= 200).astype(np.uint8) * 255
            dark = (gray <= 75).astype(np.uint8) * 255
            dark_dil = cv2.dilate(dark, np.ones((5, 5), np.uint8), iterations=1)
            outlined = cv2.bitwise_and(white, dark_dil)

            dil = cv2.dilate(outlined, cv2.getStructuringElement(cv2.MORPH_RECT, (26, 3)))
            cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ph, pw = gray.shape
            best_for_corner = None
            for cnt in cnts:
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                if rw >= 90 and 16 <= rh <= min(85, int(ph * 0.55)) and (rw / max(rh, 1)) >= 2.3:
                    pad_x = 16
                    pad_y = 8
                    gx1 = max(0, cx1 + rx - pad_x)
                    gy1 = max(0, cy1 + ry - pad_y)
                    gx2 = min(w, cx1 + rx + rw + pad_x)
                    gy2 = min(h, cy1 + ry + rh + pad_y)
                    mean_sat = float(np.mean(sat[ry:ry + rh, rx:rx + rw]))
                    dist_corner = float(np.hypot((gx1 + gx2) * 0.5 - anchor_x, (gy1 + gy2) * 0.5 - anchor_y))
                    # Slightly prefer top corners (TR/TL) where CCTV timestamps normally live
                    top_bonus = 1.4 if idx_c < 2 else 1.0
                    score = top_bonus * (rw * rh) / (1.0 + 0.05 * dist_corner + 0.2 * mean_sat)
                    if best_for_corner is None or score > best_for_corner[0]:
                        best_for_corner = (score, (gx1, gy1, gx2, gy2))
            if best_for_corner is not None:
                per_corner_best.append(best_for_corner)

        per_corner_best.sort(key=lambda t: t[0], reverse=True)
        unique_rois: List[Tuple[int, int, int, int]] = [r for _, r in per_corner_best]
        # Always append compact top-right and top-left corner strips as fallback candidates
        for fallback_box in [(int(w * 0.58), 0, w, int(h * 0.14)), (0, 0, int(w * 0.42), int(h * 0.14))]:
            if fallback_box not in unique_rois:
                unique_rois.append(fallback_box)
        return unique_rois[:5]

    def auto_locate_and_verify_start_time(
        self,
        video_path: str,
        fps: float,
        user_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        """Locate OSD box on frame 0, then verify across several frames & frame timing."""
        if not self.enabled:
            return {"verified": False, "start_dt": None, "roi": user_roi, "readings": []}

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"verified": False, "start_dt": None, "roi": user_roi, "readings": []}

        step_frames = max(1, int(round(self.multi_frame_step_seconds * max(fps, 1.0))))
        sample_frames: List[Tuple[int, np.ndarray]] = []
        fidx = 0
        max_scan = step_frames * self.multi_frame_count
        while fidx < max_scan:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if fidx % step_frames == 0:
                sample_frames.append((fidx, frame))
                if len(sample_frames) >= self.multi_frame_count:
                    break
            fidx += 1
        cap.release()

        if not sample_frames:
            return {"verified": False, "start_dt": None, "roi": user_roi, "readings": []}

        candidate_rois = [user_roi] if user_roi is not None else self.find_osd_candidate_rois(sample_frames[0][1])

        # Fast path: probe Frame 0 & Frame 1 across candidate ROIs to pick the winning box quickly
        winning_roi = None
        for roi in candidate_rois:
            for probe_idx in range(min(2, len(sample_frames))):
                _, dt = self.read_datetime(sample_frames[probe_idx][1], roi)
                if dt is not None:
                    winning_roi = roi
                    break
            if winning_roi is not None:
                break

        if winning_roi is None:
            # Try remaining sampled frames on top candidate before giving up cleanly
            winning_roi = candidate_rois[0]

        inferred_starts: List[datetime] = []
        readings = []
        for f_i, frm in sample_frames:
            raw_txt, parsed = self.read_datetime(frm, winning_roi)
            elapsed = f_i / max(fps, 1e-6)
            if parsed is not None:
                anchored = (parsed - timedelta(seconds=elapsed)).replace(microsecond=0)
                inferred_starts.append(anchored)
            readings.append({
                "frame_idx": f_i,
                "elapsed_sec": round(elapsed, 2),
                "raw_text": raw_txt,
                "parsed_dt": parsed.isoformat() if parsed else None,
            })

        if len(inferred_starts) >= 2:
            most_common_dt, _ = Counter(inferred_starts).most_common(1)[0]
            consistent = [d for d in inferred_starts if abs((d - most_common_dt).total_seconds()) <= 2.0]
            if len(consistent) >= 2:
                return {
                    "verified": True,
                    "start_dt": most_common_dt,
                    "roi": winning_roi,
                    "readings": readings,
                    "agreement_count": len(consistent),
                }

        return {
            "verified": False,
            "start_dt": None,
            "roi": winning_roi,
            "readings": readings,
            "agreement_count": 0,
        }

    def auto_read_route_from_frame(self, frame_bgr: np.ndarray) -> Tuple[Optional[str], Optional[str], str]:
        """Extract burned-in '<ORIGIN> TO <DESTINATION>' route text from video OSD corners.

        Example: 'CVC 1 CHALODE TO KOODALI' -> ('Chalode', 'Koodali', 'CVC 1 CHALODE TO KOODALI').
        Never guesses when no clear 'X TO Y' pattern exists on the frame.
        """
        if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return None, None, ""
        try:
            reader = self._get_reader()
        except Exception as exc:
            logger.warning("Route OSD reader unavailable: %s", exc)
            return None, None, ""

        h, w = frame_bgr.shape[:2]
        # Full-width horizontal corner bands so left-aligned titles like 'CVC 1 CHALODE TO KOODALI' never clip
        strips = [
            (0, int(h * 0.80), w, h),
            (0, 0, w, int(h * 0.20)),
        ]
        # Anamorphic 960x1080 CCTV streams squeeze text horizontally — restore ~1.85x width
        fx = 2.0 * (1.85 if w <= h else 1.0)
        fy = 2.0
        # Only strip camera/channel prefixes followed by a digit and separator/space (never eat 'CH' in 'CHALODE'!)
        prefix_re = re.compile(r"^(?:(?:CVC|CCTV|CAM|CAMERA|CH|DVR|NVR|SITE|LOC|LOCATION)\s*\d+[\-:_]*\s+|\d+\s+)+", re.IGNORECASE)
        route_re = re.compile(r"([A-Za-z][A-Za-z0-9.\s\-]{1,32}?)\s+TO\s+([A-Za-z][A-Za-z0-9.\s\-]{1,32})", re.IGNORECASE)

        best_raw = ""
        best_match: Tuple[Optional[str], Optional[str], str] = (None, None, "")
        for x1, y1, x2, y2 in strips:
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            # Add small white border padding so edge letters ('C' in 'CVC' or 'CH') are detected cleanly
            gray_pad = cv2.copyMakeBorder(gray, 10, 10, 16, 16, cv2.BORDER_CONSTANT, value=0)
            _, bin_inv = cv2.threshold(gray_pad, 195, 255, cv2.THRESH_BINARY_INV)
            for cand in (gray_pad, bin_inv):
                try:
                    if self.engine_name == "easyocr":
                        # Sort individual text boxes left-to-right so split words rejoin accurately
                        res = reader.readtext(cand, detail=1, paragraph=False, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 -")
                        res_sorted = sorted(res, key=lambda item: float(item[0][0][0]))
                        text = " ".join(str(item[1]) for item in res_sorted)
                    else:
                        text = str(reader.image_to_string(cand, config="--psm 6"))
                except Exception:
                    continue
                cleaned = re.sub(r"[^A-Za-z0-9\s\-]", " ", text)
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                # Normalize DVR bitmap-outlined 'O' (often read as 'Q') BEFORE matching 'TO'
                cleaned_norm = re.sub(r"(?i)Q(?!U)", "O", cleaned)
                if cleaned_norm and not best_raw:
                    best_raw = cleaned_norm
                # Strip prefix first before matching route so we keep the FULL origin name
                stripped = prefix_re.sub("", cleaned_norm).strip(" -.")
                m = route_re.search(stripped)
                if m:
                    orig = prefix_re.sub("", m.group(1)).strip(" -.")
                    dest = m.group(2).strip(" -.")
                    dest = re.sub(r"\s+\d+$", "", dest).strip()
                    if len(orig) >= 2 and len(dest) >= 2 and orig.upper() != dest.upper():
                        cand_len = len(orig) + len(dest)
                        prev_len = len(best_match[0] or "") + len(best_match[1] or "")
                        if cand_len > prev_len:
                            best_match = (orig.title(), dest.title(), cleaned_norm)
        if best_match[0] and best_match[1]:
            return best_match
        return None, None, best_raw


class TimeIntervalManager:
    """Tracks continuous recording time across frames and consecutive video files."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        start_dt: datetime,
        time_verified: bool = True,
        previous_video_end_dt: Optional[datetime] = None,
    ) -> None:
        self.cfg = cfg
        icfg = cfg.get("intervals", {})
        ocfg = cfg.get("ocr", {})
        self.interval_minutes: int = int(icfg.get("minutes", 15))
        self.partial_tolerance_sec: float = float(icfg.get("partial_coverage_tolerance_seconds", 5.0))
        self.max_drift_sec: float = float(ocfg.get("max_drift_seconds", 5.0))
        self.max_video_gap_sec: float = float(ocfg.get("max_video_gap_seconds", 10.0))
        self.unverified_time_label: str = str(ocfg.get("unverified_time_label", "Time unverified"))

        self.start_dt = start_dt
        self.time_verified = time_verified
        self.ocr_readings: List[OCRReading] = []
        self.flags: List[str] = []

        if not time_verified:
            self.flags.append(self.unverified_time_label)

        if previous_video_end_dt is not None and time_verified:
            gap = (start_dt - previous_video_end_dt).total_seconds()
            if gap > self.max_video_gap_sec:
                msg = f"VIDEO_GAP ({gap:.1f}s between consecutive files)"
                self.flags.append(msg)
                self.ocr_readings.append(
                    OCRReading(
                        frame_idx=0,
                        video_elapsed_sec=0.0,
                        raw_text="",
                        parsed_dt=start_dt,
                        expected_dt=previous_video_end_dt,
                        drift_sec=gap,
                        flag="VIDEO_GAP",
                    )
                )
            elif gap < -self.max_drift_sec:
                msg = f"JUMP_BACKWARD ({gap:.1f}s overlap between consecutive files)"
                self.flags.append(msg)
                self.ocr_readings.append(
                    OCRReading(
                        frame_idx=0,
                        video_elapsed_sec=0.0,
                        raw_text="",
                        parsed_dt=start_dt,
                        expected_dt=previous_video_end_dt,
                        drift_sec=gap,
                        flag="JUMP_BACKWARD",
                    )
                )

    def frame_datetime(self, frame_idx: int, fps: float) -> datetime:
        elapsed = frame_idx / max(fps, 1e-6)
        return self.start_dt + timedelta(seconds=elapsed)

    def validate_ocr_reading(self, frame_idx: int, fps: float, raw_text: str, parsed_dt: Optional[datetime]) -> OCRReading:
        elapsed = frame_idx / max(fps, 1e-6)
        expected = self.frame_datetime(frame_idx, fps)
        if not self.time_verified:
            reading = OCRReading(
                frame_idx=frame_idx,
                video_elapsed_sec=elapsed,
                raw_text=raw_text,
                parsed_dt=parsed_dt,
                expected_dt=expected,
                drift_sec=None,
                flag=self.unverified_time_label,
            )
            self.ocr_readings.append(reading)
            return reading

        if parsed_dt is None:
            reading = OCRReading(
                frame_idx=frame_idx,
                video_elapsed_sec=elapsed,
                raw_text=raw_text,
                parsed_dt=None,
                expected_dt=expected,
                drift_sec=None,
                flag="OCR_UNREADABLE",
            )
            self.ocr_readings.append(reading)
            return reading

        drift = (parsed_dt - expected).total_seconds()
        flag = ""
        if drift > self.max_drift_sec:
            flag = "JUMP_FORWARD"
        elif drift < -self.max_drift_sec:
            flag = "JUMP_BACKWARD"

        reading = OCRReading(
            frame_idx=frame_idx,
            video_elapsed_sec=elapsed,
            raw_text=raw_text,
            parsed_dt=parsed_dt,
            expected_dt=expected,
            drift_sec=round(drift, 2),
            flag=flag,
        )
        self.ocr_readings.append(reading)
        return reading

    def floor_interval(self, dt: datetime) -> datetime:
        total_min = dt.hour * 60 + dt.minute
        bucket = (total_min // self.interval_minutes) * self.interval_minutes
        return dt.replace(hour=bucket // 60, minute=bucket % 60, second=0, microsecond=0)

    def interval_bounds(self, dt: datetime) -> Tuple[datetime, datetime]:
        start = self.floor_interval(dt)
        end = start + timedelta(minutes=self.interval_minutes)
        return start, end

    def generate_intervals(self, end_dt: datetime) -> List[Dict[str, Any]]:
        intervals: List[Dict[str, Any]] = []
        cur = self.floor_interval(self.start_dt)
        last = self.floor_interval(end_dt)

        while cur <= last:
            nxt = cur + timedelta(minutes=self.interval_minutes)
            cov_start = max(cur, self.start_dt)
            cov_end = min(nxt, end_dt)
            cov_sec = max(0.0, (cov_end - cov_start).total_seconds())
            full_sec = self.interval_minutes * 60.0
            is_partial = cov_sec < (full_sec - self.partial_tolerance_sec)

            interval_flags = sorted(
                {
                    r.flag
                    for r in self.ocr_readings
                    if r.flag and r.expected_dt is not None and cur <= r.expected_dt < nxt
                }
            )
            if not self.time_verified and self.unverified_time_label not in interval_flags:
                interval_flags.append(self.unverified_time_label)

            date_label = cur.strftime("%Y-%m-%d") if self.time_verified else "Elapsed (Unverified)"
            intervals.append(
                {
                    "key": cur.isoformat(),
                    "date": date_label,
                    "start_dt": cur,
                    "end_dt": nxt,
                    "start_str": cur.strftime("%H:%M"),
                    "end_str": nxt.strftime("%H:%M") if nxt.date() == cur.date() else nxt.strftime("%H:%M (+1d)"),
                    "is_partial": is_partial,
                    "coverage_seconds": round(cov_sec, 1),
                    "ocr_flags": interval_flags,
                    "time_verified": self.time_verified,
                }
            )
            cur = nxt
        return intervals
