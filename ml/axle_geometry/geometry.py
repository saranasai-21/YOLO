"""Vehicle-relative oblique-camera axle geometry & temporal evidence aggregation.

Core rules:
- Counts DISTINCT AXLE STATIONS (never individual tyres!).
- Dual tyres collapse to ONE axle station along the vehicle longitudinal axis.
- Never infers hidden axles or gross vehicle weight (GVW).
- Marks uncertain / occluded / disagreeing tracks as REVIEW_REQUIRED or UNKNOWN.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np


def cluster_axle_stations(
    axle_boxes_xyxy: np.ndarray,
    crop_w: int,
    crop_h: int,
    min_sep_ratio: float = 0.08,
) -> List[float]:
    """Project detected axle boxes along the vehicle bottom axis and cluster dual tyres."""
    if len(axle_boxes_xyxy) == 0:
        return []
    cx = (axle_boxes_xyxy[:, 0] + axle_boxes_xyxy[:, 2]) * 0.5
    cy = (axle_boxes_xyxy[:, 1] + axle_boxes_xyxy[:, 3]) * 0.5
    # Filter to lower chassis zone (avoid windshields, roof racks, cargo boxes)
    keep = cy >= (crop_h * 0.42)
    cx = np.sort(cx[keep])
    if len(cx) == 0:
        return []

    min_sep = max(12.0, crop_w * min_sep_ratio)
    clusters: List[List[float]] = [[float(cx[0])]]
    for x in cx[1:]:
        if float(x) - clusters[-1][-1] < min_sep:
            clusters[-1].append(float(x))
        else:
            clusters.append([float(x)])
    return [round(float(np.mean(c)), 1) for c in clusters]


def aggregate_track_axles(
    observations: List[Dict[str, float | int]],
    min_observations: int = 2,
    min_confidence: float = 0.50,
) -> Dict[str, object]:
    """Aggregate temporal frame observations for one physical vehicle track."""
    valid = [o for o in observations if int(o.get("station_count", 0)) >= 2 and float(o.get("confidence", 0.0)) >= min_confidence]
    if len(valid) < min_observations:
        return {
            "axle_count": None,
            "axle_category": None,
            "review_state": "UNKNOWN" if not valid else "REVIEW_REQUIRED",
            "reason": f"Insufficient clear axle evidence ({len(valid)}/{min_observations} observations)",
            "agreement_ratio": 0.0,
        }

    counts = Counter(int(o["station_count"]) for o in valid)
    top_count, top_freq = counts.most_common(1)[0]
    ratio = top_freq / len(valid)

    if ratio < 0.60:
        return {
            "axle_count": top_count,
            "axle_category": axle_count_to_survey_category(top_count),
            "review_state": "REVIEW_REQUIRED",
            "reason": f"Disagreeing temporal readings: {dict(counts)}",
            "agreement_ratio": round(ratio, 3),
        }

    return {
        "axle_count": top_count,
        "axle_category": axle_count_to_survey_category(top_count),
        "review_state": "CONFIRMED",
        "reason": f"{top_freq}/{len(valid)} agreeing frames",
        "agreement_ratio": round(ratio, 3),
    }


def axle_count_to_survey_category(count: int) -> Optional[str]:
    if count == 2:
        return "2-Axle Truck"
    if count == 3:
        return "3-Axle Truck"
    if 4 <= count <= 6:
        return "4-6 Axle Truck"
    if count >= 7:
        return "7+ Axle Truck"
    return None
