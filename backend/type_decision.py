"""Decide each vehicle's type and axle count from its clearest frames, after it has passed.

A vehicle is still counted the moment it crosses a line; only its type stays provisional
until the track ends, so late, closer views can correct an early guess.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

EDGE_WEIGHT = 0.3        # box cut off by the picture edge
NEAR_BEST = 0.8          # only read frames about as clear as the clearest so far
PERSON_VIEW = 0.5        # people pass close and briefly, so less clear frames are read too
REJECTED = "Not a vehicle"
MAX_TYPE_READS, MAX_AXLE_READS, KEEP_AXLE = 10, 16, 8
MAX_PERSON_READS = 40    # a few early blurry frames must not decide person or rider


def view_quality(bbox: np.ndarray, score: float, shape: Tuple[int, ...]) -> float:
    h, w = shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    cut = x1 < 4 or y1 < 4 or x2 > w - 4 or y2 > h - 4
    return float(np.sqrt(max(0.0, (x2 - x1) * (y2 - y1)))) * max(score, 0.01) * (EDGE_WEIGHT if cut else 1.0)


class TypeDecider:
    def __init__(self, cfg: Dict[str, Any], classifier: Any, wheel_detector: Any) -> None:
        c = cfg.get("commercial_classifier", {})
        self.clf, self.wheels = classifier, wheel_detector
        self.mapping: Dict[str, str] = cfg.get("class_mapping", {})
        self.lorry = set(cfg.get("lorry_categories", ["Lorry"]))
        self.axle_cats = set(cfg.get("axle_check_categories", self.lorry))
        self.unverified = str(cfg.get("wheel_detection", {}).get("unverified_label", "Unverified"))
        self.special = set(c.get("special_classes", []))
        self.special_from = set(c.get("special_trigger_raw_classes", []))
        self.reject = set(c.get("reject_classes", []))
        self.reject_from = set(c.get("reject_trigger_raw_classes", []))
        self.reject_conf = float(c.get("reject_min_confidence", 0.5))
        self.reject_single = float(c.get("reject_single_frame_confidence", 0.85))
        # Headlight glare makes the detector call bikes and autos "SUV": a sure type model may correct that
        self.recheck = {str(k): set(v) for k, v in (c.get("recheck_raw_classes") or {}).items()}
        self.recheck_conf = float(c.get("recheck_min_confidence", 0.6))
        self.special_conf = float(c.get("special_min_confidence", 0.7))

    def _wants_type(self, raw: str) -> bool:
        return bool(self.clf and self.clf.is_ready) and (raw in self.clf.trigger_raw_classes or raw in self.special_from or raw in self.reject_from or raw in self.recheck)

    def observe(self, frame: np.ndarray, st: Any) -> bool:
        """Add this frame's evidence. Returns True when it is the clearest view so far."""
        q = view_quality(st.last_bbox, st.last_score, frame.shape)
        raw_now = st.raw_class_votes[-1]
        st.label_weights[raw_now] = st.label_weights.get(raw_now, 0.0) + q
        new_best = q > st.best_quality
        st.best_quality = max(q, st.best_quality)
        raw = self.raw_class(st)
        near = PERSON_VIEW if raw in self.reject_from else NEAR_BEST
        if q < near * st.best_quality or st.hits < 2:
            return new_best
        # Limits count only reads about as clear as now, so an approaching vehicle's distant
        # views cannot use up the checks meant for its close-up
        clear = near * st.best_quality
        if self._wants_type(raw) and sum(r[0] >= clear for r in st.type_reads) < (MAX_PERSON_READS if raw in self.reject_from else MAX_TYPE_READS):
            p = self.clf.predict_probs(frame, st.last_bbox)
            if p is not None:
                st.type_reads.append((q, p))
        if (self.wheels.is_ready and sum(r >= clear for r in st.axle_runs) < MAX_AXLE_READS
                and (self.mapping.get(raw) in self.axle_cats or raw in {"Truck", "LCV"})):
            st.axle_runs.append(q)
            n, conf = self.wheels.detect_wheel_positions_one_side(frame, st.last_bbox)
            if n is not None:
                st.axle_reads = sorted(st.axle_reads + [(q, n, conf)], reverse=True)[:KEEP_AXLE]
        return new_best

    def raw_class(self, st: Any) -> str:
        return max(st.label_weights, key=st.label_weights.get) if st.label_weights else st.majority_raw_class()

    def _is_person(self, st: Any) -> Tuple[bool, str]:
        """On foot, not riding: two or more frames that agree on average, or one very sure frame."""
        reads = [(q, p) for q, p in st.type_reads if q >= PERSON_VIEW * st.best_quality]
        idx = [i for i, n in enumerate(self.clf.class_names) if n in self.reject]
        if not reads or not idx:
            return False, ""
        conf = float(np.average([r[1][idx].sum() for r in reads], weights=[r[0] for r in reads]))
        need = self.reject_conf if len(reads) >= 2 else self.reject_single
        return conf >= need, f"Clf: on foot ({conf:.2f}, {len(reads)} frames)"

    def _classifier_type(self, st: Any) -> Tuple[Optional[str], float]:
        reads = [(q, p) for q, p in st.type_reads if q >= NEAR_BEST * 0.75 * st.best_quality]
        if not reads:
            return None, 0.0
        p = np.average([r[1] for r in reads], axis=0, weights=[r[0] for r in reads])
        return self.clf.class_names[int(p.argmax())], float(p.max())

    def doubt(self, st: Any, cat: str) -> float:
        """0 = the type is clear, 1 = nothing supports it. Used to choose the few pictures a person should check."""
        total = sum(st.label_weights.values())
        seen = sum(w for raw, w in st.label_weights.items() if str(self.mapping.get(raw, "")) == cat or (cat.endswith("Axle Truck") and self.mapping.get(raw) in self.lorry))
        by_detector = seen / total if total else 0.0
        reads = [(q, p) for q, p in st.type_reads if q >= NEAR_BEST * 0.75 * st.best_quality]
        if not reads:
            return round(1.0 - by_detector, 3)
        p = np.average([r[1] for r in reads], axis=0, weights=[r[0] for r in reads])
        lorry = cat in self.lorry or cat.endswith("Axle Truck")
        same = [i for i, n in enumerate(self.clf.class_names) if self.clf.label_mapping.get(n) == cat
                or (lorry and (self.clf.label_mapping.get(n) in self.lorry or str(self.clf.label_mapping.get(n, "")).endswith("Axle Truck")))]
        return round(1.0 - max(float(p[same].sum()) if same else 0.0, 0.0), 3)

    def decide(self, st: Any) -> Tuple[str, str, str, str]:
        """(report category, raw detector class, axle status, note)"""
        raw, notes, sure = self.raw_class(st), [], False
        cat = str(self.mapping.get(raw, self.mapping.get("Other", "Other")))
        if self._wants_type(raw):
            lab, conf = self._classifier_type(st)
            if raw in self.reject_from:
                person, why = self._is_person(st)
                if person:
                    return REJECTED, raw, "N/A", why
            mapped = self.clf.label_mapping.get(lab) if lab else None
            special = lab in self.special and raw in self.special_from and conf >= self.special_conf
            general = lab not in self.special | self.reject and raw in self.clf.trigger_raw_classes and conf >= self.clf.min_conf
            recheck = lab in self.recheck.get(raw, ()) and conf >= self.recheck_conf
            if mapped and (special or general or recheck):
                cat, sure = mapped, True
                notes.append(f"Clf: {lab} ({conf:.2f}, {len(st.type_reads)} frames)")
        if cat not in self.axle_cats:
            return cat, raw, "N/A", " | ".join(notes)
        status = self.wheels.resolve_track_wheel_status([r[1] for r in st.axle_reads], [r[2] for r in st.axle_reads])
        if status.isdigit():
            axle_cat = self.wheels.map_axle_count_to_category(int(status))
            if axle_cat and (cat in self.lorry or (int(status) >= 3 and not sure)):  # 3+ axles is a truck, unless it clearly looks like a pickup
                cat = axle_cat
            notes.append(f"Axles({self.wheels.active_backend}): {status} from {len(st.axle_reads)} frames")
        if cat not in self.lorry and not cat.endswith("Axle Truck"):
            status = "N/A"  # the survey sheet asks for axles of lorries only
        return cat, raw, status, " | ".join(notes)
