"""Look for one vehicle counted twice: a counted track that starts where another counted one just ended,
or two counted tracks sitting on the same box. Also how far each counted track really travelled."""
import json
import sys

import numpy as np

from backend.config_loader import load_config
from ml.dataset.prepare_type_crops import ROOT
from ml.evaluation.replay_tracks import replay

rec = sys.argv[1]
for on in (False, True):
    cfg = load_config(ROOT / "config.yaml"); cfg["tracking"].update(split_far_tracks=on, merge_hidden_tracks=on, ignore_parked_wobble=on)
    t, counted, path = replay(rec, cfg)
    P = {k: path[k] for k in counted}
    keys = sorted(P, key=lambda k: P[k][0, 0])
    handoff, overlap = [], []
    for a in keys:
        A = P[a]
        for b in keys:
            B = P[b]
            if a == b or counted[a][2] != counted[b][2] or B[0, 0] < A[0, 0] or B[0, 0] > A[-1, 0] + 50:
                continue
            gap = B[0, 0] - A[-1, 0]
            if gap > 0:
                if len(A) < 6 or len(B) < 6: continue
                va, vb = A[-1, 1:3] - A[-6, 1:3], B[5, 1:3] - B[0, 1:3]
                size = np.sqrt(A[-1, 3] * A[-1, 4])
                pred = A[-1, 1:3] + va / max(A[-1, 0] - A[-6, 0], 1) * gap
                if np.hypot(*(B[0, 1:3] - pred)) < 1.2 * size + 15 and va @ vb > 0:
                    handoff.append((a, b))
            else:
                common, i, j = np.intersect1d(A[:, 0], B[:, 0], return_indices=True)
                if len(common) >= 8:
                    d = np.hypot(A[i, 1] - B[j, 1], A[i, 2] - B[j, 2]) / np.sqrt(A[i, 3] * A[i, 4])
                    if (d < 0.25).mean() > 0.6: overlap.append((a, b))
    trip = np.array([np.hypot(np.ptp(p[:, 1]), np.ptp(p[:, 2])) for p in P.values()])
    big = np.array([np.sqrt(p[:, 3] * p[:, 4]).max() for p in P.values()])
    sp = np.array([k > 100000 for k in P])
    print(rec, "split" if on else "old  ", "counted", len(P), "| handed over", len(handoff), "| same box", len(overlap),
          "| uturns", sum(t.tracks[k].is_uturn for k in counted), "| merged", sum(x.duplicate_of is not None for x in t.tracks.values()), "| trip <150px", int((trip < 150).sum()), "| never larger than 60px", int((big < 60).sum()),
          "| split only: trip<150", int((trip[sp] < 150).sum()), "small", int((big[sp] < 60).sum()), "handed", sum(a > 1e5 or b > 1e5 for a, b in handoff), flush=True)
    if on:
        res = {}
        for k in P:
            p = P[k]; m = p[np.sqrt(p[:, 3] * p[:, 4]).argmax()]
            res[int(k)] = dict(box=m.tolist(), trip=float(np.hypot(np.ptp(p[:, 1]), np.ptp(p[:, 2]))), ut=bool(t.tracks[k].is_uturn), cross=int(counted[k][0]))
        (ROOT / f"data/interim/counted_{rec}.json").write_text(json.dumps({"tracks": res, "handoff": [[int(a), int(b)] for a, b in handoff]}))
