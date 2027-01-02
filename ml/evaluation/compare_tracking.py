"""Vehicles counted with and without the far-track split, per recording, from saved detections."""
import json
import sys

from backend.config_loader import load_config
from ml.dataset.prepare_type_crops import ROOT
from ml.evaluation.replay_tracks import replay

rec = sys.argv[1]
for on in (False, True):
    cfg = load_config(ROOT / "config.yaml"); cfg["tracking"]["split_far_tracks"] = on
    t, counted, path = replay(rec, cfg)
    d = [v[2] for v in counted.values()]
    print(rec, "split" if on else "old  ", "counted", len(counted), "forward", d.count("forward"), "reverse", d.count("reverse"),
          "uturns", sum(t.tracks[k].is_uturn for k in counted), "| new from split", sum(k > 100000 for k in counted), flush=True)
    if on:
        out = {k: [int(x) for x in path[k][path[k][:, 3].argmax()][[0]]] + path[k][path[k][:, 3].argmax()][1:].tolist()
               for k in counted if k > 100000}
        ut = {k: path[k][path[k][:, 3].argmax()].tolist() for k in counted if t.tracks[k].is_uturn}
        (ROOT / f"data/interim/split_{rec}.json").write_text(json.dumps({"split": out, "uturn": ut}))
