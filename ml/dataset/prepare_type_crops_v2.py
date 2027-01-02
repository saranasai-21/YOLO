"""data/type_crops_v2 = UVH crops + the user's own cameras (first 60% of each recording = train,
next 10% = valid, last 30% = own-camera test), with two new types: tata_magic and not_vehicle.
    python -m ml.dataset.prepare_type_crops_v2
"""
from collections import Counter, defaultdict
import csv
import json
import os

from ml.dataset.label_my_tracks import FIX, labels
from ml.dataset.prepare_type_crops import CLASSES, OUT as OLD, ROOT, TYPE

OUT = ROOT / "data/type_crops_v2"
NEW = CLASSES + ["tata_magic", "not_vehicle"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader((OLD / "crops.csv").open(encoding="utf-8")))
    for r in rows:
        r.update(crop=os.path.relpath(OLD / r["crop"], OUT).replace("\\", "/"), own=0)
    for rec in FIX:
        src = ROOT / "data/interim" / ("my_tracks_v1" if "0412" in rec else "my_tracks") / rec
        fix, G = labels(rec), defaultdict(list)
        for r in csv.DictReader((src / "tracks.csv").open(encoding="utf-8")):
            G[int(r["track"])].append(r)
        missing = set(fix) - set(G)
        assert not missing, (rec, missing)
        for t, R in G.items():
            y = fix.get(t, TYPE.get(R[0]["majority"], "others"))
            if y == "drop":
                continue
            f0 = int(R[0]["frame"])
            split = "train" if f0 < 54000 else "valid" if f0 < 63000 else "owntest"
            for r in R:
                # later pictures of a joined track may show another vehicle: keep only near the checked one
                if r["rank"] != "0" and (split != "train" or abs(int(r["frame"]) - f0) > 40 or min(float(r["bw"]), float(r["bh"])) < 60):
                    continue
                rows.append({"crop": os.path.relpath(src / "crops" / r["crop"], OUT).replace("\\", "/"), "split": split, "type": y,
                             "source": f"{rec}/{t}", "own": 1, **{k: r[k] for k in ("bx", "by", "bw", "bh")}})
    with (OUT / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["crop", "split", "type", "source", "own", "bx", "by", "bw", "bh"]); w.writeheader(); w.writerows(rows)
    (OUT / "classes.json").write_text(json.dumps(NEW, indent=1))
    n = Counter((r["split"] + ("-own" if r["own"] and r["split"] != "owntest" else ""), r["type"]) for r in rows)
    cols = ["train", "train-own", "valid", "valid-own", "test", "owntest"]
    print(f"{'type':<16}" + "".join(f"{c:>11}" for c in cols))
    for c in NEW:
        print(f"{c:<16}" + "".join(f"{n[s, c]:>11}" for s in cols))


if __name__ == "__main__":
    main()
