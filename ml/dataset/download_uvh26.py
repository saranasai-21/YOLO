"""Download a class-prioritised subset of UVH-26 (IISc, CC BY 4.0, Indian CCTV).

The full set is ~90 GB of PNG. This picks images holding heavy/rare vehicles,
rarest classes first, stores them as quality-95 JPEG, and writes matching COCO
annotations containing ALL boxes of each chosen image. Safe to re-run: finished
images are skipped. The official train/val split is preserved.

    python -m ml.dataset.download_uvh26 --train 6000 --val 1500
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "uvh26"
REPO = "iisc-aim/UVH-26"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
# Share of the image budget per class, filled in this order (rarest first).
QUOTAS = [("Others", 0.05), ("Mini-bus", 0.10), ("Tempo-traveller", 0.10), ("Van", 0.08),
          ("Bicycle", 0.10), ("Bus", 0.12), ("LCV", 0.20), ("Truck", 1.0)]


def fetch(url: str, tries: int = 6) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404) or attempt == tries - 1:
                raise
            time.sleep(60 if exc.code == 429 else 2 ** attempt)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(url)


def choose(coco: dict, budget: int, seed: int) -> set[int]:
    names = {c["id"]: c["name"] for c in coco["categories"]}
    holds: dict[str, set[int]] = defaultdict(set)
    for a in coco["annotations"]:
        holds[names[a["category_id"]]].add(a["image_id"])
    rng, chosen = random.Random(seed), set()
    for cls, share in QUOTAS:
        pool = sorted(holds.get(cls, set()) - chosen)
        rng.shuffle(pool)
        already = len(holds.get(cls, set()) & chosen)
        want = max(0, int(budget * share) - already)
        chosen.update(pool[: min(want, budget - len(chosen))])
    rest = sorted({im["id"] for im in coco["images"]} - chosen)
    rng.shuffle(rest)
    chosen.update(rest[: budget - len(chosen)])
    return chosen


def save_one(url: str, dst: Path) -> None:
    if dst.exists():
        return
    img = cv2.imdecode(np.frombuffer(fetch(url), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("undecodable image")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("JPEG encode failed")
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--val", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    info = json.loads(fetch(f"https://huggingface.co/api/datasets/{REPO}"))
    remote = {(f.split("/")[0], f.rsplit("/", 1)[-1]): f
              for f in (s["rfilename"] for s in info["siblings"]) if f.endswith(".png")}
    print(f"revision {info['sha']} | {len(remote)} remote images listed", flush=True)

    for split, budget in (("Val", args.val), ("Train", args.train)):
        folder = f"UVH-26-{split}"
        coco = json.loads((RAW / folder / f"UVH-26-MV-{split}.json").read_text(encoding="utf-8"))
        ids = choose(coco, min(budget, len(coco["images"])), args.seed)
        out = RAW / folder / "images"
        out.mkdir(parents=True, exist_ok=True)
        jobs, missing = {}, 0
        for im in coco["images"]:
            if im["id"] not in ids:
                continue
            name = Path(im["file_name"]).name
            path = remote.get((folder, name))
            if path is None:
                missing += 1
                continue
            jobs[im["id"]] = (im, f"{BASE}/{path}", out / f"{Path(name).stem}.jpg")
        print(f"{split}: {len(jobs)} selected, {missing} not found remotely", flush=True)

        done, failed, t0 = set(), [], time.time()
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(save_one, u, d): i for i, (_, u, d) in jobs.items()}
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    fut.result()
                    done.add(futs[fut])
                except Exception as exc:  # recorded and reported below
                    failed.append((futs[fut], repr(exc)))
                if n % 250 == 0:
                    print(f"{split}: {n}/{len(jobs)} ({len(failed)} failed) {time.time() - t0:.0f}s", flush=True)

        subset = {
            "info": {"source": f"https://huggingface.co/datasets/{REPO}", "revision": info["sha"],
                     "license": "CC BY 4.0", "seed": args.seed, "storage": "PNG re-encoded as JPEG q95"},
            "categories": coco["categories"],
            "images": [{**jobs[i][0], "file_name": jobs[i][2].name} for i in sorted(done)],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in done],
        }
        (RAW / folder / "subset.coco.json").write_text(json.dumps(subset), encoding="utf-8")
        print(f"{split} DONE: {len(done)} images, {len(subset['annotations'])} boxes, {len(failed)} failed {failed[:3]}", flush=True)


if __name__ == "__main__":
    main()
