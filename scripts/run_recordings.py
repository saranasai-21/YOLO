"""Run the whole app (detect, track, type, axles, Excel) on recordings and print a summary.
    python scripts/run_gpu_safe.py -- python scripts/run_recordings.py data/raw/my_cctv/<file>.dav ...
"""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config_loader import load_config  # noqa: E402
from backend.pipeline import TrafficCountingPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    app = TrafficCountingPipeline(cfg)
    for n, v in enumerate(sys.argv[1:], 1):
        v, t0, last = Path(v), time.time(), [0.0]

        def progress(pct: float, msg: str) -> None:
            if time.time() - last[0] > 15:
                last[0] = time.time()
                print(f"recording {n}/{len(sys.argv) - 1} {pct:.1f}% {(time.time() - t0) / 60:.1f} min | {msg}", flush=True)

        _, day, start, _ = v.stem.split("_")  # ch1_20260412_0800_0900
        r = app.process_videos([v], run_id=f"test_{v.stem}", manual_start_dt=datetime.strptime(day + start, "%Y%m%d%H%M"), progress_cb=progress)
        print(f"== {v.stem}: finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        state = json.loads((ROOT / f"outputs/reports/test_{v.stem}_state.json").read_text(encoding="utf-8"))
        rows = state.get("all_counted") or r.get("all_counted") or []
        print(" counted", len(rows), dict(Counter(x["category"] for x in rows).most_common()))
        print(" axle status", dict(Counter(x["wheel_status"] for x in rows if x["wheel_status"] != "N/A")), "u-turns", sum(x["is_uturn"] for x in rows), flush=True)


if __name__ == "__main__":
    main()
