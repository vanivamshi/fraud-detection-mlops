"""XGBoost vs LightGBM vs logistic regression, tested on later months and on a random split.

Train on months 0-4, stop and calibrate on 5, test on 6-7. The random split uses the same
row counts drawn from all months. Writes results/comparison.jsonl.
"""
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("FRAUDOPS_THREADS", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraudops.data import ROOT, months
from fraudops.decisions import evaluate
from fraudops.models import KINDS, train


def run(job):
    kind, split, seed = job
    parts = months(0, 1, 2, 3, 4), months(5), months(6, 7)
    if split == "random":
        a, b = len(parts[0]), len(parts[0]) + len(parts[1])
        df = months(*range(8)).sample(frac=1, random_state=seed)
        parts = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    t0 = time.perf_counter()
    m = train(kind, parts[0], parts[1], seed=seed)
    fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = m.predict(parts[2])
    return dict(kind=kind, split=split, seed=seed, train_seconds=fit, trees=m.info["trees"],
                rows_per_second=len(p) / (time.perf_counter() - t0), **evaluate(parts[2], p))


if __name__ == "__main__":
    jobs = [(k, s, seed) for seed in range(5) for s in ("time", "random") for k in KINDS]
    with get_context("spawn").Pool(2) as pool, open(ROOT / "results/comparison.jsonl", "w") as f:
        for r in pool.imap_unordered(run, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{r['kind']:9} {r['split']:6} seed {r['seed']}  recall@5% {r['recall_at_5fpr']:.3f}  AP {r['average_precision']:.3f}  "
                  f"savings {r['savings_per_1000']:.0f}  cal {r['calibration_error']:.4f}  {r['train_seconds']:.0f}s", flush=True)
