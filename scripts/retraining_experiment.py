"""When is retraining worth it? Replay months 3-7 under different policies.

Before each month the policy may retrain on the months whose labels have arrived. Runs on the real
data and on a simulated attack that starts in month 4. Writes results/retraining.jsonl.
"""
import json
import os
import sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("FRAUDOPS_THREADS", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraudops import attack
from fraudops.data import ROOT, months
from fraudops.decisions import evaluate
from fraudops.gate import compare
from fraudops.lifecycle import LABEL_DELAY, build, labelled_months, underperforms

FIRST, LAST = 3, 7
# name: (when to retrain, use the release gate, label delay)
POLICIES = {"never": ("never", True, LABEL_DELAY), "on score drift": ("drift", True, LABEL_DELAY),
            "on performance": ("performance", True, LABEL_DELAY), "monthly": ("monthly", True, LABEL_DELAY),
            "monthly, no gate": ("monthly", False, LABEL_DELAY), "monthly, instant labels": ("monthly", True, 0)}


def run(job):
    kind, world, seed = job
    load = attack.load if world == "attack" else months
    # Policies often want the same model, so build each once; its training time is charged to each policy.
    make = lru_cache(None)(lambda known: build(kind, list(known), seed, load))
    month = lru_cache(None)(load)
    rows = []
    for policy, (when, gated, delay) in POLICIES.items():
        live, _, spent = make(tuple(labelled_months(FIRST)))
        trained_at, alarm = FIRST, False
        for m in range(FIRST, LAST + 1):
            event, chance, recall, slump = None, None, None, False
            known = labelled_months(m, delay)
            if m > FIRST and known[-1] not in live.info["months"]:
                slump, recall = underperforms(live, month(known[-1]))
            if m > FIRST and {"monthly": True, "drift": alarm, "performance": slump, "never": False}[when]:
                new, keep, s = make(tuple(known))
                spent += s
                verdict = compare(keep, new, live)
                chance = verdict["chance_better"]
                event = "promoted" if verdict["passed"] or not gated else "rejected"
                if event == "promoted":
                    live, trained_at = new, m
            df = month(m)
            p = live.predict(df)
            drift = live.reference.check(df, p)  # seen at the end of month m, so it can only affect m + 1
            alarm = drift["alarm"]
            rows.append(dict(kind=kind, world=world, policy=policy, seed=seed, month=m, model_from=trained_at, event=event,
                             chance_better=chance, performance_alarm=bool(slump), labelled_recall=recall,
                             train_seconds_total=spent, score_psi=drift["score_psi"], shifted=drift["shifted_features"],
                             alarm=bool(alarm), **evaluate(df, p)))
    return rows


if __name__ == "__main__":
    jobs = [(k, w, s) for s in range(5) for w in ("real", "attack") for k in ("xgboost", "lightgbm")]
    with get_context("spawn").Pool(2) as pool, open(ROOT / "results/retraining.jsonl", "w") as f:
        for rows in pool.imap_unordered(run, jobs):
            f.writelines(json.dumps(r) + "\n" for r in rows); f.flush()
            for p in POLICIES:
                x = [r for r in rows if r["policy"] == p]
                print(f"{x[0]['kind']:9} {x[0]['world']:6} seed {x[0]['seed']} {p:24}", [round(r["savings_per_1000"]) for r in x],
                      [r["event"] or "-" for r in x], flush=True)
