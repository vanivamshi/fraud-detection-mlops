"""Failure drills: break things on purpose and check that the system copes.

Runs against a throwaway registry. Writes results/drills.json and exits with an error if a drill fails.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = tempfile.mkdtemp()
os.environ |= {"MLFLOW_TRACKING_URI": f"sqlite:///{TMP}/mlflow.db", "FRAUDOPS_ARTIFACTS": f"file://{TMP}/artifacts",
               "MLFLOW_DISABLE_AGENT_HINT": "1", "FRAUDOPS_ADMIN_TOKEN": "drill"}
import numpy as np
from fastapi.testclient import TestClient

from fraudops import registry
from fraudops.data import FEATURES, months
from fraudops.gate import compare
from fraudops.lifecycle import build
from fraudops.models import FraudModel
from fraudops.pipeline import run_month, watch_live

results = []


def drill(name, ok, detail):
    results.append(dict(drill=name, passed=bool(ok), detail=detail))
    print("PASS" if ok else "FAIL", name, "-", detail, flush=True)


class Broken(FraudModel):
    """Ranks customers backwards."""

    def predict(self, df):
        p = super().predict(df)
        return np.sort(p)[::-1][np.argsort(np.argsort(p))]


if __name__ == "__main__":
    r = run_month(3, retrain_policy="never")
    v1 = r["model_version"]
    drill("normal month is scored", r["status"] == "scored", f"{r['rows']} rows, model {v1}")
    good = months(4)

    for name, breakage in {
        "missing column": lambda d: d.drop(columns="income"),
        "wrong unit (income in percent)": lambda d: d.assign(income=d["income"] * 100),
        "unknown category": lambda d: d.assign(device_os=d["device_os"].replace("linux", "beos")),
        "empty values": lambda d: d.assign(credit_risk_score=d["credit_risk_score"].astype(float).mask(d.index % 10 == 0)),
        "truncated file": lambda d: d.head(200)}.items():
        r = run_month(4, batch=breakage(good), retrain_policy="never")
        drill(f"refuses a batch with {name}", r["status"] == "refused", r.get("problem", "was scored")[:160])

    calm = run_month(4, retrain_policy="never")
    drill("untouched month raises no drift alarm", not calm["drift_alarm"], f"score PSI {calm['score_psi']}, shifted {calm['shifted_features']}")
    shifted = good.assign(credit_risk_score=good["credit_risk_score"] + 80)
    r = run_month(4, batch=shifted, retrain_policy="never")
    drill("sudden shift raises the drift alarm", r["status"] == "scored" and r["drift_alarm"], f"score PSI {r['score_psi']}")

    live, _ = registry.load()
    bad = Broken(live.kind, live.model, live.calibrator, {**live.info, "months": [0, 1]})
    bad.reference = live.reference
    verdict = compare(months(2), bad, live)
    drill("gate rejects a broken model", not verdict["passed"], "; ".join(verdict["reasons"]))

    v2 = registry.register(bad, tags={"reason": "drill: forced past the gate"})
    with TestClient(__import__("fraudops.service", fromlist=["app"]).app) as api:
        registry.promote(v2)
        api.post("/reload", headers={"X-Admin-Token": "drill"}).raise_for_status()
        before = api.get("/health").json()["model_version"]
        back = watch_live(2)
        api.post("/reload", headers={"X-Admin-Token": "drill"}).raise_for_status()
        after = api.get("/health").json()["model_version"]
        drill("bad live model is rolled back once labels arrive", (before, back, after) == (v2, v1, v1), f"live model went {before} -> {after}")

        real = registry.load
        registry.load = lambda *a: (_ for _ in ()).throw(OSError("registry is down"))
        code = api.post("/reload", headers={"X-Admin-Token": "drill"}).status_code
        row = good[FEATURES].head(1).to_dict("records")
        still = api.post("/predict", json={"applications": row}).status_code
        registry.load = real
        drill("service keeps scoring when the registry is down", (code, still) == (503, 200), f"reload {code}, predict {still}")

    (ROOT / "results/drills.json").write_text(json.dumps(results, indent=1))
    sys.exit(not all(r["passed"] for r in results))
