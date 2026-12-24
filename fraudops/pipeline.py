"""The monthly job: check data, score, watch for drift, retrain, gate, promote, roll back.

    python -m fraudops.pipeline --month 4        one month
    python -m fraudops.pipeline --replay         months 3 to 7 in order
"""
import argparse
import json
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from prefect import flow, get_run_logger, task

from . import registry
from .data import BadBatch, months, validate
from .decisions import evaluate
from .gate import chance_better
from .lifecycle import build, challenge, labelled_months, underperforms

KINDS = ("xgboost", "lightgbm")
ROLLBACK_CONFIDENCE = 0.95


@task
def check_batch(df):
    """(clean batch, None) or (None, problem). A bad batch is an expected outcome, not a crash."""
    try:
        return validate(df), None
    except BadBatch as e:
        return None, str(e)


@task
def bootstrap(month):
    """First run only: train both kinds and start with the better one."""
    known, built = labelled_months(month), []
    for kind in KINDS:
        model, keep, _ = build(kind, known)
        built.append((evaluate(keep, model.predict(keep)), model))
    metrics, model = max(built, key=lambda b: b[0]["savings_per_1000"])
    version = registry.register(model, metrics, {"reason": "first model"})
    registry.promote(version)
    return version


@task
def score(df):
    model, version = registry.load()
    p = model.predict(df)
    return p, model.reference.check(df, p), version


@task
def retrain(month):
    """Train both kinds on every labelled month. Promote the best one that passes the gate."""
    live, live_version = registry.load()
    results = []
    for kind in KINDS:
        model, verdict, _ = challenge(live, kind, labelled_months(month))
        version = registry.register(model, {"chance_better": verdict["chance_better"], "calibration_error": verdict["calibration_error"]},
                                    {"gate": "passed" if verdict["passed"] else "; ".join(verdict["reasons"])[:4000]})
        results.append((verdict["passed"], verdict["chance_better"], version))
    passed, _, version = max(results)
    if passed:
        registry.promote(version)
    return dict(promoted=version if passed else None, replaced=live_version if passed else None, candidates=[r[2] for r in results])


@task
def check_performance(month):
    """Compare the live model's fraud detection on a newly labelled month with its own test result."""
    model, _ = registry.load()
    if month in model.info["months"]:
        return dict(alarm=False, recall=None)
    alarm, recall = underperforms(model, months(month))
    return dict(alarm=bool(alarm), recall=round(recall, 4), expected=model.info["recall"])


@task
def watch_live(month):
    """Once a month's labels arrive, return to the previous model if it would clearly have done better."""
    version, old = registry.champion_version(), registry.previous_version()
    if old is None or registry.client().get_model_version(registry.NAME, str(old)).tags.get("rolled_back"):
        return None
    df = months(month)
    new_model, old_model = registry.load(version)[0], registry.load(old)[0]
    if max(new_model.info["months"]) >= month:
        return None                             # it was trained on this month, so the test would be unfair
    old_better = chance_better(df, old_model.predict(df), new_model.predict(df))
    return registry.rollback() if old_better >= ROLLBACK_CONFIDENCE else None


@flow(name="fraud-month", log_prints=True)
def run_month(month, batch=None, retrain_policy="performance"):
    """Everything that happens for one month. `batch` replaces the stored data (used by the drills).

    retrain_policy: "performance" (when detection drops on labelled data), "monthly" or "never".
    """
    log = get_run_logger()
    report = dict(month=month, rolled_back_to=None, performance=None, retrained=None)
    if registry.champion_version() is None:
        bootstrap(month)
    elif labelled_months(month):
        report["rolled_back_to"] = watch_live(labelled_months(month)[-1])
    if labelled_months(month):
        report["performance"] = check_performance(labelled_months(month)[-1])
        if report["performance"]["alarm"]:
            log.warning("fraud detection has dropped: %s", report["performance"])
    if len(labelled_months(month)) > 2 and (retrain_policy == "monthly" or (
            retrain_policy == "performance" and report["performance"]["alarm"])):
        report["retrained"] = retrain(month)
    df, problem = check_batch(months(month) if batch is None else batch)
    if problem:
        log.error("batch refused: %s", problem)
        return report | dict(status="refused", problem=problem)
    _, drift, version = score(df)
    if drift["alarm"]:
        log.warning("drift: score PSI %.3f, shifted: %s", drift["score_psi"], drift["shifted_features"])
    return report | dict(status="scored", rows=len(df), model_version=version, drift_alarm=drift["alarm"],
                         score_psi=round(drift["score_psi"], 4), shifted_features=drift["shifted_features"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", type=int)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    if not a.replay and a.month is None:
        ap.error("give --month or --replay")
    for m in range(3, 8) if a.replay else [a.month]:
        print(json.dumps(run_month(m)))
