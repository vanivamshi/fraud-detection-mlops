"""The model-building steps shared by the experiment and the live pipeline."""
import time

from .data import TARGET, months
from .decisions import recall_at_fpr
from .gate import compare
from .models import train
from .monitoring import Reference

LABEL_DELAY = 1                 # labels of month m are complete at the end of month m + 1
MAX_RECALL_DROP = 0.20          # retrain when a labelled month falls this far below the model's own test


def labelled_months(serving_month, delay=LABEL_DELAY):
    """Months whose labels are known when `serving_month` begins."""
    return list(range(serving_month - delay))


def build(kind, known, seed=0, load=None):
    """Train on `known` months. Returns (model, rows kept for the gate, seconds).

    The newest month is split: half joins the training data, so new fraud patterns are learned;
    a quarter stops and calibrates training; a quarter is kept unseen for the gate.
    """
    import pandas as pd
    load = load or months
    *older, newest = known
    d = load(newest).sample(frac=1, random_state=seed)
    a, b = len(d) // 2, 3 * len(d) // 4
    fit, recent, keep = d.iloc[:a], d.iloc[a:b], d.iloc[b:]
    if older:
        fit = pd.concat([load(*older), fit], ignore_index=True)
    t0 = time.perf_counter()
    model = train(kind, fit, recent, seed=seed)
    seconds = time.perf_counter() - t0
    recall = recall_at_fpr(keep[TARGET].to_numpy(), model.predict(keep))
    model.info |= dict(months=list(known), seconds=round(seconds, 2), recall=round(recall, 4))
    model.reference = Reference(recent, model.predict(recent))
    return model, keep, seconds


def underperforms(model, labelled):
    """Has fraud detection dropped on a month whose labels have arrived? Unlike score drift, this
    notices when fraudsters change while the overall population looks the same."""
    now = recall_at_fpr(labelled[TARGET].to_numpy(), model.predict(labelled))
    return now < (1 - MAX_RECALL_DROP) * model.info["recall"], now


def challenge(champion, kind, known, seed=0):
    """Build a challenger and run it through the gate against the live model."""
    model, keep, seconds = build(kind, known, seed)
    return model, compare(keep, model, champion), seconds
