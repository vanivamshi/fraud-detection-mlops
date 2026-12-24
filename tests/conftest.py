"""Tests use invented data, so they run anywhere without the licensed dataset."""
import os

os.environ |= {"MLFLOW_DISABLE_AGENT_HINT": "1", "FRAUDOPS_THREADS": "2"}
import numpy as np
import pytest

from fraudops.data import BINARY, CATEGORIES, NUMERIC, TARGET


def fake_month(seed, n=4000, shift=0.0):
    import pandas as pd
    r = np.random.default_rng(seed)
    d = {c: r.uniform(max(lo, -1), min(hi, 100), n) for c, (lo, hi) in NUMERIC.items()}
    d["customer_age"] = r.choice(np.arange(10, 91, 10), n).astype(float)
    d["credit_risk_score"] = r.normal(130 + shift, 70, n)
    d["proposed_credit_limit"] = r.choice([200.0, 500.0, 1500.0, 2000.0], n)
    d |= {c: r.integers(0, 2, n) for c in BINARY} | {c: r.choice(v, n) for c, v in CATEGORIES.items()}
    z = -5 + .02 * (d["credit_risk_score"] - 130 - shift) + 2 * (np.array(d["device_os"]) == "windows") - d["has_other_cards"]
    d[TARGET] = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame(d)


@pytest.fixture
def fake():
    return fake_month


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Fake months, small models and an empty registry."""
    import pandas as pd

    from fraudops import lifecycle, models, pipeline
    data = {m: fake_month(m) for m in range(8)}
    get = lambda *ms: pd.concat([data[m] for m in ms], ignore_index=True)
    monkeypatch.setattr(lifecycle, "months", get); monkeypatch.setattr(pipeline, "months", get)
    monkeypatch.setattr(models, "tuned", lambda kind: {})
    monkeypatch.setattr(models, "MAX_TREES", 60)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("FRAUDOPS_ARTIFACTS", f"file://{tmp_path}/artifacts")
    return data
