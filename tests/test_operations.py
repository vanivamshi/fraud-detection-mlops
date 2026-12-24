import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraudops import registry
from fraudops.data import FEATURES
from fraudops.pipeline import retrain, run_month, watch_live


@pytest.fixture(scope="session", autouse=True)
def prefect_db():
    from prefect.testing.utilities import prefect_test_harness
    with prefect_test_harness(server_startup_timeout=60):
        yield


def test_pipeline_month_by_month(world):
    first = run_month(3)
    assert first["status"] == "scored" and first["model_version"] == registry.champion_version()
    second = run_month(4, retrain_policy="monthly")
    assert len(second["retrained"]["candidates"]) == 2      # one XGBoost and one LightGBM challenger
    refused = run_month(5, batch=world[5].assign(income=7.0), retrain_policy="never")
    assert refused["status"] == "refused" and "income" in refused["problem"]


def test_performance_drop_triggers_retraining(world):
    """Fraudsters swap devices: scores look normal overall, but labelled detection falls."""
    assert run_month(3)["performance"]["alarm"] is False
    assert run_month(4)["retrained"] is None
    for m in range(3, 8):                       # later months follow a new pattern
        r = np.random.default_rng(m)
        world[m]["fraud_bool"] = (r.random(len(world[m])) < np.where(world[m]["source"] == "TELEAPP", .06, .003)).astype(int)
    out = run_month(5)
    assert out["performance"]["alarm"] and len(out["retrained"]["candidates"]) == 2


def test_promote_and_rollback(world):
    run_month(3, retrain_policy="never")
    v1 = registry.champion_version()
    with pytest.raises(LookupError):
        registry.rollback()
    v2 = registry.register(registry.load()[0])
    assert registry.champion_version() == v1                # registering does not go live
    registry.promote(v2)
    assert (registry.champion_version(), registry.previous_version()) == (v2, v1)
    assert registry.rollback() == v1 == registry.champion_version()


def test_a_good_live_model_is_left_alone(world):
    run_month(3, retrain_policy="never")
    registry.promote(registry.register(registry.load()[0]))
    assert watch_live.fn(2) is None


@pytest.fixture
def api(world, monkeypatch):
    monkeypatch.setenv("FRAUDOPS_ADMIN_TOKEN", "secret")
    run_month(3, retrain_policy="never")
    from fraudops.service import app
    with TestClient(app) as c:
        yield c


def rows(df, n):
    return json.loads(df[FEATURES].head(n).to_json(orient="records"))


def test_service_matches_offline_scores(api, world):
    out = api.post("/predict", json={"applications": rows(world[4], 50)}).json()
    offline = registry.load()[0].predict(world[4].head(50))
    np.testing.assert_allclose([r["fraud_probability"] for r in out["results"]], offline, atol=1e-5)
    assert {r["decision"] for r in out["results"]} <= {"block", "approve"}
    assert out["model_version"] == api.get("/health").json()["model_version"]


@pytest.mark.parametrize("change", [{"income": 50}, {"source": "FAX"}, {"income": None}, {"surprise": 1}])
def test_service_rejects_bad_input(api, world, change):
    r = rows(world[4], 1)[0] | change
    assert api.post("/predict", json={"applications": [r]}).status_code == 422
    assert api.post("/predict", json={"applications": []}).status_code == 422


def test_reload_needs_the_token(api, monkeypatch):
    assert api.post("/reload").status_code == 403
    assert api.post("/reload", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert api.post("/reload", headers={"X-Admin-Token": "secret"}).status_code == 200
    monkeypatch.delenv("FRAUDOPS_ADMIN_TOKEN")
    assert api.post("/reload", headers={"X-Admin-Token": ""}).status_code == 403


def test_metrics_report_live_drift(api, world, fake):
    def psi_now():
        line = next(x for x in api.get("/metrics").text.splitlines() if x.startswith("fraud_score_psi "))
        return float(line.split()[1])
    for i in range(2):
        api.post("/predict", json={"applications": rows(world[4].iloc[i * 1000:], 1000)})
    calm = psi_now()
    for i in range(4):
        api.post("/predict", json={"applications": rows(fake(4, shift=150).iloc[i * 1000:], 1000)})
    assert calm < .1 < psi_now()
