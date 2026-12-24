import numpy as np
import pytest

from fraudops import models
from fraudops.data import FEATURES, TARGET, BadBatch, features, validate
from fraudops.decisions import FALSE_BLOCK_COST, block, calibration_error, recall_at_fpr, savings_per_1000
from fraudops.gate import chance_better, compare
from fraudops.lifecycle import build, labelled_months
from fraudops.monitoring import Reference, psi


def test_good_batch_passes_and_bad_batches_do_not(fake):
    df = fake(0)
    validate(df, labelled=True)
    for bad in (df.drop(columns="income"), df.assign(income=50.0), df.assign(source="FAX"),
                df.assign(velocity_6h=np.nan), df.assign(foreign_request=3), df.head(10)):
        with pytest.raises(BadBatch):
            validate(bad)


def test_features_never_contain_label_or_month(fake):
    X = features(fake(0).assign(month=3))
    assert list(X) == FEATURES and not {TARGET, "month", "device_fraud_count"} & set(X)


def test_features_do_not_depend_on_the_batch(fake):
    """One row must be encoded the same alone as inside a big batch, or live scores would be wrong."""
    df = fake(0)
    one, many = features(df.iloc[[5]]), features(df).iloc[[5]]
    assert one.equals(many)
    assert np.isnan(features(df.assign(bank_months_count=-1))["bank_months_count"]).all()


def test_block_rule_minimises_expected_cost():
    p, loss = np.meshgrid(np.linspace(.001, .999, 50), np.linspace(10, 2000, 50))
    cost_block, cost_approve = (1 - p) * FALSE_BLOCK_COST, p * loss
    assert (block(p, loss) == (cost_block < cost_approve)).all()


def test_savings_by_hand():
    y, p, loss = np.array([1, 1, 0, 0]), np.array([.9, .001, .9, .001]), np.full(4, 1000.0)
    assert savings_per_1000(y, p, loss) == pytest.approx(1000 * (1000 - FALSE_BLOCK_COST) / 4)


def test_metrics_on_known_answers():
    y = np.array([0] * 100 + [1] * 10)
    assert recall_at_fpr(y, y + 0.0) == 1
    r = np.random.default_rng(0)
    p = r.random(200_000)
    truth = (r.random(200_000) < p).astype(int)
    assert calibration_error(truth, p) < .01 < .1 < calibration_error(truth, p ** 3)


def test_labels_are_never_used_before_they_arrive():
    for m in range(3, 8):
        assert max(labelled_months(m)) == m - 2


@pytest.mark.parametrize("kind", models.KINDS)
def test_each_model_learns_saves_and_reloads(kind, fake, world, tmp_path):
    m = models.train(kind, fake(0), fake(1))
    test = fake(9)
    p = m.predict(test)
    assert p[test[TARGET] == 1].mean() > 2 * p[test[TARGET] == 0].mean()
    assert calibration_error(test[TARGET].to_numpy(), p) < .03
    m.save(tmp_path / "m")
    np.testing.assert_array_equal(models.FraudModel.load(tmp_path / "m").predict(test), p)


def test_training_is_repeatable(fake, world):
    for kind in models.KINDS:
        a, b = (models.train(kind, fake(0), fake(1), seed=3).predict(fake(2)) for _ in range(2))
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_gate_holdout_is_unseen(world):
    model, keep, _ = build("lightgbm", [0, 1])
    n = len(world[1])
    assert len(keep) == n // 4 and model.info["rows"] == len(world[0]) + n - n // 4
    alone, _, _ = build("lightgbm", [1])
    assert alone.info["rows"] == n - n // 4


def test_gate_prefers_the_better_model(fake, world):
    good = models.train("lightgbm", fake(0), fake(1))
    noisy = models.train("lightgbm", fake(0).assign(**{TARGET: fake(5)[TARGET].to_numpy()}), fake(1))
    test = fake(9, n=20_000)
    assert compare(test, good, noisy)["passed"] and not compare(test, noisy, good)["passed"]
    p = good.predict(test)
    assert chance_better(test, p, p) == .5 and not compare(test, good, good)["passed"]


def test_drift(fake, world):
    assert psi([10, 20], [100, 200]) == pytest.approx(0) and psi([90, 10], [10, 90]) > 1
    m = models.train("lightgbm", fake(0), fake(1))
    ref = Reference(fake(1), m.predict(fake(1)))
    same, moved = fake(2), fake(2, shift=100)
    assert not ref.check(same, m.predict(same))["alarm"]
    out = ref.check(moved, m.predict(moved))
    assert out["alarm"] and out["shifted_features"][0] == "credit_risk_score"
