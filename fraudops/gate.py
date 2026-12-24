"""Decide whether a new model replaces the live one, on data neither was fitted to."""
import numpy as np

from .decisions import FALSE_BLOCK_COST, block, calibration_error, fraud_loss

MIN_CONFIDENCE, MAX_CALIBRATION_ERROR = 0.80, 0.01


def _money(y, p, loss):
    b = block(p, loss)
    return np.where(b & (y == 1), loss, 0) - np.where(b & (y == 0), FALSE_BLOCK_COST, 0)


def chance_better(df, p_new, p_old, draws=2000, seed=0):
    """Bootstrap chance that the new model saves more money. Both score the same customers."""
    y, loss = df["fraud_bool"].to_numpy(), fraud_loss(df)
    d = _money(y, p_new, loss) - _money(y, p_old, loss)
    d = d[d != 0]                               # only disagreements matter
    if not len(d):
        return 0.5
    w = np.random.default_rng(seed).poisson(1, (draws, len(d)))
    total = w @ d
    return float((total > 0).mean() + 0.5 * (total == 0).mean())


def compare(df, new, old):
    """{passed, reasons, ...}. Every check must pass."""
    p_new, p_old, y = new.predict(df), old.predict(df), df["fraud_bool"].to_numpy()
    chance, cal = chance_better(df, p_new, p_old), calibration_error(y, p_new)
    checks = {f"{chance:.0%} chance of saving more, need {MIN_CONFIDENCE:.0%}": chance >= MIN_CONFIDENCE,
              f"calibration error {cal:.4f}, limit {MAX_CALIBRATION_ERROR}": cal <= MAX_CALIBRATION_ERROR,
              "scores are valid probabilities": bool(np.isfinite(p_new).all() and p_new.std() > 0)}
    return dict(passed=all(checks.values()), chance_better=chance, calibration_error=cal,
                reasons=[k for k, ok in checks.items() if not ok])
