"""Give each model the same number of tuning trials, on months 0 and 1 only.

Later months stay untouched, so every result reported on them is a fair test.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optuna
from sklearn.metrics import average_precision_score

from fraudops.data import MONTHLY, TARGET, features, months, prepare
from fraudops.models import KINDS, PARAMS, _fit, _raw

TRIALS = 30


def space(kind, t):
    if kind == "logistic":
        return dict(alpha=t.suggest_float("alpha", 0.1, 1e4, log=True))
    shared = dict(learning_rate=t.suggest_float("learning_rate", .02, .2, log=True),
                  subsample=t.suggest_float("subsample", .5, 1), colsample_bytree=t.suggest_float("colsample_bytree", .3, 1),
                  reg_lambda=t.suggest_float("reg_lambda", 1e-2, 100, log=True))
    if kind == "xgboost":
        return shared | dict(max_depth=t.suggest_int("max_depth", 2, 8),
                             min_child_weight=t.suggest_float("min_child_weight", 1, 100, log=True))
    return shared | dict(num_leaves=t.suggest_int("num_leaves", 4, 128, log=True),
                         min_child_samples=t.suggest_int("min_child_samples", 10, 500, log=True))


if __name__ == "__main__":
    if not MONTHLY.exists():
        prepare()
    a, b = months(0), months(1)
    stop, score = b.iloc[::2], b.iloc[1::2]     # choose tree count and settings on different rows
    X, Xs, Xe = features(a), features(stop), features(score)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = {}
    for kind in KINDS:
        def objective(t):
            m = _fit(kind, X, a[TARGET], Xs, stop[TARGET], space(kind, t), 0)
            return average_precision_score(score[TARGET], _raw(m, Xe))
        t0, study = time.time(), optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=TRIALS)
        out[kind] = dict(params=study.best_params, average_precision=study.best_value, trials=TRIALS,
                         seconds=round(time.time() - t0, 1))
        print(kind, out[kind], flush=True)
        PARAMS.write_text(json.dumps(out, indent=1))
