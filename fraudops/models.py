"""XGBoost, LightGBM and logistic regression behind one interface, with calibration."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import BINARY, CATEGORIES, NUMERIC, ROOT, TARGET, features

THREADS = int(os.environ.get("FRAUDOPS_THREADS", 6))
KINDS = ("xgboost", "lightgbm", "logistic")
PARAMS = ROOT / "results/params.json"
MAX_TREES, PATIENCE = 2000, 50


def tuned(kind):
    return json.loads(PARAMS.read_text())[kind]["params"] if PARAMS.exists() else {}


def _fit(kind, X, y, X_stop, y_stop, params, seed):
    if kind == "xgboost":
        m = xgb.XGBClassifier(n_estimators=MAX_TREES, early_stopping_rounds=PATIENCE, eval_metric="aucpr",
                              tree_method="hist", enable_categorical=True, n_jobs=THREADS, random_state=seed, **params)
        return m.fit(X, y, eval_set=[(X_stop, y_stop)], verbose=False)
    if kind == "lightgbm":
        m = lgb.LGBMClassifier(n_estimators=MAX_TREES, metric="average_precision", n_jobs=THREADS, random_state=seed,
                               subsample_freq=1, deterministic=True, force_row_wise=True, verbose=-1, **params)
        return m.fit(X, y, eval_X=X_stop, eval_y=y_stop, callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    if kind == "logistic":
        prep = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()), list(NUMERIC)),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORIES))])
        return make_pipeline(prep, LogisticRegression(max_iter=1000, **params)).fit(X, y)
    raise ValueError(f"unknown model {kind!r}")


def _raw(model, X):
    return model.predict_proba(X)[:, 1]


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


@dataclass
class FraudModel:
    """A classifier plus the calibration that turns its score into a usable probability."""
    kind: str
    model: object
    calibrator: object
    info: dict = field(default_factory=dict)

    def predict(self, df):
        z = _logit(_raw(self.model, features(df)))
        return self.calibrator.predict_proba(z[:, None])[:, 1]

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(folder) / "model.joblib")
        (Path(folder) / "info.json").write_text(json.dumps({"kind": self.kind, **self.info}, indent=1))

    @staticmethod
    def load(folder):
        """Only load files this project wrote: joblib can run code."""
        return joblib.load(Path(folder) / "model.joblib")


def train(kind, fit_df, recent_df, params=None, seed=0):
    """Fit on `fit_df`. Half of `recent_df` picks the number of trees, the other half calibrates."""
    params = tuned(kind) if params is None else params
    half = np.random.default_rng(seed).permutation(len(recent_df)) < len(recent_df) // 2
    stop, cal = recent_df[half], recent_df[~half]
    model = _fit(kind, features(fit_df), fit_df[TARGET], features(stop), stop[TARGET], params, seed)
    calibrator = LogisticRegression(alpha=1e-6).fit(_logit(_raw(model, features(cal)))[:, None], cal[TARGET])
    trees = {"xgboost": lambda: model.best_iteration + 1, "lightgbm": lambda: model.best_iteration_}.get(kind, lambda: 0)()
    return FraudModel(kind, model, calibrator, dict(trees=int(trees), rows=len(fit_df) + len(recent_df), seed=seed))
