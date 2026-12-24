"""Drift checks that need no labels, because fraud labels arrive late."""
import numpy as np
import pandas as pd

from .data import CATEGORIES, FEATURES, features

# Only score drift raises the alarm. In this data several features (application volumes) move every
# month without hurting the model, so an alarm on them would never stop. They are reported to help
# find the cause once the alarm does ring.
SCORE_LIMIT, FEATURE_LIMIT = 0.10, 0.20


def psi(expected, actual, eps=1e-4):
    """Population stability index of two count vectors. Above 0.1 is a shift, above 0.2 a large one."""
    e, a = (np.clip(np.asarray(x, float) / max(np.sum(x), 1), eps, None) for x in (expected, actual))
    return float(np.sum((a - e) * np.log(a / e)))


class Reference:
    """Compact summary of the data a model was built on; later batches are compared with it."""

    def __init__(self, df, scores, bins=10):
        X = features(df)
        self.edges, self.counts = {}, {}
        for c in FEATURES:
            if c not in CATEGORIES:
                q = np.unique(np.nanquantile(X[c].astype(float), np.linspace(0, 1, bins + 1)[1:-1]))
                self.edges[c] = q
            self.counts[c] = self._count(X[c], c)
        self.score_edges = np.unique(np.quantile(scores, np.linspace(0, 1, bins + 1)[1:-1]))
        self.score_counts = self._bin(scores, self.score_edges)

    @staticmethod
    def _bin(x, edges):
        x = np.asarray(x, float)
        ok = ~np.isnan(x)
        n = np.bincount(np.searchsorted(edges, x[ok], side="right"), minlength=len(edges) + 1)
        return np.append(n, (~ok).sum())        # missing values get their own bin

    def _count(self, col, name):
        if name in CATEGORIES:
            return pd.Series(col).value_counts().reindex(CATEGORIES[name], fill_value=0).to_numpy()
        return self._bin(col, self.edges[name])

    def score_psi(self, scores):
        return psi(self.score_counts, self._bin(scores, self.score_edges))

    def check(self, df, scores):
        X = features(df)
        f = {c: psi(self.counts[c], self._count(X[c], c)) for c in FEATURES}
        shifted = sorted((c for c in f if f[c] > FEATURE_LIMIT), key=f.get, reverse=True)
        s = self.score_psi(scores)
        return dict(score_psi=s, shifted_features=shifted, feature_psi=f, alarm=s > SCORE_LIMIT)
