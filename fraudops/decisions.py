"""From fraud probabilities to decisions, and what those decisions cost.

The dataset has no money figures, so these two are ASSUMPTIONS. Change them here.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

LOSS_SHARE = 0.75               # share of the credit limit lost when a fraud is approved
FALSE_BLOCK_COST = 50.0         # cost of turning away one honest customer


def fraud_loss(df):
    return LOSS_SHARE * df["proposed_credit_limit"].to_numpy(float)


def block(p, loss):
    """Block when the expected fraud loss exceeds the expected cost of a wrong block."""
    return p * loss > (1 - p) * FALSE_BLOCK_COST


def savings_per_1000(y, p, loss):
    """Money saved per 1,000 applications against approving everyone."""
    b = block(p, loss)
    return 1000 * (np.sum(loss[b & (y == 1)]) - FALSE_BLOCK_COST * np.sum(b & (y == 0))) / len(y)


def recall_at_fpr(y, p, fpr=0.05):
    """Share of fraud caught when 5% of honest customers are flagged (the dataset authors' metric)."""
    f, t, _ = roc_curve(y, p)
    return float(t[np.searchsorted(f, fpr, side="right") - 1])


def calibration_error(y, p, bins=10):
    """Average gap between predicted and actual fraud rate over equal-sized groups."""
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(g) * abs(y[g].mean() - p[g].mean()) for g in groups) / len(y))


def evaluate(df, p):
    y, loss = df["fraud_bool"].to_numpy(), fraud_loss(df)
    b, older = block(p, loss), (df["customer_age"] >= 50).to_numpy()
    honest = y == 0
    return dict(n=len(y), fraud_rate=float(y.mean()), recall_at_5fpr=recall_at_fpr(y, p),
                average_precision=float(average_precision_score(y, p)), auc=float(roc_auc_score(y, p)),
                calibration_error=calibration_error(y, p), savings_per_1000=float(savings_per_1000(y, p, loss)),
                blocked=float(b.mean()), fraud_caught=float(b[y == 1].mean()),
                false_block_rate=float(b[honest].mean()), false_block_rate_50_plus=float(b[honest & older].mean()),
                false_block_rate_under_50=float(b[honest & ~older].mean()))
