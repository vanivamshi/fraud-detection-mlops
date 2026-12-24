"""Loading, validating and preparing monthly batches of bank account applications."""
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

ROOT = Path(__file__).resolve().parents[1]
RAW, MONTHLY = ROOT / "data/raw/Base.csv", ROOT / "data/monthly"
TARGET = "fraud_bool"

CATEGORIES = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}
BINARY = ["email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards", "foreign_request",
          "keep_alive_session"]
# (low, high) limits that catch broken feeds, not unusual customers.
NUMERIC = {
    "income": (0, 1), "name_email_similarity": (0, 1), "prev_address_months_count": (-1, 1200),
    "current_address_months_count": (-1, 1200), "customer_age": (10, 120), "days_since_request": (0, 365),
    "intended_balcon_amount": (-1000, 10_000), "zip_count_4w": (0, 100_000), "velocity_6h": (-1000, 100_000),
    "velocity_24h": (0, 100_000), "velocity_4w": (0, 100_000), "bank_branch_count_8w": (0, 100_000),
    "date_of_birth_distinct_emails_4w": (0, 1000), "credit_risk_score": (-1000, 1000),
    "bank_months_count": (-1, 1200), "proposed_credit_limit": (0, 100_000),
    "session_length_in_minutes": (-1, 1440), "device_distinct_emails_8w": (-1, 100),
}
# `month` is left out on purpose: a model cannot learn anything about months it has not seen.
# `device_fraud_count` is left out because it is always 0 in this dataset.
FEATURES = [*NUMERIC, *BINARY, *CATEGORIES]
# In these columns a negative value is the dataset's code for "missing".
NEGATIVE_MEANS_MISSING = ["prev_address_months_count", "current_address_months_count", "intended_balcon_amount",
                          "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]


def schema(labelled=True):
    cols = {c: pa.Column(float, pa.Check.in_range(lo, hi), coerce=True) for c, (lo, hi) in NUMERIC.items()}
    cols |= {c: pa.Column(int, pa.Check.isin([0, 1]), coerce=True) for c in BINARY}
    cols |= {c: pa.Column(str, pa.Check.isin(v)) for c, v in CATEGORIES.items()}
    if labelled:
        cols[TARGET] = pa.Column(int, pa.Check.isin([0, 1]), coerce=True)
    return pa.DataFrameSchema(cols, strict=False)


class BadBatch(ValueError):
    """The batch must not be scored or trained on."""


def validate(df, labelled=False, min_rows=1000):
    """Return the checked batch, or raise BadBatch with every problem found."""
    problems = []
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows, expected at least {min_rows}")
    try:
        df = schema(labelled).validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        f = e.failure_cases
        for (col, check), n in f.groupby([f["column"].fillna(f["failure_case"]).astype(str), "check"]).size().items():
            problems.append(f"{col}: {check} ({n} cases)")
    if problems:
        raise BadBatch("; ".join(problems))
    return df


def features(df):
    """Model input: fixed column order, explicit missing values, fixed category codes."""
    X = df[FEATURES].copy()
    for c in NUMERIC:
        X[c] = X[c].astype("float32")
    for c in NEGATIVE_MEANS_MISSING:
        X[c] = X[c].where(X[c] >= 0, np.nan)
    for c in BINARY:
        X[c] = X[c].astype("int8")
    for c, values in CATEGORIES.items():
        X[c] = pd.Categorical(X[c], categories=values)
    return X


def prepare():
    """Split the raw file into one parquet file per month."""
    df = pd.read_csv(RAW)
    MONTHLY.mkdir(parents=True, exist_ok=True)
    for m, part in df.groupby("month"):
        validate(part, labelled=True).to_parquet(MONTHLY / f"{m}.parquet", index=False)


def months(*which):
    return pd.concat([pd.read_parquet(MONTHLY / f"{m}.parquet") for m in which], ignore_index=True)
