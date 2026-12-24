"""A SIMULATED change in fraudster behaviour, for testing. The real dataset contains no such event.

From `ATTACK_FROM` on, fraudsters copy honest customers on the features that used to give them
away, and leave a new trace: most reuse one device for several email addresses.
"""
import numpy as np

from .data import TARGET, months

ATTACK_FROM = 4
COPIED = ["device_os", "housing_status", "credit_risk_score", "income", "name_email_similarity",
          "prev_address_months_count", "current_address_months_count", "has_other_cards", "keep_alive_session",
          "phone_home_valid", "customer_age", "date_of_birth_distinct_emails_4w", "email_is_free"]


def attacked(df, seed=0):
    df, rng = df.reset_index(drop=True).copy(), np.random.default_rng(seed)
    fraud, honest = np.flatnonzero(df[TARGET] == 1), np.flatnonzero(df[TARGET] == 0)
    donor = rng.choice(honest, len(fraud))      # one donor per fraud keeps the copied values consistent
    df.loc[fraud, COPIED] = df.loc[donor, COPIED].to_numpy()
    df = df.astype({c: t for c, t in months(0).dtypes.items() if c in COPIED})
    df.loc[fraud[rng.random(len(fraud)) < .6], "device_distinct_emails_8w"] = 2
    return df


def load(*which):
    import pandas as pd
    return pd.concat([attacked(months(m), m) if m >= ATTACK_FROM else months(m) for m in which], ignore_index=True)
