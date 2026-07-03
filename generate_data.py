"""
generate_data.py
-----------------
Generates a SYNTHETIC credit card transaction dataset that mimics the
structure and class imbalance of the well-known Kaggle "Credit Card Fraud
Detection" dataset (28 anonymized PCA features V1-V28, Time, Amount, Class),
without needing to download anything.

Why synthetic instead of the real Kaggle file?
- No API key / download step required -> works anywhere, including CI.
- You still get to practice the exact same imbalanced-classification workflow.
- If you want the REAL dataset for your portfolio, see the README section
  "Using the real Kaggle dataset instead" - it's a 5-minute swap.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

RANDOM_STATE = 42
N_SAMPLES = 50_000
FRAUD_RATE = 0.0017  # ~0.17%, matches the real dataset's imbalance


def generate_dataset(n_samples: int = N_SAMPLES, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_fraud = max(int(n_samples * fraud_rate), 20)
    n_legit = n_samples - n_fraud

    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=12,
        n_redundant=6,
        n_clusters_per_class=3,
        weights=[1 - fraud_rate, fraud_rate],
        flip_y=0.001,          # small label noise, like real-world data
        class_sep=1.2,
        random_state=RANDOM_STATE,
    )

    col_names = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(X, columns=col_names)

    rng = np.random.default_rng(RANDOM_STATE)

    # Simulate "Time" (seconds elapsed across a 2-day window)
    df["Time"] = np.sort(rng.uniform(0, 172_800, size=n_samples))

    # Simulate "Amount" - legit txns mostly small, fraud txns skew differently
    amounts = np.where(
        y == 1,
        rng.gamma(shape=2.0, scale=80, size=n_samples),   # fraud: fatter tail
        rng.gamma(shape=1.5, scale=35, size=n_samples),   # legit: smaller
    )
    df["Amount"] = np.round(amounts, 2)

    df["Class"] = y
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/creditcard.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path}")
    print(df["Class"].value_counts(normalize=True))
