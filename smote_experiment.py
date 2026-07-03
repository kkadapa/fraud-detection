"""
smote_experiment.py
--------------------
Interview talking point: "class_weight vs. resampling (SMOTE)".

This script trains the SAME RandomForest two ways and compares them:
  A) class_weight="balanced_subsample" (no resampling — used in train.py)
  B) SMOTE oversampling applied to the TRAINING split only, then a plain
     RandomForest

Why "training split only"? Because applying SMOTE before the train/test
split leaks synthetic points derived from test-set neighbors into training,
which inflates your metrics. Always split first, then resample.

Run: python src/smote_experiment.py
"""

import warnings

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def main():
    df = pd.read_csv("data/creditcard.csv")
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # --- A) class_weight, no resampling ---
    clf_weighted = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
    )
    clf_weighted.fit(X_train, y_train)
    proba_weighted = clf_weighted.predict_proba(X_test)[:, 1]

    # --- B) SMOTE on training data only, then plain RF ---
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    clf_smote = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    clf_smote.fit(X_res, y_res)
    proba_smote = clf_smote.predict_proba(X_test)[:, 1]

    print("Original training class balance:", y_train.value_counts().to_dict())
    print("After SMOTE:", pd.Series(y_res).value_counts().to_dict())

    print("\n--- class_weight='balanced_subsample' ---")
    print("PR-AUC:", round(average_precision_score(y_test, proba_weighted), 4))
    print(classification_report(y_test, clf_weighted.predict(X_test), digits=4))

    print("\n--- SMOTE + plain RandomForest ---")
    print("PR-AUC:", round(average_precision_score(y_test, proba_smote), 4))
    print(classification_report(y_test, clf_smote.predict(X_test), digits=4))


if __name__ == "__main__":
    main()
