"""Evaluate LightGBM on dataset/All.csv with and without duplicate rows.

Some rows of the dataset have identical features. With a plain random split,
the same row can land in both train and test, which inflates the scores.
This script measures the overlap, then removes duplicates before splitting.

Usage: python evaluate_no_leakage.py [path/to/All.csv]
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

SEEDS = (42, 0, 1)
OUTPUT = Path("outputs/All_no_leakage.json")


def evaluate(X, y, train, test):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        lgb.LGBMClassifier(random_state=42, verbose=-1),
    )
    model.fit(X[train], y[train])
    return model.predict(X[test])


def scores(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    false_positives = cm.sum(axis=0) - np.diag(cm)
    negatives = cm.sum() - cm.sum(axis=1)
    return {
        "test_rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "fpr_macro": round(float(np.mean(false_positives / negatives)), 4),
    }


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset/All.csv")
    df = pd.read_csv(path)
    label = df.columns[-1]
    features = df.drop(columns=[label]).replace([np.inf, -np.inf], np.nan)
    X, y = features.to_numpy(), LabelEncoder().fit_transform(df[label])
    row_hash = pd.util.hash_pandas_object(features, index=False).to_numpy()

    train, test = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
    )
    shared = np.isin(row_hash[test], row_hash[train])
    result = {
        "rows": len(df),
        "distinct_feature_rows": int(len(np.unique(row_hash))),
        "original_split": {
            "test_rows_also_in_train": int(shared.sum()),
            "share": round(float(shared.mean()), 4),
            **scores(y[test], evaluate(X, y, train, test)),
        },
        "deduplicated_split": {},
    }

    _, unique = np.unique(row_hash, return_index=True)
    for seed in SEEDS:
        train, test = train_test_split(
            unique, test_size=0.2, random_state=seed, stratify=y[unique]
        )
        assert not set(row_hash[train]) & set(row_hash[test])
        result["deduplicated_split"][f"seed_{seed}"] = scores(
            y[test], evaluate(X, y, train, test)
        )

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
