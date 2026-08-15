"""Train the diabetes classifier and save it to disk.

Run this once before starting the app:

    python train_model.py

On Render this runs as part of the build command, so the pickle is always
created by the exact scikit-learn version that will later load it.
"""

import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Healthcare-Diabetes.csv")
MODEL_PATH = os.path.join(BASE_DIR, "diabetes_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"


def load_data():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)

    # This CSV is an expanded copy of the Pima dataset and repeats many patients.
    # Leaving the duplicates in lets identical rows land in both the train and
    # test split, which inflates the reported accuracy.
    before = len(df)
    df = df.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)
    print(f"Loaded {before} rows, {len(df)} remain after dropping duplicates.")

    return df


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling matters here: Insulin spans 0-846 while DiabetesPedigreeFunction
    # spans 0-2.4, and unscaled features are why the original model needed
    # max_iter=3000 to converge.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "train_accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "cv5_accuracy_mean": round(
            cross_val_score(model, X, y, cv=5, scoring="accuracy").mean(), 4
        ),
        "n_samples": int(len(df)),
        "n_features": len(FEATURES),
        "features": FEATURES,
    }

    print("\n--- Evaluation (held-out 20% test set) ---")
    for key in ("train_accuracy", "test_accuracy", "test_roc_auc", "cv5_accuracy_mean"):
        print(f"{key:>18}: {metrics[key]}")
    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\n" + classification_report(y_test, y_pred, target_names=["Not Diabetic", "Diabetic"]))

    # joblib is imported lazily so this module stays importable for tests.
    import joblib

    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
