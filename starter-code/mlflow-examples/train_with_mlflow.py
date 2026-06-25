"""
Lab 03 Starter: MLflow Training Pipeline
AI-300 Exam Domain 2 — D2.1 Configure experiment tracking with MLflow

This script demonstrates:
- mlflow.autolog()           (auto-captures params, metrics, model)
- mlflow.log_metric()        (custom metrics)
- mlflow.log_param()         (custom parameters)
- mlflow.log_artifact()      (save output files)
- mlflow.pyfunc              (custom model wrapper)

Run locally:
    pip install azure-ai-ml mlflow scikit-learn pandas
    python train_with_mlflow.py

Run as Azure ML job (see job.yaml):
    az ml job create --file job.yaml
"""

import argparse
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.datasets import load_iris

# ── Args (passed by Azure ML job) ────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--max_depth",    type=int, default=5)
parser.add_argument("--data_path",    type=str, default=None)
args = parser.parse_args()

# ── Enable autolog (D2.1 exam topic) ─────────────────────────────────────────
# mlflow.autolog() captures: params, metrics, model artifact, environment
# No explicit mlflow.log_* calls needed for sklearn estimators
mlflow.autolog()

# ── Load data ─────────────────────────────────────────────────────────────────
if args.data_path:
    df = pd.read_csv(args.data_path)
    X = df.drop("target", axis=1)
    y = df["target"]
else:
    data = load_iris(as_frame=True)
    X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Train ─────────────────────────────────────────────────────────────────────
with mlflow.start_run():
    # Log custom params (in addition to what autolog captures)
    mlflow.log_param("dataset_size", len(X_train))

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Log custom metrics (autolog logs train metrics; add eval metrics here)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    mlflow.log_metric("test_accuracy", acc)
    print(f"Test accuracy: {acc:.4f}")

    # Log a custom artifact
    import json
    feature_importance = dict(zip(X.columns, model.feature_importances_.tolist()))
    with open("feature_importance.json", "w") as f:
        json.dump(feature_importance, f, indent=2)
    mlflow.log_artifact("feature_importance.json")

    print("Run complete. Check MLflow UI or Azure ML Studio for results.")
