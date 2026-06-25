# Lab 4 — Experiment Tracking with MLflow

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 2, Section 1 (Experiment Tracking and Reproducibility)
**Exam topics:** D2 — MLflow tracking, experiments, runs, metrics, parameters, artifacts, model logging
**Estimated time:** 40 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Python script + Azure ML CLI. Requires the workspace from Lab 1.

---

## Objectives

By the end of this lab, you'll be able to:

- Log parameters, metrics, and artifacts to an MLflow run in Azure ML.
- Use `mlflow.autolog()` for automatic metric capture vs. manual `mlflow.log_metric()`.
- Compare runs in Azure ML Studio's experiment view.
- Register a model from a run using the MLflow Model Registry.
- Understand the relationship between MLflow experiments and AML jobs.

## Prerequisites

- Lab 1 completed — workspace `ws-ai300-dev` with `cpu-cluster` and `ai300-training-env:1`.
- The course repo's `labs/lab04/` directory.
- Python with `azure-ai-ml` and `mlflow` installed locally (for the notebook portion).

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Compute Cluster | `cpu-cluster` — where training jobs run |
| Environment | `ai300-training-env:1` — Python 3.10 + sklearn + mlflow |
| Experiment | `lab04-mlflow-demo` — all runs from this lab appear here |
| Registered Model | `iris-classifier` — created at end of lab |

## Scenario

Your team is running multiple experiments on the iris classification problem — different estimators, different hyperparameters. Right now, results are in a shared Google Sheet that someone manually updates after each run. You've been asked to move everything into Azure ML's MLflow tracking so the team can compare runs, reproduce any result from a run ID, and register the best model with a single click.

## Steps

### Step 1 — Understand MLflow concepts in Azure ML

Before writing code, understand the hierarchy:

```
AML Workspace
└── Experiment (logical grouping of related runs)
    └── Run (a single training execution)
        ├── Parameters (hyperparameters — logged once at start)
        ├── Metrics (numeric values — can be logged at each step)
        ├── Tags (string metadata — environment, author, git SHA)
        └── Artifacts (files — model, plots, confusion matrix, data samples)
```

Azure ML uses MLflow as its native tracking protocol. When you submit an `az ml job create`, Azure ML automatically creates an MLflow run and maps the job's metadata to it. You don't need a separate MLflow tracking server — the workspace IS the tracking server.

> **Exam key:** Azure ML's MLflow tracking URI format is `azureml://subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.MachineLearningServices/workspaces/<ws>`. The `mlflow.set_tracking_uri()` call inside a training job is handled automatically — you only need to call it when running locally.

### Step 2 — Write the training script with MLflow logging

Create `labs/lab04/train_mlflow.py`:

```python
# train_mlflow.py — demonstrates explicit MLflow logging in Azure ML
import mlflow
import mlflow.sklearn
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimator", type=str, default="random_forest",
                        choices=["random_forest", "gradient_boosting"])
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    return parser.parse_args()

def main():
    args = parse_args()

    # Azure ML sets the tracking URI automatically when running as a job.
    # mlflow.set_tracking_uri() is not needed inside AML jobs.

    with mlflow.start_run():
        # --- Log parameters ---
        mlflow.log_param("estimator", args.estimator)
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        if args.estimator == "gradient_boosting":
            mlflow.log_param("learning_rate", args.learning_rate)

        # Tag the run for filtering later
        mlflow.set_tag("author", "lab04")
        mlflow.set_tag("dataset", "iris")

        # --- Load data ---
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )

        # --- Train model ---
        if args.estimator == "random_forest":
            model = RandomForestClassifier(
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                random_state=42
            )
        else:
            model = GradientBoostingClassifier(
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                learning_rate=args.learning_rate,
                random_state=42
            )

        model.fit(X_train, y_train)

        # --- Log cross-validation metrics (per fold) ---
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        for fold_idx, score in enumerate(cv_scores):
            mlflow.log_metric("cv_accuracy", score, step=fold_idx)
        mlflow.log_metric("cv_accuracy_mean", cv_scores.mean())
        mlflow.log_metric("cv_accuracy_std", cv_scores.std())

        # --- Log test metrics ---
        y_pred = model.predict(X_test)
        mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred, average="weighted"))
        mlflow.log_metric("test_recall", recall_score(y_test, y_pred, average="weighted"))
        mlflow.log_metric("test_f1", f1_score(y_test, y_pred, average="weighted"))

        # --- Log confusion matrix as artifact ---
        fig, ax = plt.subplots(figsize=(6, 5))
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=iris.target_names)
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f"Confusion Matrix — {args.estimator}")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        mlflow.log_artifact("confusion_matrix.png")

        # --- Log the model ---
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name="iris-classifier"
        )

        print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")

if __name__ == "__main__":
    main()
```

### Step 3 — Write the job YAML to submit multiple runs

Create `labs/lab04/job_rf.yml` (Random Forest run):

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
display_name: lab04-random-forest
experiment_name: lab04-mlflow-demo
code: labs/lab04
command: python train_mlflow.py --estimator random_forest --n_estimators 100 --max_depth 5
environment: azureml:ai300-training-env:1
compute: azureml:cpu-cluster
```

Create `labs/lab04/job_gb.yml` (Gradient Boosting run):

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
display_name: lab04-gradient-boosting
experiment_name: lab04-mlflow-demo
code: labs/lab04
command: python train_mlflow.py --estimator gradient_boosting --n_estimators 150 --max_depth 4 --learning_rate 0.05
environment: azureml:ai300-training-env:1
compute: azureml:cpu-cluster
```

### Step 4 — Submit both runs

```bash
# Submit Random Forest run
az ml job create \
  --file labs/lab04/job_rf.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --stream

# Submit Gradient Boosting run
az ml job create \
  --file labs/lab04/job_gb.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --stream
```

Both jobs take 4–8 minutes each. The `--stream` flag tails the logs in the terminal so you can watch training progress.

### Step 5 — Compare runs in Studio

Navigate to **Azure ML Studio → Jobs → Experiments → lab04-mlflow-demo**.

Click **Compare** after selecting both runs. The comparison view shows:
- Parameters side-by-side: `estimator`, `n_estimators`, `max_depth`, `learning_rate`
- Metrics side-by-side: `test_accuracy`, `test_f1`, `cv_accuracy_mean`
- The cv_accuracy metric chart (logged per step) shows accuracy per CV fold

Click on either run and navigate to **Outputs + logs → Artifacts**. You'll see:
- `confusion_matrix.png` — the uploaded artifact
- `model/` — the MLflow model directory, including `MLmodel` metadata file, `conda.yaml`, and the pickled model

> **Exam key:** The `MLmodel` file in the artifact directory is what makes an artifact an "MLflow model" vs. just a file. It contains the model's flavor (sklearn, pytorch, etc.) and its input/output schema when provided.

### Step 6 — Register the model from a run

MLflow's `registered_model_name` in Step 2 automatically registers the model after each run. Check the registry:

```bash
az ml model list \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --name iris-classifier \
  -o table
```

You should see two versions — one from the Random Forest run, one from the Gradient Boosting run. The model registry tracks which run produced each version.

In Studio: navigate to **Models → iris-classifier**. Click on version 1 to see its lineage — the run that produced it, the metrics at registration time, and the artifact path. This lineage is the foundation of model reproducibility.

### Step 7 — Explore autolog vs. manual logging

The `mlflow.autolog()` call from Lab 2's `train.py` is simpler but less controlled. Try adding it to this script as a comparison:

```python
# Alternative: use autolog (add before model.fit())
# mlflow.sklearn.autolog()

# autolog() captures:
# - All sklearn model parameters
# - Training duration
# - Default metrics (accuracy, precision, recall for classifiers)
# - The trained model artifact
# autolog() does NOT capture:
# - Custom plots (confusion_matrix.png)
# - Custom metrics (cv_accuracy per fold)
# - Custom tags
```

The exam tests when to use autolog (rapid prototyping, standard sklearn metrics) vs. manual logging (custom metrics, per-step values, custom artifacts).

## Verification

```bash
# List all jobs in the lab04-mlflow-demo experiment
az ml job list \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "[?experimentName=='lab04-mlflow-demo'].{name:name,status:status,displayName:display_name}" \
  -o table
# Expected: two rows, both Completed

# Check model registry has versions
az ml model list \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --name iris-classifier \
  --query "[].{version:version,runId:jobName}" \
  -o table
# Expected: two versions with different job names
```

In Studio: **Jobs → lab04-mlflow-demo → Compare** shows both runs with all metrics populated.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Job fails: `ModuleNotFoundError: No module named 'mlflow'` | Environment build issue | Check environment status: `az ml environment show -n ai300-training-env --version 1 -w ws-ai300-dev -g rg-ai300-dev --query provisioningState` |
| Metrics not appearing in Studio | Script error before log_metric calls | Check job logs in Studio → Jobs → [job name] → Outputs + logs → user_logs/std_log.txt |
| `registered_model_name` model not appearing | Model registration failed silently | Check that the `artifact_path="model"` directory was created; run `az ml model list -w ws-ai300-dev -g rg-ai300-dev` |
| `confusion_matrix.png` not in artifacts | `plt.savefig()` path wrong | The file is saved to the current working directory; `mlflow.log_artifact()` looks there by default |
| Runs appear in wrong experiment | `experiment_name` in job YAML doesn't match | Check `experiment_name` in both job YAMLs — they must match exactly |

## Exam Tie-In & Key Takeaways

- **MLflow is Azure ML's native tracking protocol.** Every AML job creates an MLflow run. The tracking URI is automatically configured inside jobs — you only call `mlflow.set_tracking_uri()` for local scripts.
- **Parameters are logged once; metrics can be logged per step.** The `step` argument in `mlflow.log_metric()` enables time-series visualization — essential for training loss curves and CV fold accuracy.
- **`mlflow.sklearn.log_model()` with `registered_model_name` registers in one call.** This is the idiomatic pattern — don't register models separately unless you need to select among multiple artifacts from the same run.
- **Model lineage = run → artifact → registered model version.** Azure ML preserves this chain. Given a model version, you can always trace back to the exact code, data, and environment that produced it.
- **autolog() vs. manual logging trade-off:** autolog is quick and covers common cases; manual logging is required for custom metrics, per-step values, and artifacts the framework doesn't know about.

**What's next:** Lab 5 uses AutoML to automatically search algorithm and hyperparameter space — hands-off model selection at scale.
