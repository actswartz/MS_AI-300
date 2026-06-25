# Lab 8 — Package and Register a Model with MLflow

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 3, Section 1 (Model Packaging and Registry)
**Exam topics:** D3 — MLflow model flavors, model signature, conda.yaml, model registry stages, model lineage
**Estimated time:** 35 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Python SDK + MLflow API. Requires a trained model from Lab 4 or Lab 7.

---

## Objectives

By the end of this lab, you'll be able to:

- Package a trained sklearn model with an explicit MLflow signature (input/output schema).
- Include a custom `conda.yaml` with pinned dependency versions.
- Register the model to the Azure ML model registry with tags and metadata.
- Retrieve a model from the registry and load it for local inference.
- Understand model versioning and how registry entries link back to training runs.

## Prerequisites

- Lab 1 completed — `ws-ai300-dev`.
- Lab 4 or Lab 7 completed — a trained sklearn model to register. This lab can also work with a fresh model trained locally.
- Python 3.10+ with `azure-ai-ml`, `mlflow`, and `scikit-learn` installed.

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Registered Model | `iris-packaged` — registered with full signature and conda.yaml |
| Model versions | Two versions: one without signature (baseline), one with signature (best practice) |

## Scenario

Your team is trying to deploy the iris model from Lab 4 but the deployment keeps failing with type errors — the model expected `float64` inputs but the web API is sending `float32`. The root cause: the model was registered without a signature, so the serving container doesn't know the expected input schema. In this lab you'll register the model the right way — with an explicit MLflow signature — so inference servers can validate input types before the model ever runs.

## Steps

### Step 1 — Understand MLflow model packaging

An MLflow model is a directory with a standard structure:

```
model/
├── MLmodel            # flavor metadata: sklearn flavor, conda path, signature
├── conda.yaml         # Python environment for serving (pinned dependencies)
├── requirements.txt   # pip-pinned dependencies (alternative to conda)
├── model.pkl          # the serialized sklearn model (for sklearn flavor)
└── python_env.yaml    # system-level Python version
```

The `MLmodel` file is what Azure ML reads to know how to serve the model. It specifies:
- **Flavors**: which ML library the model was saved with (`sklearn`, `pytorch`, `pyfunc`)
- **Signature**: input schema (column names + types) and output schema
- **loader_module**: the code that loads the model for inference

Without a signature, the serving container accepts any input. With a signature, it validates types and column names before forwarding to the model — reducing silent inference errors.

### Step 2 — Train a model and log it WITHOUT a signature (baseline)

Create `labs/lab08/train_no_sig.py`:

```python
# train_no_sig.py — register without signature to show the limitation
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

with mlflow.start_run(run_name="no-signature"):
    # Log without signature — no input/output schema
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name="iris-packaged"   # version 1 will be created
    )
    print("Logged WITHOUT signature — version 1")
```

### Step 3 — Train and log WITH an explicit signature (best practice)

Create `labs/lab08/train_with_sig.py`:

```python
# train_with_sig.py — register WITH full MLflow signature
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature, ModelSignature
from mlflow.types.schema import Schema, ColSpec
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

iris = load_iris()
feature_names = [name.replace(" ", "_") for name in iris.feature_names]
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)
X_train_df = pd.DataFrame(X_train, columns=feature_names)
X_test_df  = pd.DataFrame(X_test,  columns=feature_names)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_df, y_train)

y_pred = model.predict(X_test_df)

# Option A — infer signature automatically from sample input/output
signature = infer_signature(X_train_df, y_pred)

# Option B — define schema explicitly (more precise, required for custom types)
# input_schema = Schema([
#     ColSpec("double", "sepal_length_(cm)"),
#     ColSpec("double", "sepal_width_(cm)"),
#     ColSpec("double", "petal_length_(cm)"),
#     ColSpec("double", "petal_width_(cm)"),
# ])
# output_schema = Schema([ColSpec("long")])  # class label (integer)
# signature = ModelSignature(inputs=input_schema, outputs=output_schema)

# Custom conda.yaml with pinned versions
conda_env = {
    "channels": ["conda-forge", "defaults"],
    "dependencies": [
        "python=3.10.0",
        "pip",
        {
            "pip": [
                "mlflow==2.9.2",
                "scikit-learn==1.3.2",
                "pandas==2.0.3",
                "numpy==1.24.4"
            ]
        }
    ],
    "name": "iris-serving-env"
}

# Input example for the serving UI (shows sample inputs in Studio)
input_example = X_test_df.head(3)

with mlflow.start_run(run_name="with-signature"):
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        conda_env=conda_env,
        input_example=input_example,
        registered_model_name="iris-packaged"   # version 2 will be created
    )
    print("Logged WITH signature — version 2")
    print(f"Signature: {signature}")
```

Submit both scripts as AML jobs or run locally with `mlflow.set_tracking_uri()` pointing to the workspace:

```bash
# Get the workspace MLflow tracking URI
TRACKING_URI=$(az ml workspace show \
  -n ws-ai300-dev -g rg-ai300-dev \
  --query mlFlowTrackingUri -o tsv)

export MLFLOW_TRACKING_URI=$TRACKING_URI

# Run both scripts
python labs/lab08/train_no_sig.py
python labs/lab08/train_with_sig.py
```

### Step 4 — Compare the two versions in Studio

Navigate to **Studio → Models → iris-packaged**.

- **Version 1** (no signature): the MLmodel file shows no `signature:` section. Input schema is `Any`.
- **Version 2** (with signature): the MLmodel file shows a `signature:` section with column names, types, and shape. The **Input example** tab shows the 3-row sample.

Click on version 2 → **Artifacts → model → MLmodel** to inspect the raw file. You'll see:

```yaml
# MLmodel (version 2) — excerpt
signature:
  inputs: '[{"name": "sepal_length_(cm)", "type": "double"}, ...]'
  outputs: '[{"type": "long"}]'
flavors:
  sklearn:
    pickled_model: model.pkl
    sklearn_version: 1.3.2
```

### Step 5 — Tag the production version

Tag version 2 as the production candidate:

```bash
az ml model update \
  --name iris-packaged \
  --version 2 \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --set tags.stage=production \
  --set tags.validated=true \
  --set description="Full signature, pinned conda env, validated on test set"
```

> **Exam note:** Azure ML doesn't have formal "Staging/Production/Archived" model stages like MLflow Registry does in other platforms. Instead, it uses tags to represent lifecycle state. The convention is `tags.stage=production` for the deployment-ready version.

### Step 6 — Load the model from the registry for local inference

```python
# load_and_infer.py — load the registered model and run a local prediction
import mlflow
import mlflow.sklearn
import pandas as pd
import os

TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]
mlflow.set_tracking_uri(TRACKING_URI)

# Load version 2 from the registry
model_uri = "models:/iris-packaged/2"
model = mlflow.sklearn.load_model(model_uri)

# Run inference with correctly typed input
sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=["sepal_length_(cm)", "sepal_width_(cm)",
             "petal_length_(cm)", "petal_width_(cm)"]
)
prediction = model.predict(sample)
print(f"Prediction: {prediction}")   # Expected: [0] (setosa)
```

```bash
python labs/lab08/load_and_infer.py
```

## Verification

```bash
# Both model versions exist
az ml model list \
  -n iris-packaged \
  -g rg-ai300-dev \
  -w ws-ai300-dev \
  --query "[].{version:version, tags:tags}" \
  -o table

# Version 2 has the production tag
az ml model show \
  -n iris-packaged --version 2 \
  -g rg-ai300-dev -w ws-ai300-dev \
  --query "tags"
# Expected: {"stage": "production", "validated": "true"}
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `MLFLOW_TRACKING_URI` auth fails | Azure CLI credentials expired | Run `az login` to refresh credentials |
| Version 2 shows no signature in Studio | `infer_signature()` returned None | Ensure `X_train_df` is a pandas DataFrame, not a numpy array |
| `load_model` fails: model not found | Model URI format wrong | Use `models:/iris-packaged/2` (not `azureml://`) for MLflow Registry lookups |
| `conda.yaml` ignored during serving | AML uses its own serving environment | conda.yaml is used by MLflow serving locally; AML deployments use a separate environment spec |

## Exam Tie-In & Key Takeaways

- **MLflow signatures define the model's I/O contract.** The exam may show an MLmodel file and ask what the `signature:` section enables — it enables input validation at inference time, preventing type mismatch errors.
- **`infer_signature()` is the fast path;** explicit `ModelSignature` with `ColSpec` gives full control. Both are acceptable — the exam tests that you know what a signature contains.
- **`conda.yaml` specifies the serving environment.** Pinning exact package versions ensures the serving environment matches the training environment — the reproducibility guarantee.
- **Model tags represent lifecycle stages** in Azure ML. The standard pattern is `tags.stage=production` for the deploy-ready version, `tags.stage=staging` for validation, `tags.stage=archived` for retired versions.
- **`models:/<name>/<version>` is the MLflow Registry URI format** for loading registered models. Know this format — it's tested in both the SDK usage and endpoint configuration contexts.

**What's next:** Lab 9 deploys this registered model to a managed online endpoint — the production serving path.
