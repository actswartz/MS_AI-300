# Lab 7 — Build an Azure ML Pipeline

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 2, Section 4 (ML Pipelines and Workflow Orchestration)
**Exam topics:** D2 — pipeline components, component inputs/outputs, pipeline YAML, data lineage, reuse cached steps
**Estimated time:** 45 minutes
**Difficulty:** Intermediate–Advanced
**Lab type:** Hands-on — component YAML + pipeline Python SDK. Requires Lab 1 workspace.

---

## Objectives

By the end of this lab, you'll be able to:

- Define reusable pipeline components with explicit input/output specifications.
- Wire components together into a two-step pipeline: data prep → model training.
- Submit a pipeline job and inspect per-step outputs and lineage in Studio.
- Demonstrate step caching — run the pipeline twice and observe the second run reusing the first step's output.
- Register the pipeline as a reusable asset.

## Prerequisites

- Lab 1 completed — `ws-ai300-dev`, `cpu-cluster`, and `ai300-training-env:1`.
- Python 3.10+ with `azure-ai-ml` installed.
- The course repo's `labs/lab07/` directory.

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Compute | `cpu-cluster` — used for both pipeline steps |
| Environment | `ai300-training-env:1` — shared across both components |
| Experiment | `lab07-pipeline-demo` |
| Pipeline | Two components: `data-prep` → `train-classifier` |

## Scenario

Your team's training workflow has three manual steps: download and clean the data, extract features, then train. Every time someone touches the preprocessing code, they re-run all three steps even when the data hasn't changed. Azure ML pipelines solve this with component caching: if a component's inputs and code haven't changed, the output is reused from the last run. You'll build a two-step pipeline that demonstrates this.

## Steps

### Step 1 — Create the data prep component

A component is a reusable unit of work with declared inputs, outputs, and a command. Think of it as a typed, versioned function.

Create `labs/lab07/components/data_prep/data_prep.py`:

```python
# data_prep.py — downloads and splits the iris dataset, outputs train/test CSVs
import argparse
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import os

parser = argparse.ArgumentParser()
parser.add_argument("--test_size", type=float, default=0.2)
parser.add_argument("--train_data", type=str, help="output path for train CSV")
parser.add_argument("--test_data", type=str, help="output path for test CSV")
args = parser.parse_args()

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target

train_df, test_df = train_test_split(df, test_size=args.test_size, random_state=42)

os.makedirs(args.train_data, exist_ok=True)
os.makedirs(args.test_data, exist_ok=True)

train_df.to_csv(os.path.join(args.train_data, "train.csv"), index=False)
test_df.to_csv(os.path.join(args.test_data, "test.csv"), index=False)

print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")
```

Create `labs/lab07/components/data_prep/component.yml` — this is the component specification:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandComponent.schema.json
name: data_prep_iris
version: 1
display_name: "Data Prep: Iris"
description: Splits the iris dataset into train and test CSV files
type: command
inputs:
  test_size:
    type: number
    default: 0.2
    description: Fraction of data reserved for testing (0.0–1.0)
outputs:
  train_data:
    type: uri_folder
    description: Training CSV output directory
  test_data:
    type: uri_folder
    description: Test CSV output directory
code: .
command: >-
  python data_prep.py
  --test_size ${{inputs.test_size}}
  --train_data ${{outputs.train_data}}
  --test_data ${{outputs.test_data}}
environment: azureml:ai300-training-env:1
```

### Step 2 — Create the training component

Create `labs/lab07/components/train_classifier/train_classifier.py`:

```python
# train_classifier.py — trains RandomForest on the prep'd data, outputs model dir
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

parser = argparse.ArgumentParser()
parser.add_argument("--train_data", type=str, help="path to train CSV directory")
parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--model_output", type=str, help="output path for saved model")
args = parser.parse_args()

# Load the train data output from the data_prep component
train_df = pd.read_csv(os.path.join(args.train_data, "train.csv"))
X_train = train_df.drop("target", axis=1)
y_train = train_df["target"]

with mlflow.start_run():
    mlflow.log_param("n_estimators", args.n_estimators)
    model = RandomForestClassifier(n_estimators=args.n_estimators, random_state=42)
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    mlflow.log_metric("train_accuracy", train_acc)
    mlflow.sklearn.log_model(model, artifact_path="model",
                              registered_model_name="iris-pipeline-model")
    print(f"Train accuracy: {train_acc:.4f}")

os.makedirs(args.model_output, exist_ok=True)
import joblib
joblib.dump(model, os.path.join(args.model_output, "model.pkl"))
```

Create `labs/lab07/components/train_classifier/component.yml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandComponent.schema.json
name: train_classifier_iris
version: 1
display_name: "Train: RandomForest Classifier"
description: Trains a RandomForest classifier on the prep'd iris training data
type: command
inputs:
  train_data:
    type: uri_folder
    description: Training data from the data_prep component
  n_estimators:
    type: integer
    default: 100
outputs:
  model_output:
    type: uri_folder
    description: Directory containing the saved model artifact
code: .
command: >-
  python train_classifier.py
  --train_data ${{inputs.train_data}}
  --n_estimators ${{inputs.n_estimators}}
  --model_output ${{outputs.model_output}}
environment: azureml:ai300-training-env:1
```

### Step 3 — Register the components

```bash
# Register the data prep component
az ml component create \
  --file labs/lab07/components/data_prep/component.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev

# Register the training component
az ml component create \
  --file labs/lab07/components/train_classifier/component.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

Verify in Studio: **Components** section should show `data_prep_iris:1` and `train_classifier_iris:1`.

### Step 4 — Build and submit the pipeline

Create `labs/lab07/pipeline.py`:

```python
# pipeline.py — wire the two components into a pipeline and submit
from azure.ai.ml import MLClient, load_component
from azure.ai.ml.dsl import pipeline
from azure.identity import DefaultAzureCredential
import os

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
    resource_group_name="rg-ai300-dev",
    workspace_name="ws-ai300-dev"
)

# Load components from the registry
data_prep = ml_client.components.get("data_prep_iris", version="1")
train_classifier = ml_client.components.get("train_classifier_iris", version="1")

# Define the pipeline using the @pipeline decorator
@pipeline(
    compute="cpu-cluster",
    experiment_name="lab07-pipeline-demo",
    description="Two-step iris pipeline: data prep → training"
)
def iris_pipeline(test_size: float = 0.2, n_estimators: int = 100):
    # Step 1: data prep
    prep_step = data_prep(test_size=test_size)

    # Step 2: train (takes the output of prep_step as input)
    train_step = train_classifier(
        train_data=prep_step.outputs.train_data,
        n_estimators=n_estimators
    )

    return {"model_output": train_step.outputs.model_output}

# Instantiate and submit
pipeline_job = iris_pipeline(test_size=0.2, n_estimators=150)
pipeline_job.settings.default_compute = "cpu-cluster"

submitted = ml_client.jobs.create_or_update(pipeline_job)
print(f"Pipeline job: {submitted.name}")
print(f"Studio: {submitted.studio_url}")
```

```bash
export AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
python labs/lab07/pipeline.py
```

### Step 5 — Inspect the pipeline graph in Studio

Open the Studio URL. In the pipeline job view, you'll see:
- A graph with two nodes: `data_prep_iris` and `train_classifier_iris`, connected by an arrow (the `train_data` output feeding the `train_data` input).
- Click each node to see its inputs, outputs, logs, and metrics independently.
- The **Data lineage** tab shows the full data flow from source → train data → model output.

> **Exam key:** The pipeline graph in Studio is an interactive DAG. AML resolves dependencies and runs steps in topological order. Steps with no dependencies run in parallel — here, both steps are sequential because step 2 depends on step 1's output.

### Step 6 — Demonstrate step caching

Submit the same pipeline again without changing code:

```bash
python labs/lab07/pipeline.py  # second submission
```

In the second pipeline run's Studio view, you'll see:
- The `data_prep_iris` step shows status **CacheHit** (completed instantly)
- The `train_classifier_iris` step runs normally (it depends on the cached output, but runs fresh)

Step caching fires when: the component version, code, inputs, and environment are all identical to a previous run. This is a major production MLOps benefit — expensive preprocessing steps don't re-run when only the training code changes.

To disable caching for a specific step (force recompute):
```python
prep_step.set_resources(instance_count=1)
prep_step.settings.cache = False   # disable cache for this step
```

## Verification

```bash
# List pipeline jobs
az ml job list \
  -g rg-ai300-dev \
  -w ws-ai300-dev \
  --query "[?experimentName=='lab07-pipeline-demo'].{name:name,status:status}" \
  -o table
# Expected: two rows, both Completed

# Verify model registered
az ml model show \
  -n iris-pipeline-model \
  --version 1 \
  -g rg-ai300-dev \
  -w ws-ai300-dev \
  --query "provisioningState" -o tsv
# Expected: Succeeded
```

In Studio: the second pipeline run shows `data_prep_iris` node with status **CacheHit** and the `train_classifier_iris` node with status **Completed**.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Component not found error | Component not registered before pipeline submit | Run `az ml component create` for both components first |
| `train_data` path missing in training script | `uri_folder` output not passed correctly | Ensure the pipeline wires `prep_step.outputs.train_data` to `train_step.inputs.train_data` |
| CacheHit not appearing on second run | Component code or inputs differ | Check that both runs use the same `test_size` and `n_estimators` values |
| Pipeline graph shows disconnected nodes | Output-input wiring broken | Verify the `@pipeline` function passes `prep_step.outputs.train_data` to `train_classifier()` |
| Second step fails: `FileNotFoundError` | First step's output not materialized | Check first step logs — if it failed silently, the output directory is empty |

## Exam Tie-In & Key Takeaways

- **Components are typed, versioned building blocks.** They declare inputs (type, default, description) and outputs (type) explicitly. This enables type checking, lineage tracking, and reuse across pipelines.
- **`uri_folder` is the standard output type** for steps that produce a directory of files (CSVs, model artifacts, preprocessed data). Use `uri_file` for single-file outputs.
- **Step caching is automatic** when inputs, code, environment, and component version are unchanged. It's the MLOps equivalent of build caching in CI/CD — expensive steps don't re-run without reason.
- **Data lineage flows through the pipeline graph.** AML tracks which data produced which model, which pipeline version ran, and which compute executed each step — all accessible from the job's lineage view.
- **The `@pipeline` decorator with `dsl` module** is the SDK pattern for Python-first pipeline definition. The alternative is a YAML pipeline definition file (`pipeline.yml`) — both produce the same pipeline job.

**What's next:** Lab 8 packages the trained model into an MLflow format and registers it with full metadata — the precursor to deployment.
