# Lab 5 — Azure AutoML for Classification

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 2, Section 2 (Automated Machine Learning)
**Exam topics:** D2 — AutoML job types, primary metrics, featurization, early stopping, best model selection
**Estimated time:** 35 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Azure ML Python SDK v2 + CLI. Requires the workspace from Lab 1.

---

## Objectives

By the end of this lab, you'll be able to:

- Configure and submit an AutoML classification job using the Azure ML Python SDK v2.
- Understand the key AutoML settings: primary metric, exit criteria, featurization, blocked models.
- Retrieve the best run and its model from an AutoML experiment.
- Register the AutoML best model to the model registry.
- Know when AutoML is the right choice vs. manual hyperparameter tuning.

## Prerequisites

- Lab 1 completed — workspace `ws-ai300-dev` with `cpu-cluster`.
- Python 3.10+ with `azure-ai-ml` installed (`pip install azure-ai-ml`).
- The course repo's `labs/lab05/` directory.
- Azure CLI authenticated (`az account show` returns your subscription).

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Compute Cluster | `cpu-cluster` — AutoML uses this for all child runs |
| Dataset | Bank marketing dataset (CSV, binary classification — `y`: yes/no) |
| Experiment | `lab05-automl-classification` |
| Primary Metric | `accuracy` (maximized) |
| Timeout | 20 minutes — keeps lab within time budget |

## Scenario

A data science team is spending a week running sklearn pipeline experiments with different preprocessors and classifiers. You've been asked to prove that AutoML can find a better model in 20 minutes with zero ML code. The catch: you need to explain AutoML's output clearly enough that the team can reproduce it manually if needed.

## Steps

### Step 1 — Prepare the training data

Download the bank marketing dataset and upload it to Azure ML as a data asset:

```bash
# Download the dataset
curl -L "https://automlsamplenotebookdata.blob.core.windows.net/automl-sample-notebook-data/bankmarketing_train.csv" \
  -o labs/lab05/bankmarketing_train.csv
```

Register it as a data asset:

```bash
# Create a data asset YAML
cat > labs/lab05/data.yml << 'EOF'
$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json
name: bank-marketing-train
version: 1
description: Bank marketing binary classification dataset
type: uri_file
path: labs/lab05/bankmarketing_train.csv
EOF

az ml data create \
  --file labs/lab05/data.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

### Step 2 — Configure the AutoML job (Python SDK)

Create `labs/lab05/automl_job.py`:

```python
# automl_job.py — configure and submit an AutoML classification job
from azure.ai.ml import MLClient
from azure.ai.ml import automl
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential
import os

# Connect to the workspace
ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
    resource_group_name="rg-ai300-dev",
    workspace_name="ws-ai300-dev"
)

# Reference the data asset uploaded in Step 1
training_data = ml_client.data.get("bank-marketing-train", version="1")

# Configure the AutoML classification job
automl_job = automl.classification(
    compute="cpu-cluster",
    experiment_name="lab05-automl-classification",
    training_data=training_data,
    target_column_name="y",                # binary classification target: yes/no
    primary_metric="accuracy",             # metric to maximize
    featurization="auto",                  # auto-detect and apply feature transforms
    n_cross_validations=3,                 # 3-fold CV for model evaluation
)

# Set limits to keep the lab within time and cost budgets
automl_job.set_limits(
    timeout_minutes=20,                    # overall job timeout
    trial_timeout_minutes=5,              # per-algorithm timeout
    max_trials=10,                         # try at most 10 algorithm + hyperparameter combos
    max_concurrent_trials=2,              # run 2 trials in parallel (needs 2 cluster nodes)
    enable_early_termination=True,         # stop if no improvement in last 10 trials
)

# Optionally block specific models to exclude
# (comment out to let AutoML explore everything)
automl_job.set_training(
    blocked_training_algorithms=["XGBoostClassifier"],  # block XGBoost to keep example focused
    enable_stack_ensemble=True,           # allow ensemble of top models
    enable_vote_ensemble=True,            # allow voting ensemble
)

# Submit the job
submitted_job = ml_client.jobs.create_or_update(automl_job)
print(f"AutoML job submitted: {submitted_job.name}")
print(f"Studio URL: {submitted_job.studio_url}")
```

Set your environment variable and run:

```bash
export AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
python labs/lab05/automl_job.py
```

Copy the printed Studio URL and open it in your browser.

### Step 3 — Monitor the AutoML run in Studio

In the Studio URL from Step 2, you're now viewing the AutoML parent job. Click **Child jobs** to see each algorithm trial as it runs:

- Each child job represents one algorithm + hyperparameter combination.
- The primary metric (accuracy) is plotted in real time — you'll see improvement over the first 5–8 trials.
- AutoML automatically handles: missing value imputation, categorical encoding, scaling, and feature selection.

Watch for these algorithm names in the child runs:
- `LightGBMClassifier` — often the top performer on tabular data
- `RandomForest` — strong baseline, interpretable
- `LogisticRegression` — fast, good with scaled data
- `VotingEnsemble` — final ensemble of top N models, usually wins

> **Exam key:** AutoML's ensemble step runs last. `VotingEnsemble` and `StackEnsemble` typically rank first or second. The exam may ask why you'd accept a weaker single model over the ensemble — usually for interpretability, latency, or deployment cost reasons.

### Step 4 — Retrieve the best model

After the job completes (~20 minutes), retrieve the best run and its model:

```python
# retrieve_best_model.py — get the best child run and register the model
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
import os

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
    resource_group_name="rg-ai300-dev",
    workspace_name="ws-ai300-dev"
)

# Get the parent job by name (from the output of automl_job.py)
parent_job_name = input("Enter the AutoML parent job name: ")
parent_job = ml_client.jobs.get(parent_job_name)

# List all child jobs sorted by primary metric
child_jobs = ml_client.jobs.list(parent_job_name=parent_job_name)
best_child = max(
    child_jobs,
    key=lambda j: j.outputs.get("accuracy", 0) if j.status == "Completed" else 0
)
print(f"Best child job: {best_child.name}")
print(f"Best algorithm: {best_child.display_name}")
```

Or simply use the Studio UI: in the child jobs list, sort by the primary metric column descending. The top job is your best model.

### Step 5 — Register the best model

In Studio: navigate to the best child job → **Outputs + logs** → click **Register model**. Set:
- Name: `bank-marketing-automl`
- Version: 1
- Description: `AutoML best model — VotingEnsemble, accuracy > 91%`

Or via CLI (replace `<BEST_JOB_NAME>` with the child job's name):

```bash
az ml model create \
  --name bank-marketing-automl \
  --version 1 \
  --path azureml://jobs/<BEST_JOB_NAME>/outputs/artifacts/outputs/model.pkl \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

### Step 6 — Review the featurization report

In Studio, click the best child job → **Explanations** (if available for the winning algorithm) or **Featurization summary**. AutoML logs what it did to your data:

- Which columns it detected as numeric vs. categorical vs. datetime
- Imputation strategies (mean, mode, or fill) applied to each column
- Whether it detected and flagged high-cardinality categorical columns
- Any columns it dropped due to high correlation or low variance

> **Why this matters for the exam:** The `featurization="auto"` setting handles all data preprocessing. The alternative is `featurization="off"` — use this when you've already pre-processed your data and don't want AutoML to undo your transformations.

## Verification

```bash
# Confirm the AutoML parent job completed
az ml job show \
  --name <PARENT_JOB_NAME> \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "{status:status,experimentName:experiment_name}" \
  -o table
# Expected: Completed

# Confirm the registered model exists
az ml model show \
  --name bank-marketing-automl \
  --version 1 \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "{name:name,version:version}" \
  -o table
# Expected: bank-marketing-automl, version 1
```

In Studio: the `lab05-automl-classification` experiment shows the parent job with 10+ child jobs. The best child has `accuracy > 0.91`. The model `bank-marketing-automl:1` appears in the Models registry.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `DefaultAzureCredential` fails | Not logged in to Azure CLI | Run `az login` first |
| AutoML fails: `DataException` | CSV not found or has encoding issues | Re-download the CSV; check that it has a header row and the `y` column exists |
| All child jobs fail immediately | Environment mismatch | AutoML uses its own curated environments — don't specify `environment:` in AutoML jobs |
| Timeout reached with only 2–3 trials | Cluster scaling slowly | Increase `max_concurrent_trials=2` requires 2 cluster nodes — ensure min/max allows it |
| `VotingEnsemble` not appearing | Ensemble disabled | Confirm `enable_vote_ensemble=True` in `set_training()` — it's the default unless explicitly disabled |

## Exam Tie-In & Key Takeaways

- **AutoML job types:** `classification`, `regression`, and `time-series-forecasting`. Each has task-specific primary metrics — for classification: `accuracy`, `AUC_weighted`, `norm_macro_recall`, `average_precision_score_weighted`.
- **Primary metric drives child job ranking.** AutoML stops trials early if the primary metric hasn't improved in the last `max_trials * 0.25` trials when `enable_early_termination=True`.
- **`featurization="auto"` vs. `"off"`:** `auto` preprocesses your data automatically. Use `"off"` when you've built a custom feature pipeline and don't want AutoML to add additional transforms.
- **AutoML ensemble models usually win,** but they're harder to deploy (larger, slower inference) and less interpretable. The exam tests the trade-offs: accuracy vs. latency, interpretability, and deployment cost.
- **AutoML is part of D2** — the exam doesn't test AutoML configuration parameters deeply, but it tests when AutoML is appropriate (large hyperparameter search space, time-constrained exploration, non-expert teams) vs. inappropriate (strict model interpretability requirements, very small datasets, novel custom architectures).

**What's next:** Lab 6 covers hyperparameter sweeps — the manual equivalent of AutoML for when you need precise control over the search space.
