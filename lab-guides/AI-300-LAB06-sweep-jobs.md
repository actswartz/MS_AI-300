# Lab 6 — Hyperparameter Sweep with Azure ML

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 2, Section 3 (Hyperparameter Optimization)
**Exam topics:** D2 — sweep jobs, sampling strategies (random/grid/Bayesian), early termination policies, primary metric, best trial selection
**Estimated time:** 40 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Azure ML Python SDK v2 sweep job. Requires Lab 1 workspace.

---

## Objectives

By the end of this lab, you'll be able to:

- Define a hyperparameter search space using the Azure ML sweep SDK.
- Choose between Random, Grid, and Bayesian sampling strategies.
- Configure an early termination policy (Bandit, Median, Truncation) to cut unpromising trials.
- Submit a sweep job and identify the best trial.
- Understand when to use sweeps vs. AutoML.

## Prerequisites

- Lab 1 completed — `ws-ai300-dev`, `cpu-cluster`, and `ai300-training-env:1`.
- Lab 4's `train_mlflow.py` — the sweep job wraps a training script that accepts CLI args.
- Python 3.10+ with `azure-ai-ml` installed.

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Compute Cluster | `cpu-cluster` — 0–2 nodes; sweep uses up to 2 concurrent trials |
| Training Script | `labs/lab04/train_mlflow.py` — accepts `--n_estimators`, `--max_depth`, `--learning_rate` |
| Experiment | `lab06-sweep-demo` |
| Max Trials | 8 total, 2 concurrent |
| Sampling | Bayesian (Bayesian optimization over the search space) |
| Early Termination | Median stopping policy |

## Scenario

AutoML from Lab 5 found a good model, but your team uses GradientBoosting specifically because it's interpretable to stakeholders and you need to tune it precisely. You need to find the optimal `n_estimators`, `max_depth`, and `learning_rate` combination without running a full 3×3×3 = 27-trial grid search by hand. Bayesian sweep with median stopping cuts this to ~8 meaningful trials.

## Steps

### Step 1 — Understand sweep job architecture

A sweep job in Azure ML is a parent job that:
1. Samples hyperparameter combinations from a search space.
2. Launches one child training job per combination.
3. Monitors each child's primary metric as it runs.
4. Applies an early termination policy to kill underperforming trials.
5. Reports the best trial — the child job with the optimal primary metric.

```
Sweep Job (parent)
├── Trial 001: n_estimators=50, max_depth=3, learning_rate=0.01  → accuracy=0.82
├── Trial 002: n_estimators=150, max_depth=6, learning_rate=0.1  → accuracy=0.91 ← BEST
├── Trial 003: n_estimators=100, max_depth=4, learning_rate=0.05 → TERMINATED (median policy)
└── ...
```

The key difference from AutoML: you control the algorithm (always GradientBoosting here) and define the search space explicitly. AutoML picks the algorithm too.

### Step 2 — Configure the sweep job (Python SDK)

Create `labs/lab06/sweep_job.py`:

```python
# sweep_job.py — hyperparameter sweep with Bayesian sampling
from azure.ai.ml import MLClient, command
from azure.ai.ml.sweep import (
    BayesianSamplingAlgorithm,
    Choice, Uniform, LogUniform,
    MedianStoppingPolicy
)
from azure.identity import DefaultAzureCredential
import os

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
    resource_group_name="rg-ai300-dev",
    workspace_name="ws-ai300-dev"
)

# Step 1: Define the base command job (the training script to sweep over)
base_job = command(
    code="labs/lab04",                        # training script location
    command=(
        "python train_mlflow.py "
        "--estimator gradient_boosting "
        "--n_estimators ${{search_space.n_estimators}} "
        "--max_depth ${{search_space.max_depth}} "
        "--learning_rate ${{search_space.learning_rate}}"
    ),
    environment="azureml:ai300-training-env:1",
    compute="cpu-cluster",
    experiment_name="lab06-sweep-demo",
)

# Step 2: Define the search space
# Choice: discrete set of values
# Uniform: continuous uniform distribution between low and high
# LogUniform: log-uniform — better for learning rates spanning orders of magnitude
sweep_job = base_job.sweep(
    sampling_algorithm=BayesianSamplingAlgorithm(),   # use Bayesian optimization
    search_space={
        "n_estimators": Choice([50, 100, 150, 200]),
        "max_depth": Choice([3, 4, 5, 6]),
        "learning_rate": LogUniform(-3, -1),           # 10^-3 to 10^-1 = 0.001 to 0.1
    },
    primary_metric="test_accuracy",                    # must match an mlflow.log_metric() key
    goal="maximize",                                   # maximize test_accuracy
)

# Step 3: Set limits and early termination
sweep_job.set_limits(
    max_total_trials=8,
    max_concurrent_trials=2,
    timeout=2400,                                      # 40-minute overall timeout
)

# Median stopping: terminate a trial if its primary metric at any step
# is worse than the median of all completed trials at the same step
sweep_job.early_termination = MedianStoppingPolicy(
    evaluation_interval=1,                             # evaluate every step
    delay_evaluation=3,                                # don't terminate before step 3
)

# Step 4: Submit
submitted = ml_client.jobs.create_or_update(sweep_job)
print(f"Sweep job: {submitted.name}")
print(f"Studio: {submitted.studio_url}")
```

> **Exam key — sampling strategies:**
> - **Random sampling:** samples uniformly from the search space — fast, parallelizable, no dependency between trials. Good for large search spaces, first exploration pass.
> - **Grid sampling:** evaluates every combination — exhaustive but expensive. Only practical for small discrete search spaces (e.g., 3×3 = 9 combinations).
> - **Bayesian sampling:** uses past trial results to predict which combinations will perform best — progressively smarter. Requires sequential trials (can't parallelize as well). Best for small trial budgets (< 20 trials) with continuous search spaces.

### Step 3 — Submit and monitor

```bash
export AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
python labs/lab06/sweep_job.py
```

Open the Studio URL. Click on **Child jobs** and watch trials launch. After the first 3–4 complete:
- The parent job's **Metric chart** shows all trials plotted, with the current best highlighted.
- If Median stopping fires on a trial, its status shows `CancelRequested` then `Canceled`.
- Bayesian sampling uses the completed trial results to prioritize the next trial's hyperparameter values.

### Step 4 — Compare early termination policies

The lab uses Median stopping. Know the other options for the exam:

**Bandit policy** — terminate if a trial's metric is more than `slack_factor` below the current best:

```python
from azure.ai.ml.sweep import BanditPolicy
BanditPolicy(
    evaluation_interval=1,
    slack_factor=0.15,     # terminate if metric < best × (1 - 0.15)
    delay_evaluation=3
)
```

**Truncation selection** — terminate the bottom X% of trials at each evaluation interval:

```python
from azure.ai.ml.sweep import TruncationSelectionPolicy
TruncationSelectionPolicy(
    evaluation_interval=1,
    truncation_percentage=30,   # terminate bottom 30% of trials
    delay_evaluation=3
)
```

| Policy | Best for | Behavior |
|---|---|---|
| Bandit | Aggressive budget saving | Compares each trial to the current best |
| Median | Balanced — default choice | Compares to median of all completed trials |
| Truncation | Large trial counts | Eliminates a fixed percentage per interval |

### Step 5 — Retrieve and register the best trial

After the sweep completes (~25–35 minutes), retrieve the best trial:

```bash
# Get the sweep job status and best child
az ml job show \
  --name <SWEEP_JOB_NAME> \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "{status:status,bestChildRun:properties.best_child_run_id}"
```

In Studio: the parent job's **Best trial** tab shows the winning hyperparameter combination and its metrics.

Register the best model:

```bash
# Register the model from the best child run
az ml model create \
  --name gradient-boosting-tuned \
  --version 1 \
  --path "azureml://jobs/<BEST_CHILD_JOB_NAME>/outputs/artifacts/model" \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

## Verification

```bash
# Sweep job completed
az ml job show \
  -n <SWEEP_JOB_NAME> \
  -g rg-ai300-dev \
  -w ws-ai300-dev \
  --query "status" -o tsv
# Expected: Completed

# List child trials with their metrics
az ml job list \
  --parent-job-name <SWEEP_JOB_NAME> \
  -g rg-ai300-dev \
  -w ws-ai300-dev \
  --query "[].{name:name, status:status}" \
  -o table
# Expected: 6–8 rows (some Completed, some Canceled by early termination)
```

In Studio: the sweep job shows a metric chart with all trials, early-terminated trials marked in red, and the best trial highlighted in green.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `primary_metric` not found error | Metric name in sweep config doesn't match `mlflow.log_metric()` key | Confirm `primary_metric="test_accuracy"` matches exactly what `train_mlflow.py` logs |
| Bayesian sweep only runs 1–2 trials | `max_concurrent_trials=2` with 0-node cluster | Wait for cluster to scale to 2 nodes — first Bayesian trial is always sequential |
| All trials terminated immediately | Median policy with `delay_evaluation` too low | Set `delay_evaluation=5` so at least 5 trials complete before termination fires |
| `LogUniform` values outside expected range | Range is in log space: `LogUniform(-3, -1)` = 10^-3 to 10^-1 | Verify range: `LogUniform(-3, 0)` gives 0.001 to 1.0 |
| Sweep job times out before completing | `timeout=2400` is 40 minutes — may need more | Increase `timeout` or reduce `max_total_trials` |

## Exam Tie-In & Key Takeaways

- **Sweep jobs wrap any training script** that accepts CLI arguments. The `${{search_space.param}}` substitution is how Azure ML passes sampled values to the script.
- **Bayesian sampling is the most efficient for small budgets** (< 20 trials). It uses past results to guide future samples — but it can't parallelize as well as Random.
- **`primary_metric` must exactly match an `mlflow.log_metric()` key** logged by the training script. If there's a mismatch, the sweep can't evaluate trials and fails or misorders results.
- **Early termination saves cost.** Bandit is most aggressive, Median is the balanced default, Truncation is useful for large trial counts. The exam tests which policy to recommend for a given scenario.
- **Sweeps vs. AutoML:** Sweeps give you control over the algorithm — you tune one algorithm's hyperparameters. AutoML explores both algorithms and hyperparameters. Use sweeps when the algorithm is fixed by constraints (interpretability, existing infrastructure); use AutoML for open exploration.

**What's next:** Lab 7 assembles multiple training steps into an AML pipeline — the foundation for production-grade, reproducible ML workflows.
