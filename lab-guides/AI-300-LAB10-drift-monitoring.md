# Lab 10 — Configure Data Drift Monitoring

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 3, Section 3 (Model Monitoring and Observability)
**Exam topics:** D3 — data drift detection, model monitor, reference dataset, target dataset, drift threshold, alert configuration, retraining trigger
**Estimated time:** 40 minutes
**Difficulty:** Advanced
**Lab type:** Hands-on — Azure ML Python SDK v2 model monitor. Requires the endpoint from Lab 9 (or simulated production data).

---

## Objectives

By the end of this lab, you'll be able to:

- Understand the difference between data drift (input shift) and concept drift (label relationship shift).
- Configure an Azure ML model monitor with a reference dataset and drift thresholds.
- Simulate a production data shift and trigger a drift alert.
- Interpret drift metrics in Azure ML Studio's monitoring dashboard.
- Design a retraining trigger based on drift threshold breaches.

## Prerequisites

- Lab 1 completed — `ws-ai300-dev`.
- Lab 8 completed — the `iris-packaged:2` model and its training data (used as the reference dataset).
- Python 3.10+ with `azure-ai-ml` installed.
- Lab 9's endpoint is optional — this lab simulates production data if the endpoint has been deleted.

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Reference Dataset | Training data from Lab 4/8 — represents "what the model was trained on" |
| Target Dataset | Simulated drift data — shifted feature distributions |
| Monitor Name | `iris-drift-monitor` |
| Alert Threshold | Drift score > 0.2 triggers an alert |
| Schedule | Daily — monitor runs once per day in production |

## Scenario

The iris model has been in production for a month. The horticulture database that feeds it started receiving measurements from a new sensor with slightly different calibration — sepal_length readings average 0.3cm higher than the training data. The model's accuracy hasn't dropped yet, but input distribution shift often precedes accuracy degradation. You need to detect this shift before it becomes a problem and trigger an automatic retraining pipeline.

## Steps

### Step 1 — Understand drift monitoring concepts

**Data drift** = the statistical distribution of input features has changed since training. Common causes: new data sources, sensor recalibration, seasonal changes, customer behavior shifts.

**Concept drift** = the relationship between inputs and labels has changed. Example: a fraud model trained in 2022 may not recognize 2024 fraud patterns even if input distributions are the same.

Azure ML model monitoring supports:
- **Data drift monitoring**: compares production feature distributions to the training (reference) dataset.
- **Prediction drift monitoring**: compares production prediction distributions to reference predictions.
- **Data quality monitoring**: checks for nulls, out-of-range values, data type violations.

The workflow: training data → reference dataset → drift monitor runs daily → compares each day's production data → computes drift score per feature → alerts if threshold exceeded.

> **Exam key:** Azure ML uses the Jensen-Shannon distance (JSD) for numeric feature drift (0.0 = identical, 1.0 = maximally different) and the Population Stability Index (PSI) for categorical features. A drift threshold of 0.1–0.2 is typical — lower is more sensitive.

### Step 2 — Prepare the reference dataset

Register the training data as a data asset (reference baseline):

```bash
# Save the iris training data as a CSV
python - << 'EOF'
from sklearn.datasets import load_iris
import pandas as pd
iris = load_iris()
df = pd.DataFrame(iris.data, columns=[n.replace(" ", "_") for n in iris.feature_names])
df["target"] = iris.target
df.to_csv("labs/lab10/iris_reference.csv", index=False)
print(f"Saved {len(df)} rows")
EOF

# Register as a versioned data asset
cat > labs/lab10/reference_data.yml << 'EOF'
$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json
name: iris-reference
version: 1
description: Iris training data — drift monitoring reference baseline
type: uri_file
path: labs/lab10/iris_reference.csv
EOF

az ml data create \
  --file labs/lab10/reference_data.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

### Step 3 — Create simulated drift (target dataset)

Simulate production data where `sepal_length_(cm)` has drifted upward:

```python
# create_drift_data.py — simulate production data with distribution shift
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

np.random.seed(123)
iris = load_iris()
df = pd.DataFrame(iris.data, columns=[n.replace(" ", "_") for n in iris.feature_names])
df["target"] = iris.target

# Simulate drift: sepal_length shifted +0.5cm (new sensor calibration)
df_drifted = df.copy()
df_drifted["sepal_length_(cm)"] = df_drifted["sepal_length_(cm)"] + np.random.normal(0.5, 0.1, len(df))

# Add timestamp column (required for the monitor's production dataset)
import datetime
base_date = datetime.date.today() - datetime.timedelta(days=7)
df_drifted["timestamp"] = [base_date + datetime.timedelta(days=i % 7) for i in range(len(df))]

df_drifted.to_csv("labs/lab10/iris_drifted.csv", index=False)
print("Simulated drift data saved.")
print(df_drifted[["sepal_length_(cm)"]].describe())
```

```bash
python labs/lab10/create_drift_data.py
```

Register the drifted data as a production target dataset:

```bash
cat > labs/lab10/target_data.yml << 'EOF'
$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json
name: iris-production-drifted
version: 1
description: Simulated production data with sepal_length drift
type: uri_file
path: labs/lab10/iris_drifted.csv
EOF

az ml data create \
  --file labs/lab10/target_data.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

### Step 4 — Configure the model monitor

Create `labs/lab10/configure_monitor.py`:

```python
# configure_monitor.py — set up drift monitoring for the iris model
from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    MonitorSchedule,
    DataDriftSignal,
    MonitorInputData,
    AlertNotification,
    EmailAlertNotification
)
from azure.ai.ml.constants import MonitorTargetTasks
from azure.identity import DefaultAzureCredential
import os

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
    resource_group_name="rg-ai300-dev",
    workspace_name="ws-ai300-dev"
)

# Reference dataset (training baseline)
reference_data = MonitorInputData(
    input_data={"path": "azureml:iris-reference:1", "type": "uri_file"},
    data_context="training",
    target_column_name="target",
    timestamp_column=None   # reference data has no timestamp — it's static
)

# Target dataset (production data to monitor)
target_data = MonitorInputData(
    input_data={"path": "azureml:iris-production-drifted:1", "type": "uri_file"},
    data_context="production",
    target_column_name="target",
    timestamp_column="timestamp",
    pre_processing_component=None
)

# Data drift signal — detects distribution shift in feature columns
drift_signal = DataDriftSignal(
    reference_data=reference_data,
    production_data=target_data,
    alert_enabled=True,
    alert_threshold=0.2,   # JSD > 0.2 triggers alert for numeric features
    features=[              # monitor specific features (omit to monitor all)
        "sepal_length_(cm)",
        "sepal_width_(cm)",
        "petal_length_(cm)",
        "petal_width_(cm)"
    ]
)

# Email alert (uses the workspace notification email)
alert = AlertNotification(emails=["johndswartz@gmail.com"])

# Schedule: run daily at 2am UTC
monitor = MonitorSchedule(
    name="iris-drift-monitor",
    trigger={"type": "recurrence", "frequency": "day", "interval": 1,
             "start_time": "2026-06-26T02:00:00"},
    create_monitor={
        "monitoring_target": {
            "ml_task": MonitorTargetTasks.CLASSIFICATION,
            "endpoint_deployment_id": None  # None = use provided target_data directly
        },
        "monitoring_signals": {"data_drift": drift_signal},
        "alert_notification": alert,
        "compute": "azureml:cpu-cluster"
    }
)

ml_client.schedules.begin_create_or_update(monitor)
print("Monitor created: iris-drift-monitor")
```

```bash
export AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)
python labs/lab10/configure_monitor.py
```

### Step 5 — Trigger the monitor manually and view results

In production, the monitor runs on its daily schedule. For the lab, trigger it manually:

```bash
# Trigger a manual monitor run (executes immediately instead of waiting for schedule)
az ml schedule trigger \
  --name iris-drift-monitor \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

After 5–10 minutes, view results in Studio: **Studio → Model monitoring → iris-drift-monitor**.

In the drift dashboard:
- **Feature-level drift scores**: `sepal_length_(cm)` should show JSD > 0.2 (alert threshold breached)
- The other three features should be near 0.0 (no artificial drift added)
- A drift score chart shows per-feature JSD values for the monitoring period
- Features exceeding the threshold appear in red

> **Exam key:** The drift score is per-feature, not a single value for the whole dataset. A feature-level view lets you identify which inputs are shifting — crucial for deciding whether to retrigger feature engineering, data collection, or full retraining.

### Step 6 — Design the retraining trigger

Based on the drift detection, design an automated response:

```python
# retraining_trigger.py — conceptual pattern (not submitted as a job)
# In production: this would be a logic app or Azure Function triggered
# by the monitor's alert webhook.

def should_retrain(drift_scores: dict, threshold: float = 0.2) -> bool:
    """
    Returns True if any feature's drift score exceeds the threshold.
    In practice: triggered by Azure Monitor alert → Logic App → AML pipeline job.
    """
    breached_features = {k: v for k, v in drift_scores.items() if v > threshold}
    if breached_features:
        print(f"Drift threshold breached: {breached_features}")
        print("Triggering retraining pipeline...")
        return True
    return False

# Simulated drift scores from the monitor
drift_scores = {
    "sepal_length_(cm)": 0.31,   # BREACHED
    "sepal_width_(cm)": 0.04,
    "petal_length_(cm)": 0.07,
    "petal_width_(cm)": 0.03,
}

should_retrain(drift_scores)
```

The full automation loop is: monitor detects drift → Azure Monitor alert fires → Logic App or Azure Function calls `az ml job create` to trigger the retraining pipeline from Lab 7 → new model version registered → endpoint blue/green swap (Lab 9 pattern).

## Verification

In Studio: **Model monitoring → iris-drift-monitor → Recent monitoring runs** shows a completed run. The `sepal_length_(cm)` feature shows drift score > 0.2 (alert triggered). Other features show near-zero drift.

```bash
# List monitor schedules
az ml schedule list \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "[?name=='iris-drift-monitor'].{name:name, status:provisioningState}" \
  -o table
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Monitor run fails: timestamp column error | `timestamp` column missing from production CSV | Verify `create_drift_data.py` added a `timestamp` column in ISO date format |
| Drift scores all near zero | Drift data isn't actually drifted | Check that `sepal_length` shift was applied: `df_drifted.sepal_length_.describe()` should show higher mean |
| Monitor creation fails: quota error | Monitor uses compute — cluster must be available | Ensure `cpu-cluster` exists and has capacity |
| No alert email received | Email not configured in workspace notifications | Add email in **Studio → Settings → Notifications** |

## Exam Tie-In & Key Takeaways

- **Data drift vs. concept drift:** data drift = input distribution shift; concept drift = input→label relationship shift. Azure ML monitors data drift; concept drift requires monitoring prediction accuracy on labeled production data.
- **JSD (Jensen-Shannon Distance) is the numeric drift metric.** Range 0.0–1.0. Threshold of 0.1–0.2 is typical. The exam may ask which metric AML uses for drift detection.
- **Reference dataset = training data.** It represents the distribution the model was trained on. The monitor compares each production data window against this baseline.
- **Drift alerts trigger retraining loops.** The exam may describe a scenario where drift is detected and ask what the correct response is — typically: collect new labeled data from the drifted distribution → retrain → evaluate → blue/green deploy.
- **Monitoring is separate from the model and endpoint.** The monitor references a deployment's production data (via inference collection) or a provided target dataset. It runs on its own compute and schedule.

**What's next:** Lab 11 shifts from traditional ML to GenAI infrastructure — provisioning an AI Hub and AI Project in Microsoft Foundry.
