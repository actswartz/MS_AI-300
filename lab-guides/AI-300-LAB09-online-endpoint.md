# Lab 9 — Deploy a Managed Online Endpoint

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 3, Section 2 (Model Deployment — Online Endpoints)
**Exam topics:** D3 — managed online endpoints, blue/green deployments, traffic splitting, scoring script, inference environment, endpoint authentication
**Estimated time:** 40 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Azure ML CLI + scoring script. Requires the model from Lab 8.

---

## Objectives

By the end of this lab, you'll be able to:

- Create a managed online endpoint with a custom scoring script.
- Deploy model version 2 (`iris-packaged:2`) to the endpoint.
- Split traffic between two deployments for blue/green testing.
- Test the endpoint with `az ml online-endpoint invoke`.
- Update the endpoint to 100% traffic on the new deployment and clean up the old one.

## Prerequisites

- Lab 1 completed — `ws-ai300-dev`.
- Lab 8 completed — `iris-packaged:2` registered in the model registry.
- Azure ML CLI extension installed (`az extension add -n ml`).

> **Cost note:** Managed online endpoints use dedicated compute (Standard_DS2_v2 by default). They incur cost as long as they're running. Delete the endpoint at the end of this lab.

## Lab Environment

| Resource | Notes |
|---|---|
| AML Workspace | `ws-ai300-dev` in `rg-ai300-dev` |
| Endpoint | `iris-endpoint` — managed online endpoint |
| Deployment `blue` | `iris-packaged:2` — initial deployment, 100% traffic |
| Deployment `green` | `iris-packaged:2` — second deployment (same model, for demo), 20% traffic |
| SKU | Standard_DS2_v2, 1 instance |
| Authentication | `key` — API key authentication |

## Scenario

The iris model passed validation and you're deploying it to production. The team wants a blue/green deployment pattern: bring up a `green` deployment alongside the live `blue`, route 20% of traffic to it for canary testing, verify metrics, then switch to 100% green and retire blue. This is the AML equivalent of a staged rollout.

## Steps

### Step 1 — Create the scoring script

The scoring script defines how the endpoint receives requests and returns predictions.

Create `labs/lab09/score.py`:

```python
# score.py — scoring script for the iris managed online endpoint
import json
import numpy as np
import mlflow.sklearn
import os

def init():
    """
    Called once when the deployment starts. Load the model into memory.
    The AZUREML_MODEL_DIR environment variable points to the model directory.
    """
    global model
    model_path = os.path.join(os.environ["AZUREML_MODEL_DIR"], "model")
    model = mlflow.sklearn.load_model(model_path)
    print("Model loaded successfully.")

def run(raw_data: str) -> str:
    """
    Called for each inference request.
    Input: JSON string with a 'data' key containing a 2D list of features.
    Output: JSON string with 'predictions' list and 'probabilities' list.
    """
    try:
        data = json.loads(raw_data)
        input_data = np.array(data["data"])

        predictions = model.predict(input_data).tolist()
        probabilities = model.predict_proba(input_data).tolist()

        return json.dumps({
            "predictions": predictions,
            "probabilities": probabilities
        })
    except Exception as e:
        return json.dumps({"error": str(e)})
```

> **Exam key:** The scoring script has exactly two functions: `init()` — called once at startup, loads the model — and `run(raw_data)` — called per request, returns a string. The `AZUREML_MODEL_DIR` environment variable is automatically set by AML to the directory containing the downloaded model artifact.

### Step 2 — Create the endpoint

First create the endpoint (the stable URL), then add deployments to it:

```bash
# Create endpoint YAML
cat > labs/lab09/endpoint.yml << 'EOF'
$schema: https://azuremlschemas.azureedge.net/latest/managedOnlineEndpoint.schema.json
name: iris-endpoint
auth_mode: key
description: "Iris classifier managed online endpoint — Lab 9"
EOF

# Create the endpoint (just the URL — no compute yet)
az ml online-endpoint create \
  --file labs/lab09/endpoint.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev

# Get the endpoint URL and key
az ml online-endpoint show \
  --name iris-endpoint \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "{scoringUri:scoring_uri, provisioningState:provisioning_state}"
```

Creating the endpoint takes 1–2 minutes. The endpoint URL is stable — you'll configure which model serves it via deployments.

### Step 3 — Create the blue deployment

Create `labs/lab09/deployment_blue.yml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/managedOnlineDeployment.schema.json
name: blue
endpoint_name: iris-endpoint
model: azureml:iris-packaged:2
code_configuration:
  code: labs/lab09
  scoring_script: score.py
environment:
  image: mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest
  conda_file:
    name: iris-inference-env
    channels:
      - conda-forge
      - defaults
    dependencies:
      - python=3.10
      - pip
      - pip:
        - mlflow==2.9.2
        - scikit-learn==1.3.2
        - pandas==2.0.3
        - numpy==1.24.4
instance_type: Standard_DS2_v2
instance_count: 1
```

```bash
# Deploy the blue deployment (5–10 minutes)
az ml online-deployment create \
  --file labs/lab09/deployment_blue.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --all-traffic   # route 100% to blue initially
```

The `--all-traffic` flag sets the endpoint's traffic split to 100% blue automatically.

### Step 4 — Test the blue deployment

```bash
# Create a test payload
cat > /tmp/iris_request.json << 'EOF'
{
  "data": [
    [5.1, 3.5, 1.4, 0.2],
    [6.7, 3.1, 4.7, 1.5],
    [6.3, 3.3, 6.0, 2.5]
  ]
}
EOF

# Invoke the endpoint
az ml online-endpoint invoke \
  --name iris-endpoint \
  --request-file /tmp/iris_request.json \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

Expected response:
```json
{
  "predictions": [0, 1, 2],
  "probabilities": [[0.98, 0.02, 0.00], [0.10, 0.86, 0.04], [0.01, 0.05, 0.94]]
}
```

Class 0 = setosa, 1 = versicolor, 2 = virginica. The three sample inputs should predict one of each species.

### Step 5 — Create the green deployment and split traffic

Create `labs/lab09/deployment_green.yml` (same model, represents a new version in a real scenario):

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/managedOnlineDeployment.schema.json
name: green
endpoint_name: iris-endpoint
model: azureml:iris-packaged:2    # in reality this would be :3 (new version)
code_configuration:
  code: labs/lab09
  scoring_script: score.py
environment:
  image: mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest
  conda_file:
    name: iris-inference-env
    channels: [conda-forge, defaults]
    dependencies:
      - python=3.10
      - pip
      - pip: [mlflow==2.9.2, scikit-learn==1.3.2, pandas==2.0.3, numpy==1.24.4]
instance_type: Standard_DS2_v2
instance_count: 1
```

```bash
# Deploy green (no --all-traffic — starts at 0%)
az ml online-deployment create \
  --file labs/lab09/deployment_green.yml \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev

# Split traffic: 80% blue, 20% green
az ml online-endpoint update \
  --name iris-endpoint \
  --traffic "blue=80 green=20" \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

Verify the traffic split:

```bash
az ml online-endpoint show \
  --name iris-endpoint \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "traffic"
# Expected: {"blue": 80, "green": 20}
```

### Step 6 — Promote green to 100% and retire blue

After validating green's performance (same predictions, healthy metrics):

```bash
# Promote green to 100%
az ml online-endpoint update \
  --name iris-endpoint \
  --traffic "green=100" \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev

# Delete the blue deployment (traffic must be 0% before deletion)
az ml online-deployment delete \
  --name blue \
  --endpoint-name iris-endpoint \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --yes
```

## Verification

```bash
# Endpoint is healthy and provisioned
az ml online-endpoint show \
  -n iris-endpoint \
  -g rg-ai300-dev \
  -w ws-ai300-dev \
  --query "{state:provisioning_state, traffic:traffic}"
# Expected: {"state": "Succeeded", "traffic": {"green": 100}}

# Endpoint responds to inference
az ml online-endpoint invoke \
  -n iris-endpoint \
  --request-file /tmp/iris_request.json \
  -g rg-ai300-dev \
  -w ws-ai300-dev
# Expected: JSON with predictions [0, 1, 2]
```

## Cleanup

```bash
# Delete the endpoint (deletes all deployments with it)
az ml online-endpoint delete \
  --name iris-endpoint \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --yes --no-wait
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Deployment fails: `ResourceQuotaExceeded` | Standard_DS2_v2 quota exhausted | Try `Standard_F2s_v2` in the deployment YAML |
| `init()` error: `AZUREML_MODEL_DIR` not set | Running score.py locally without AML context | Set `export AZUREML_MODEL_DIR=/path/to/model` for local testing |
| Invoke returns 502 | Deployment still starting up | Wait 2–3 minutes after deployment shows `Succeeded` |
| Traffic split doesn't add to 100 | AML requires all deployments sum to exactly 100 | Ensure blue + green values sum to 100 in `--traffic` |
| `score.py` raises `KeyError: 'data'` | Request JSON missing the `data` key | Verify request body matches: `{"data": [[f1, f2, f3, f4]]}` |

## Exam Tie-In & Key Takeaways

- **Managed online endpoints separate the stable URL from the model behind it.** The endpoint URL never changes; you swap deployments underneath it. This is the foundation of safe model updates.
- **Traffic splitting enables blue/green and canary deployments.** Route 10–20% traffic to the new deployment, validate metrics and error rates, then promote to 100%. The exam tests the correct sequence: create green → split traffic → validate → promote → delete blue.
- **The `init()` / `run()` pattern is fixed.** The exam tests what each function does, what `AZUREML_MODEL_DIR` contains, and what `run()` must return (a string, not a dict).
- **`auth_mode: key`** means the endpoint requires an API key in the `Authorization: Bearer <key>` header. The alternative is `aml_token` (short-lived Azure ML token) — use `key` for external callers, `aml_token` for Azure-internal service-to-service.
- **Online endpoints bill by instance-hours.** Delete endpoints when not in use — the exam may include cost optimization questions about endpoint lifecycle management.

**What's next:** Lab 10 sets up data drift monitoring for the deployed endpoint — detecting when production data shifts away from training data distribution.
