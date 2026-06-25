# Lab 2 — CI/CD for AML Pipelines with GitHub Actions

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 1, Section 2 (DevOps and MLOps Integration)
**Exam topics:** D1 — CI/CD for ML pipelines, GitHub Actions, OIDC federated credentials, service principals
**Estimated time:** 45 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — GitHub repository + Azure CLI. Requires a GitHub account (free).

---

## Objectives

By the end of this lab, you'll be able to:

- Create an Azure service principal and configure OIDC federated credentials for GitHub Actions.
- Write a GitHub Actions workflow that authenticates to Azure without storing secrets.
- Trigger an AML training job from a CI/CD workflow on `push` to the `main` branch.
- Understand the `on: workflow_dispatch` trigger for manual pipeline runs.
- Inspect the triggered job in Azure ML Studio.

## Prerequisites

- Lab 1 completed — workspace `ws-ai300-dev` in `rg-ai300-dev` must exist.
- A GitHub account and a new repository named `ai-300-labs` (public or private, your choice).
- Git installed locally. The course repo starter code is in `labs/lab02/`.
- Azure CLI logged in (`az account show` returns your subscription).

## Lab Environment

| Resource | Notes |
|---|---|
| GitHub Repository | `<your-github-username>/ai-300-labs` |
| Service Principal | `sp-ai300-github` — Contributor on `rg-ai300-dev` |
| Federated Credential | Subjects: `repo:<user>/ai-300-labs:ref:refs/heads/main` |
| GitHub Secret | `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` (no secret key stored) |
| Workflow file | `.github/workflows/train.yml` |
| Training script | `labs/lab02/train.py` — iris classification with sklearn |

## Scenario

Your team agreed: no one runs training jobs manually from their laptop. Every model training run is triggered by a CI/CD pipeline — that way you know what code produced what model, who triggered it, and when. Your job is to wire GitHub Actions to Azure ML so that every push to `main` kicks off a training run. The security team explicitly said: no client secrets in GitHub — use the OIDC-based federated credential that doesn't require rotating a password.

## Steps

### Step 1 — Create the service principal

A service principal is an identity that the GitHub Actions runner uses to authenticate to Azure. We'll give it Contributor access on our resource group (enough to submit jobs and register models) but not broader subscription access.

```bash
# Get your subscription ID
SUBSCRIPTION_ID=$(az account show --query id -o tsv)

# Create the service principal
az ad sp create-for-rbac \
  --name sp-ai300-github \
  --role Contributor \
  --scopes /subscriptions/$SUBSCRIPTION_ID/resourceGroups/rg-ai300-dev \
  --json-auth
```

**Save the output** — you'll need `clientId`, `tenantId`, and `subscriptionId`. Do NOT save or commit `clientSecret` — we're using OIDC instead.

Record the values:
```
CLIENT_ID = <appId from output>
TENANT_ID = <tenant from output>
SUBSCRIPTION_ID = <your subscription id>
```

### Step 2 — Configure OIDC federated credentials

OIDC (OpenID Connect) federated credentials allow GitHub Actions to authenticate to Azure without storing a client secret. Instead, GitHub's OIDC provider issues a short-lived token that Azure trusts based on the federated credential configuration.

```bash
# Get the SP's object ID (different from clientId)
SP_OBJECT_ID=$(az ad sp show --id <CLIENT_ID_FROM_STEP_1> --query id -o tsv)

# Create the federated credential — trusts pushes to main branch
az ad app federated-credential create \
  --id $SP_OBJECT_ID \
  --parameters '{
    "name": "github-main-branch",
    "issuer": "https://token.actions.githubusercontent.com",
    "subject": "repo:<YOUR_GITHUB_USERNAME>/ai-300-labs:ref:refs/heads/main",
    "audiences": ["api://AzureADTokenExchange"],
    "description": "GitHub Actions - main branch"
  }'
```

Replace `<YOUR_GITHUB_USERNAME>` with your actual GitHub username. The `subject` field restricts the credential to workflows triggered by pushes to `main` — it won't work from a feature branch or pull request without a separate federated credential.

> **Why OIDC?** A client secret has an expiry and must be rotated. If you forget to rotate it, your pipeline breaks at the worst possible moment. OIDC tokens are ephemeral — they're issued for a single workflow run and expire within minutes. No rotation required, no secrets to leak.

### Step 3 — Add GitHub secrets

In your `ai-300-labs` GitHub repository: go to **Settings → Secrets and variables → Actions → New repository secret**.

Add three secrets (these are not sensitive credential values — they're identifiers):

| Secret name | Value |
|---|---|
| `AZURE_CLIENT_ID` | The `appId` from Step 1 |
| `AZURE_TENANT_ID` | The `tenant` from Step 1 |
| `AZURE_SUBSCRIPTION_ID` | Your subscription ID |

No `AZURE_CLIENT_SECRET` — that's the whole point of OIDC.

### Step 4 — Write the training script

Create `labs/lab02/train.py` in your repo:

```python
# train.py — iris classification for Lab 2 CI/CD demo
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--max_depth", type=int, default=5)
args = parser.parse_args()

mlflow.autolog()

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=args.n_estimators,
    max_depth=args.max_depth,
    random_state=42
)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Accuracy: {accuracy:.4f}")
```

### Step 5 — Write the GitHub Actions workflow

Create `.github/workflows/train.yml`:

```yaml
name: AML Training Pipeline

on:
  push:
    branches: [main]
  workflow_dispatch:   # allow manual trigger from the Actions UI

permissions:
  id-token: write    # required for OIDC token issuance
  contents: read

jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Azure Login (OIDC)
        uses: azure/login@v2
        with:
          client-id: ${{ secrets.AZURE_CLIENT_ID }}
          tenant-id: ${{ secrets.AZURE_TENANT_ID }}
          subscription-id: ${{ secrets.AZURE_SUBSCRIPTION_ID }}

      - name: Install Azure ML CLI extension
        run: az extension add -n ml --yes

      - name: Submit AML training job
        run: |
          az ml job create \
            --file labs/lab02/job.yml \
            --resource-group rg-ai300-dev \
            --workspace-name ws-ai300-dev \
            --stream
```

### Step 6 — Write the AML job YAML

Create `labs/lab02/job.yml`:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
display_name: lab02-iris-training
code: labs/lab02
command: python train.py --n_estimators 100 --max_depth 5
environment: azureml:ai300-training-env:1
compute: azureml:cpu-cluster
experiment_name: lab02-cicd-demo
description: "Lab 2 - CI/CD triggered training job"
```

### Step 7 — Push and verify

Commit and push to `main`:

```bash
git add .
git commit -m "feat: add lab02 CI/CD training pipeline"
git push origin main
```

Go to your GitHub repository → **Actions** tab. You should see the "AML Training Pipeline" workflow running. Click it to watch the steps execute in real time.

After the `Submit AML training job` step completes (3–5 minutes), go to **Azure ML Studio → Jobs**. You should see a job named `lab02-iris-training` with status **Completed** and metrics logged by MLflow autolog.

> **Try the manual trigger:** Go to Actions → AML Training Pipeline → **Run workflow** → select `main` → **Run workflow**. This tests the `workflow_dispatch` trigger — the same mechanism used for on-demand model retraining.

## Verification

```bash
# Check the SP has Contributor on the resource group
az role assignment list \
  --assignee <CLIENT_ID> \
  --resource-group rg-ai300-dev \
  --query "[].{role:roleDefinitionName, scope:scope}"

# List the last 5 AML jobs — the lab02 job should appear
az ml job list \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --query "[0:5].{name:name,status:status,displayName:display_name}" \
  -o table
```

In GitHub: the workflow run should show all green checkmarks. In Studio: the `lab02-iris-training` job should show **Status: Completed** with `accuracy` logged as a metric.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| OIDC login fails: `AADSTS70021` | Subject mismatch — wrong branch in federated credential | Check the `subject` field matches exactly: `repo:<user>/ai-300-labs:ref:refs/heads/main` |
| `az ml job create` fails: `ComputeNotFound` | Compute cluster doesn't exist | Verify `cpu-cluster` exists: `az ml compute show -n cpu-cluster -w ws-ai300-dev -g rg-ai300-dev` |
| Job submitted but stuck in "Queued" | Cluster is scaling up from 0 nodes | Wait 3–5 minutes for the first node to provision |
| Environment not found | `ai300-training-env:1` wasn't built in Lab 1 | Complete Lab 1 Step 6, wait for environment build to finish |
| `permissions: id-token: write` missing | Forgot OIDC permission block | OIDC token won't be issued without this permissions block in the workflow YAML |

## Exam Tie-In & Key Takeaways

- **OIDC federated credentials eliminate secret rotation.** The exam tests the difference between client secret authentication (requires rotation, can expire) and OIDC/federated credential authentication (ephemeral tokens, no rotation). Always recommend OIDC for CI/CD.
- **`id-token: write` permission is required** for GitHub Actions OIDC. Without it, the Azure login step fails — a specific exam trap.
- **`workflow_dispatch` enables on-demand triggers** — important for manual retraining workflows that run on a schedule or in response to drift alerts.
- **The AML job YAML (`job.yml`) is the CI/CD artifact** that defines what the pipeline runs. It version-controls the compute target, environment, and command together — the full reproducibility specification.

**What's next:** Lab 3 provisions the workspace itself using Bicep — turning infrastructure into version-controlled code.
