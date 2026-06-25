# Lab 1 — Set Up an Azure ML Workspace and Compute

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 1, Section 1 (MLOps Infrastructure)
**Exam topics:** D1 — Azure ML workspace architecture, compute targets, environment setup
**Estimated time:** 30 minutes
**Difficulty:** Beginner
**Lab type:** Guided walkthrough — Azure portal + Azure CLI. Free-tier resources only.

---

## Objectives

By the end of this lab, you'll be able to:

- Create an Azure ML workspace through the Azure portal.
- Navigate the Azure ML Studio interface and understand its major sections.
- Create a compute cluster (`Standard_DS3_v2`, 0–2 nodes) and a compute instance (`Standard_DS3_v2`).
- Create a custom Python environment from a `conda.yml` specification.
- Confirm the workspace is ready for the training and pipeline labs that follow.

## Prerequisites

- An active Azure subscription (free trial or pay-as-you-go). If you don't have one, create one at portal.azure.com before starting.
- Azure CLI installed locally (`az --version` should return 2.50+). If not, install it from [https://docs.microsoft.com/cli/azure/install-azure-cli](https://docs.microsoft.com/cli/azure/install-azure-cli).
- Python 3.9+ and the Azure ML SDK v2 (`pip install azure-ai-ml`).
- The course Git repo cloned locally. All lab files are in `labs/lab01/`.

> **No subscription?** Azure's 12-month free trial includes $200 credit. The resources in this lab cost less than $1 if you stop your compute instance immediately after the lab.

## Lab Environment

| Resource | Name | SKU / Notes |
|---|---|---|
| Resource Group | `rg-ai300-dev` | East US (or your nearest region) |
| Azure ML Workspace | `ws-ai300-dev` | Default storage + key vault |
| Compute Cluster | `cpu-cluster` | Standard_DS3_v2, min 0 / max 2 nodes |
| Compute Instance | `dev-instance` | Standard_DS3_v2, single node |
| Environment | `ai300-training-env` | Python 3.10, scikit-learn 1.3, mlflow 2.9 |

## Scenario

You're starting a new MLOps role. Day one task: stand up the Azure ML workspace that your team will use for all experiment tracking, model training, and deployment work throughout the AI-300 course. This is the foundation — get it right and every subsequent lab just works. Get it wrong and you'll be debugging resource dependencies for the next three hours.

## Steps

### Step 1 — Create the resource group

Open your terminal and log in to Azure:

```bash
az login
az account set --subscription "<your-subscription-id>"
```

Create the resource group:

```bash
az group create \
  --name rg-ai300-dev \
  --location eastus
```

Expected output: `"provisioningState": "Succeeded"`. All AI-300 course resources live in this resource group.

### Step 2 — Create the Azure ML workspace

```bash
az ml workspace create \
  --name ws-ai300-dev \
  --resource-group rg-ai300-dev \
  --location eastus
```

This takes 2–4 minutes. Azure is creating the workspace plus four linked resources automatically: a Storage Account, a Key Vault, an Application Insights instance, and a Container Registry. These appear in `rg-ai300-dev` when the command completes.

Verify the workspace exists:

```bash
az ml workspace show \
  --name ws-ai300-dev \
  --resource-group rg-ai300-dev \
  --query "{name:name, provisioningState:provisioningState}"
```

Expected: `"provisioningState": "Succeeded"`.

### Step 3 — Open Azure ML Studio

Navigate to [https://ml.azure.com](https://ml.azure.com) and sign in with the same account. Select your subscription and the `ws-ai300-dev` workspace.

Spend two minutes clicking through the left navigation:

- **Studio Home** — quick access to recent experiments, models, endpoints.
- **Notebooks** — browser-based Jupyter environment (runs on your compute instance).
- **Jobs** — all training runs, sweeps, and pipeline runs.
- **Models** — the model registry (every registered model version lives here).
- **Endpoints** — managed online and batch endpoints.
- **Data** — datasets and datastores.
- **Compute** — compute clusters, instances, and Kubernetes targets.
- **Environments** — curated and custom Python environments.

> **Exam tip:** Know what each section of Studio corresponds to in the SDK. "Jobs" = experiment runs (`ml_client.jobs`). "Models" = model registry (`ml_client.models`). "Endpoints" = managed endpoints (`ml_client.online_endpoints`).

### Step 4 — Create a compute cluster

A compute cluster scales from 0 nodes (when idle) to your maximum when jobs are submitted — you only pay when nodes are running.

```bash
az ml compute create \
  --name cpu-cluster \
  --type AmlCompute \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --size Standard_DS3_v2 \
  --min-instances 0 \
  --max-instances 2 \
  --idle-time-before-scale-down 120
```

The `--min-instances 0` is critical for cost control — when no jobs are running, the cluster scales to zero and you pay nothing. The `--idle-time-before-scale-down 120` gives a 2-minute grace period before scaling down after a job finishes.

In Studio: navigate to **Compute → Compute clusters** and confirm `cpu-cluster` appears with state **Idle** (0/2 nodes running).

### Step 5 — Create a compute instance

A compute instance is a single-node, always-on (until you stop it) development VM that runs Jupyter notebooks and VS Code sessions.

```bash
az ml compute create \
  --name dev-instance \
  --type ComputeInstance \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --size Standard_DS3_v2
```

In Studio: navigate to **Compute → Compute instances**. Wait for `dev-instance` to show **Running** (~3 minutes). Then click **Jupyter** to open a notebook session — this confirms the instance is healthy.

> **Stop it when you're done!** A running compute instance costs money even when you're not using it. In Studio: select the instance → **Stop**. Restart it at the beginning of future labs that use Notebooks.

### Step 6 — Create a custom Python environment

Environments define the Python packages available in a training job. The `ai300-training-env` environment will be used in Labs 4–7.

Create `labs/lab01/conda.yml`:

```yaml
name: ai300-training-env
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.10
  - pip
  - pip:
    - azure-ai-ml>=1.12
    - mlflow>=2.9
    - scikit-learn>=1.3
    - pandas>=2.0
    - numpy>=1.24
    - matplotlib>=3.7
    - azureml-mlflow>=1.54
```

Register the environment:

```bash
az ml environment create \
  --name ai300-training-env \
  --version 1 \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev \
  --conda-file labs/lab01/conda.yml \
  --image mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest
```

The first build takes 8–12 minutes as Azure builds the Docker image. Subsequent uses of the same version are cached.

In Studio: navigate to **Environments → Custom environments** and verify `ai300-training-env:1` appears with status **Succeeded**.

## Verification

Run these checks before marking the lab complete:

```bash
# 1. Workspace exists and is healthy
az ml workspace show -n ws-ai300-dev -g rg-ai300-dev \
  --query "provisioningState" -o tsv
# Expected: Succeeded

# 2. Compute cluster exists
az ml compute show -n cpu-cluster -w ws-ai300-dev -g rg-ai300-dev \
  --query "provisioningState" -o tsv
# Expected: Succeeded

# 3. Compute instance exists
az ml compute show -n dev-instance -w ws-ai300-dev -g rg-ai300-dev \
  --query "state" -o tsv
# Expected: Running (or Stopped if you stopped it)

# 4. Environment registered
az ml environment show -n ai300-training-env --version 1 \
  -w ws-ai300-dev -g rg-ai300-dev \
  --query "provisioningState" -o tsv
# Expected: Succeeded
```

All four should return success states. If any fail, check the Troubleshooting section.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `az login` opens wrong account | Multiple Azure accounts | Run `az account list` and `az account set --subscription <id>` |
| Workspace creation fails: quota error | vCPU quota exceeded in the region | Try a different region (`--location westus2`) or request quota increase |
| Compute cluster stuck in "Creating" | Transient Azure capacity issue | Wait 5 min, then run `az ml compute show` to check status |
| Environment build fails | Package version conflict in conda.yml | Check the Logs tab in Studio → Environments → `ai300-training-env:1` |
| `az ml` command not found | Azure ML CLI extension not installed | Run `az extension add -n ml` |

## Cleanup

**Do not delete the workspace** — all subsequent labs depend on it. Do stop the compute instance to avoid ongoing charges:

```bash
az ml compute stop \
  --name dev-instance \
  --resource-group rg-ai300-dev \
  --workspace-name ws-ai300-dev
```

The compute cluster auto-scales to zero when not in use — no manual cleanup needed.

## Exam Tie-In & Key Takeaways

- **The workspace is the top-level resource** for Azure ML. All training jobs, models, and endpoints are scoped to a workspace. Know the four linked resources created automatically: Storage, Key Vault, Application Insights, Container Registry.
- **Compute cluster (AmlCompute) vs. compute instance:** cluster scales to zero for cost-efficient batch training; instance is a persistent dev VM for interactive work. The exam tests which compute type is appropriate for which workload.
- **Environments version training reproducibility.** The same environment version used to train a model should be used (or pinned) for inference to ensure package compatibility. Environments are built into Docker images and cached.
- **`az ml` CLI commands are exam-testable.** Know the resource type names: `workspace`, `compute`, `environment`, `job`, `model`, `online-endpoint`.

**What's next:** Lab 2 sets up the CI/CD pipeline that automates model training — the first step toward production MLOps.
