# AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep

**Microsoft Certified: Machine Learning Operations (MLOps) Engineer Associate**  
Exam: [AI-300](https://learn.microsoft.com/en-us/credentials/certifications/resources/study-guides/ai-300) · Passing score: 700 / 1000

This repo contains all lab starter files, Bicep templates, and code examples for the Udemy course.

---

## Course Structure

| Module | Title | Labs |
|--------|-------|------|
| M01 | MLOps Infrastructure — Workspaces, Compute & IaC | Lab 1, Lab 2 |
| M02 | Training Pipelines — MLflow, AutoML & Hyperparameter Tuning | Lab 3 |
| M03 | Model Lifecycle — Register, Deploy & Monitor | Lab 4, Lab 5 |
| M04 | GenAIOps Infrastructure — Foundry, Models & Prompts | Lab 6 |
| M05 | GenAI QA, Observability & Optimization | Lab 7 |

---

## Labs

| Lab | Title | Domain |
|-----|-------|--------|
| [Lab 01](labs/lab01-workspace/) | Deploy an Azure ML Workspace with Bicep & RBAC | D1 |
| [Lab 02](labs/lab02-compute/) | Provision Compute Instances and Clusters | D1 |
| [Lab 03](labs/lab03-pipeline/) | Build and Run an MLflow Training Pipeline | D2 |
| [Lab 04](labs/lab04-deploy/) | Deploy and Test a Managed Online Endpoint | D2 |
| [Lab 05](labs/lab05-monitoring/) | Configure Data Drift Monitoring | D2 |
| [Lab 06](labs/lab06-foundry/) | Set Up a Microsoft Foundry Project & Deploy a Model | D3 |
| [Lab 07](labs/lab07-rag/) | Build and Optimize a RAG Pipeline | D5 |

---

## Prerequisites

- Azure subscription (free trial works for most labs)
- Python 3.10+
- Azure CLI (`az`) — [install](https://docs.microsoft.com/en-us/cli/azure/install-azure-cli)
- Azure ML Python SDK v2: `pip install azure-ai-ml`
- Bicep CLI: `az bicep install`
- GitHub account (for IaC labs)

---

## Quick Start

```bash
# Clone this repo
git clone https://github.com/actswartz/MS_AI-300.git
cd MS_AI-300

# Install Python dependencies
pip install -r requirements.txt

# Log in to Azure
az login

# Deploy lab environment (Lab 01)
cd bicep
az deployment group create \
  --resource-group rg-ai300-lab \
  --template-file main.bicep \
  --parameters environments/dev.bicepparam
```

---

## Bicep Templates

```
bicep/
├── main.bicep                  # Top-level deployment
├── modules/
│   ├── workspace.bicep         # Azure ML workspace
│   ├── compute.bicep           # Compute instance + cluster
│   ├── storage.bicep           # Storage account + datastore
│   └── keyvault.bicep          # Key Vault + managed identity
└── environments/
    ├── dev.bicepparam          # Dev environment parameters
    └── prod.bicepparam         # Prod environment parameters
```

---

## Exam Domains

| Domain | Weight | Topics |
|--------|--------|--------|
| D1 — MLOps Infrastructure | 15–20% | Workspaces, compute, datastores, environments, IaC |
| D2 — ML Model Lifecycle | 25–30% | MLflow, AutoML, hyperparameter tuning, deploy, monitor |
| D3 — GenAIOps Infrastructure | 20–25% | Foundry, model deploy, prompt management |
| D4 — GenAI QA & Observability | 10–15% | Evaluation metrics, content safety, tracing |
| D5 — GenAI Optimization | 10–15% | RAG tuning, fine-tuning, hybrid search |

---

## License

MIT — see [LICENSE](LICENSE)

> **Note:** This is a companion repository for a Udemy course. Lab instructions are in the course PDF guides.
