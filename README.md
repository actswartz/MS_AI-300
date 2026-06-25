# AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep

**Microsoft Certified: Machine Learning Operations (MLOps) Engineer Associate**  
Exam: [AI-300](https://learn.microsoft.com/en-us/credentials/certifications/resources/study-guides/ai-300) · Passing score: 700 / 1000

This repo contains all lab starter files, Bicep templates, and code examples for the Udemy course.

---

## Course Structure

| Module | Title | Labs |
|--------|-------|------|
| M01 | MLOps Infrastructure — Workspaces, Compute & IaC | Labs 1–3 |
| M02 | Training Pipelines — MLflow, AutoML & Hyperparameter Tuning | Labs 4–7 |
| M03 | Model Lifecycle — Register, Deploy & Monitor | Labs 8–10 |
| M04 | GenAIOps Infrastructure — Foundry, Models & Prompts | Labs 11–13 |
| M05 | GenAI QA, Observability & Optimization | Labs 14–17 |

---

## Labs

All lab guides are in [`lab-guides/`](lab-guides/) as Markdown (readable on GitHub) and [`lab-guides/pdfs/`](lab-guides/pdfs/) as downloadable PDFs.

| Lab | Title | Module | Domain |
|-----|-------|--------|--------|
| [Lab 01](lab-guides/AI-300-LAB01-azure-ml-workspace-setup.md) | Deploy an Azure ML Workspace with Bicep & RBAC | M01 | D1 |
| [Lab 02](lab-guides/AI-300-LAB02-cicd-github-actions.md) | CI/CD for ML with GitHub Actions | M01 | D1 |
| [Lab 03](lab-guides/AI-300-LAB03-bicep-iac.md) | Infrastructure as Code with Bicep | M01 | D1 |
| [Lab 04](lab-guides/AI-300-LAB04-mlflow-tracking.md) | MLflow Experiment Tracking & Model Logging | M02 | D2 |
| [Lab 05](lab-guides/AI-300-LAB05-automl-classification.md) | AutoML Classification with Azure ML | M02 | D2 |
| [Lab 06](lab-guides/AI-300-LAB06-sweep-jobs.md) | Hyperparameter Tuning with Sweep Jobs | M02 | D2 |
| [Lab 07](lab-guides/AI-300-LAB07-aml-pipeline.md) | Build a Multi-Step AML Pipeline | M02 | D2 |
| [Lab 08](lab-guides/AI-300-LAB08-model-registration.md) | Model Registration & Versioning | M03 | D2 |
| [Lab 09](lab-guides/AI-300-LAB09-online-endpoint.md) | Deploy a Managed Online Endpoint | M03 | D2 |
| [Lab 10](lab-guides/AI-300-LAB10-drift-monitoring.md) | Data Drift & Model Monitoring | M03 | D2 |
| [Lab 11](lab-guides/AI-300-LAB11-foundry-hub-project.md) | Set Up an AI Foundry Hub & Project | M04 | D3 |
| [Lab 12](lab-guides/AI-300-LAB12-foundry-model-deploy.md) | Deploy Models in AI Foundry | M04 | D3 |
| [Lab 13](lab-guides/AI-300-LAB13-prompt-variants-git.md) | Prompt Variants & Git-Based Prompt Management | M04 | D3 |
| [Lab 14](lab-guides/AI-300-LAB14-eval-quality-safety.md) | Evaluate GenAI Quality & Content Safety | M05 | D4 |
| [Lab 15](lab-guides/AI-300-LAB15-genai-monitoring.md) | Monitor a GenAI App with Application Insights | M05 | D4 |
| [Lab 16](lab-guides/AI-300-LAB16-rag-pipeline.md) | Build and Evaluate a RAG Pipeline | M05 | D5 |
| [Lab 17](lab-guides/AI-300-LAB17-fine-tuning.md) | Fine-Tune a Model with LoRA & QLoRA | M05 | D5 |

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

## Repo Layout

```
lab-guides/               # 17 lab guide markdown files (readable on GitHub)
├── AI-300-LAB01-*.md
│   ...
├── AI-300-LAB17-*.md
└── pdfs/                 # 17 downloadable PDF lab guides
    ├── AI-300-LAB01-*.pdf
    └── AI-300-LAB17-*.pdf

labs/                     # Starter code scaffold (fill in as you work each lab)
├── lab01-workspace-setup/
└── ... lab17-fine-tuning/

bicep/                    # Bicep IaC templates
├── main.bicep
├── modules/
│   ├── workspace.bicep
│   ├── compute.bicep
│   ├── storage.bicep
│   └── keyvault.bicep
└── environments/
    ├── dev.bicepparam
    └── prod.bicepparam

starter-code/             # Reference implementations
├── mlflow-examples/
├── pipeline-examples/
├── foundry-examples/
└── monitoring-examples/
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
