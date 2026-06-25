# Lab 11 — Provision an AI Hub and AI Project in Microsoft Foundry

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 4, Section 1 (GenAIOps Infrastructure with Microsoft Foundry)
**Exam topics:** D3 — AI Hub vs. AI Project, hub-level connections, project-level isolation, IAM roles, network modes
**Estimated time:** 30 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Azure Portal + Azure CLI. Provisions real Foundry resources.

---

## Objectives

By the end of this lab, you'll be able to:

- Create an AI Hub in Azure AI Foundry and understand what it provisions automatically.
- Create an AI Project within the hub and understand the inheritance model.
- Assign the Azure AI Developer role to a user at the project scope.
- Inspect hub-level vs. project-level connections.
- Configure the hub network mode and understand the three options.

## Prerequisites

- An active Azure subscription (the same one used in Labs 1–10, or a fresh subscription).
- Azure CLI authenticated (`az login`).
- The `azure-ai` CLI extension: `az extension add -n azure-ai` (different from the `ml` extension).
- A resource group `rg-ai300-genai` (or reuse `rg-ai300-dev`).

> **Important:** AI Hub resources are not free-tier. An AI Hub with no deployments incurs minimal storage costs (~$1/month). Delete the hub at the end of the course to avoid charges.

## Lab Environment

| Resource | Name | Notes |
|---|---|---|
| Resource Group | `rg-ai300-genai` | Separate from the AML workspace RG |
| AI Hub | `hub-ai300-lab11` | Hub-level resource — shared connections, policy |
| AI Project | `proj-ai300-lab11` | Project-level resource — isolated workspace |
| Storage Account | Auto-created | Hub-level, shared across all projects |
| Key Vault | Auto-created | Hub-level |
| AI Services | `aiservices-ai300` | Connected at hub level, inherited by projects |

## Scenario

Your team is building three AI applications: a document summarizer, a customer FAQ bot, and an internal code assistant. Each needs a separate workspace for team isolation, cost tracking, and security — but they should all share the same Azure OpenAI connection and Key Vault. The Foundry Hub/Project pattern solves this: one hub with shared connections, three projects with isolated workspaces.

## Steps

### Step 1 — Understand Hub vs. Project architecture

Before provisioning, understand the Foundry resource hierarchy:

```
AI Hub (hub-ai300-lab11)
├── Shared Resources (all projects inherit)
│   ├── Azure AI Services connection (GPT-4o, embeddings)
│   ├── Azure Storage Account (shared artifact store)
│   ├── Key Vault (secrets, connection strings)
│   └── Hub-level IAM (roles set here propagate to projects)
├── AI Project A — team-alpha (isolated workspace)
│   ├── Project-specific connections (optional)
│   ├── Project-level IAM
│   ├── Prompt Flows
│   └── Deployments
└── AI Project B — team-beta
    └── ...
```

**Hub:** The governance layer. Manages shared connections, policy, and network configuration. Modifying a connection at the hub level immediately makes it available to all child projects.

**Project:** The working layer. Teams work in projects. Each project is isolated — members of Project A cannot see Project B's prompt flows, deployments, or data.

### Step 2 — Create the resource group and AI Hub

```bash
# Create a dedicated resource group for GenAI resources
az group create \
  --name rg-ai300-genai \
  --location eastus

# Create the AI Hub
# This also creates: Storage Account, Key Vault, Container Registry
az ml workspace create \
  --kind hub \
  --name hub-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --location eastus \
  --display-name "AI-300 Lab 11 Hub"
```

> **Exam key:** `az ml workspace create --kind hub` creates an AI Hub (not an AML workspace). The `--kind` parameter differentiates: `hub` = AI Foundry Hub, `project` = AI Foundry Project, omitting `--kind` (or `default`) = Azure ML workspace.

Wait 3–5 minutes for provisioning. In the Azure portal: navigate to `rg-ai300-genai`. You'll see the Hub resource plus its automatically created dependencies.

### Step 3 — Connect Azure AI Services to the hub

```bash
# Create an Azure AI Services resource
az cognitiveservices account create \
  --name aiservices-ai300 \
  --resource-group rg-ai300-genai \
  --kind AIServices \
  --sku S0 \
  --location eastus \
  --yes

# Get the AI Services resource ID
AI_SERVICES_ID=$(az cognitiveservices account show \
  --name aiservices-ai300 \
  --resource-group rg-ai300-genai \
  --query id -o tsv)

# Create a hub-level connection to Azure AI Services
az ml connection create \
  --name azure-ai-services \
  --workspace-name hub-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --type azure_ai_services \
  --target $AI_SERVICES_ID
```

This connection is now available to ALL projects created under this hub — no per-project configuration needed.

### Step 4 — Create an AI Project

```bash
# Create a project under the hub
az ml workspace create \
  --kind project \
  --name proj-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --hub-id $(az ml workspace show \
    --name hub-ai300-lab11 \
    --resource-group rg-ai300-genai \
    --query id -o tsv) \
  --display-name "AI-300 Lab 11 Project"
```

After provisioning (~2 minutes), verify the project inherits the hub connection:

```bash
# List connections in the project — should show the hub-level AI Services connection
az ml connection list \
  --workspace-name proj-ai300-lab11 \
  --resource-group rg-ai300-genai \
  -o table
```

You should see `azure-ai-services` listed — inherited from the hub, not configured at the project level.

### Step 5 — Configure IAM roles

Assign the Azure AI Developer role to yourself at the project scope:

```bash
# Get your user object ID
MY_USER_ID=$(az ad signed-in-user show --query id -o tsv)

# Get the project resource ID
PROJECT_ID=$(az ml workspace show \
  --name proj-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --query id -o tsv)

# Assign Azure AI Developer role at the project scope
az role assignment create \
  --assignee $MY_USER_ID \
  --role "Azure AI Developer" \
  --scope $PROJECT_ID
```

> **Exam key — role comparison at hub vs. project scope:**
> - **Azure AI Developer** at PROJECT scope: can create prompt flows, deploy models, manage the project's resources. Cannot modify hub-level connections.
> - **Azure AI Developer** at HUB scope: same permissions but across ALL child projects. Use for a team lead who manages multiple projects.
> - **Inference Deployment Operator**: narrower role — can deploy models to existing endpoints but cannot create prompt flows or modify project settings. Use for CD automation service principals.

The additional exam-testable role:
```bash
# Assign Inference Deployment Operator (for a deployment service principal)
az role assignment create \
  --assignee <SP_OBJECT_ID> \
  --role "AzureML Data Scientist" \
  --scope $PROJECT_ID
```

### Step 6 — Review network modes

In the Azure portal: navigate to `hub-ai300-lab11` → **Settings → Networking**.

The three network modes:

| Mode | Description | Use case |
|---|---|---|
| `public` (default) | Hub and all its projects are publicly accessible. No firewall. | Development and lab environments |
| `allow_internet_outbound` | Inbound access restricted (private endpoint required). Outbound to public internet allowed. | Production with external API dependencies |
| `allow_only_approved_outbound` | Both inbound and outbound restricted. All outbound destinations must be in the approved FQDN allowlist. | Enterprise production with strict egress control |

For the lab, leave the default `public` mode. To see what `allow_only_approved_outbound` requires:

```bash
# View the current network configuration
az ml workspace show \
  --name hub-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --query "managedNetwork"
```

> **Exam tip:** The exam asks which network mode to recommend for a scenario where an AI application calls external APIs (e.g., Bing Search API). Answer: `allow_internet_outbound` — outbound to approved internet destinations is allowed but inbound is secured. `allow_only_approved_outbound` would require adding Bing's FQDN to the allowlist.

### Step 7 — Open the project in AI Foundry Studio

```bash
# Get the Foundry Studio URL for the project
az ml workspace show \
  --name proj-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --query "studioUrl" -o tsv
```

Open the URL. You're now in the **AI Foundry Studio** (not Azure ML Studio). Explore:
- **Models** → the model catalog with GPT-4o, Phi-3, Llama, Mistral entries
- **Deployments** → where serverless API and PTU deployments appear
- **Prompt flow** → where prompt engineering and RAG pipeline development happens
- **Connections** → the inherited `azure-ai-services` connection from the hub

## Verification

```bash
# Hub exists and is provisioned
az ml workspace show \
  -n hub-ai300-lab11 -g rg-ai300-genai \
  --query "{kind:kind, state:provisioningState}" -o table
# Expected: kind=hub, state=Succeeded

# Project exists under the hub
az ml workspace show \
  -n proj-ai300-lab11 -g rg-ai300-genai \
  --query "{kind:kind, state:provisioningState, hubId:hubResourceId}" -o table
# Expected: kind=project, state=Succeeded, hubId contains hub-ai300-lab11

# Connection inherited at project level
az ml connection list \
  -w proj-ai300-lab11 -g rg-ai300-genai \
  --query "[].name" -o tsv
# Expected: azure-ai-services
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `--kind hub` not recognized | Old `ml` extension version | Run `az extension update -n ml` to get the latest version |
| Project fails: hub not found | Hub still provisioning | Wait 5 minutes after hub creation before creating the project |
| Connection not visible in project | Connection created after project | Hub-level connections added after project creation are still inherited — refresh the Studio view |
| AI Services creation fails: name conflict | `aiservices-ai300` name taken globally | Azure Cognitive Services names are globally unique — add a suffix like `aiservices-ai300-<initials>` |

## Cleanup

Keep the hub and project for Labs 12–15. If you want to delete now:

```bash
az ml workspace delete -n proj-ai300-lab11 -g rg-ai300-genai --yes
az ml workspace delete -n hub-ai300-lab11 -g rg-ai300-genai --yes
# Note: the Storage Account and Key Vault may need separate deletion
```

## Exam Tie-In & Key Takeaways

- **Hub = governance layer; Project = working layer.** Hub-level connections, IAM, and network policy are inherited by all child projects. This is the foundational Foundry architecture question on the exam.
- **`az ml workspace create --kind hub|project`** is the CLI pattern. Know the `--kind` parameter values and what each creates.
- **Azure AI Developer role** is the primary developer role in Foundry. **Inference Deployment Operator** is the narrower CD/automation role.
- **Network modes:** `public` for dev, `allow_internet_outbound` for prod with external dependencies, `allow_only_approved_outbound` for strict enterprise egress control. The FQDN allowlist is required for the third mode.
- **Hub-level connections propagate automatically.** Adding a connection at the hub after projects are created makes it immediately available in all projects — no project-level action required.

**What's next:** Lab 12 deploys models from the Foundry model catalog — both serverless API and managed PTU deployments.
