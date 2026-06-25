# Lab 3 — Deploy an AML Workspace with Bicep Infrastructure as Code

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 1, Section 3 (Infrastructure as Code for MLOps)
**Exam topics:** D1 — Bicep templates, AML workspace resource types, modular IaC, parameterized deployments
**Estimated time:** 35 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Bicep deployment from the Azure CLI. Uses the course repo Bicep files.

---

## Objectives

By the end of this lab, you'll be able to:

- Understand the `Microsoft.MachineLearningServices/workspaces` Bicep resource type.
- Deploy a complete AML workspace stack (Storage, Key Vault, App Insights, Workspace) from a modular Bicep template.
- Use a `.bicepparam` file to supply environment-specific parameter values.
- Validate the deployment using `az deployment group show`.
- Understand how IaC enables reproducible environment provisioning.

## Prerequisites

- Lab 1 completed — you have the resource group `rg-ai300-dev` and familiarity with the workspace.
- Bicep CLI installed (`az bicep version` should return 0.22+). Install with `az bicep install`.
- The course repo's `courses/AI-300/repo/` directory — this lab uses its Bicep files.
- You can deploy alongside the existing workspace (the module structure means dependencies are created or reused).

> **Why do this if the workspace already exists?** Lab 3 teaches you to write and validate Bicep templates — the IaC skill the exam tests. In production, you'd use Bicep for every new environment (staging, prod). The pattern you learn here applies to any environment tier.

## Lab Environment

```
repo/
├── bicep/
│   ├── main.bicep              # root module — orchestrates all sub-modules
│   ├── modules/
│   │   ├── storage.bicep       # Azure Storage account
│   │   ├── keyvault.bicep      # Azure Key Vault
│   │   ├── workspace.bicep     # AML workspace (depends on storage + kv)
│   │   └── compute.bicep       # compute cluster (depends on workspace)
│   └── environments/
│       ├── dev.bicepparam      # dev environment parameters
│       └── prod.bicepparam     # prod environment parameters (higher SKUs)
```

## Scenario

You've been asked to provision an identical Azure ML workspace in a new `staging` subscription. With the portal-click approach from Lab 1, you'd have to repeat every step manually and pray you didn't miss anything. With Bicep, you change two values in a `.bicepparam` file and run one command. That repeatability is the entire value proposition of infrastructure as code — and it's D1 exam content.

## Steps

### Step 1 — Review the Bicep module structure

Open `repo/bicep/main.bicep` from the course repo. It orchestrates three modules in dependency order:

```bicep
// main.bicep — abbreviated view
param prefix string
param location string = resourceGroup().location
param workspaceName string
param computeClusterName string = 'cpu-cluster'

module storage 'modules/storage.bicep' = {
  name: 'storage-deploy'
  params: {
    prefix: prefix
    location: location
  }
}

module keyVault 'modules/keyvault.bicep' = {
  name: 'keyvault-deploy'
  params: {
    prefix: prefix
    location: location
  }
}

module workspace 'modules/workspace.bicep' = {
  name: 'workspace-deploy'
  params: {
    workspaceName: workspaceName
    location: location
    storageAccountId: storage.outputs.storageId
    keyVaultId: keyVault.outputs.keyVaultId
  }
  dependsOn: [storage, keyVault]
}

module compute 'modules/compute.bicep' = {
  name: 'compute-deploy'
  params: {
    workspaceName: workspaceName
    clusterName: computeClusterName
    location: location
  }
  dependsOn: [workspace]
}
```

The `dependsOn` declarations enforce the provisioning order: storage and key vault first, then workspace (which needs their IDs), then compute (which needs the workspace).

> **Exam key:** The `dependsOn` keyword is how Bicep handles resources that need to exist before others are created. Azure Resource Manager resolves the dependency graph and provisions in the correct order.

### Step 2 — Review the workspace module

Open `repo/bicep/modules/workspace.bicep`:

```bicep
// workspace.bicep — abbreviated
param workspaceName string
param location string
param storageAccountId string
param keyVaultId string

resource workspace 'Microsoft.MachineLearningServices/workspaces@2023-10-01' = {
  name: workspaceName
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    storageAccount: storageAccountId
    keyVault: keyVaultId
    publicNetworkAccess: 'Enabled'
    v1LegacyMode: false
  }
}

output workspaceId string = workspace.id
output workspaceName string = workspace.name
```

Key Bicep details to notice:
- Resource type: `Microsoft.MachineLearningServices/workspaces` — exactly what you'd see in an exam scenario.
- API version: `2023-10-01` — Bicep templates pin an API version to ensure consistent behavior.
- `SystemAssigned` identity: enables the workspace to authenticate to Azure services without managing credentials.
- `storageAccount` and `keyVault`: the dependency IDs passed from the parent module.

### Step 3 — Review the dev parameters file

Open `repo/bicep/environments/dev.bicepparam`:

```bicep
using '../main.bicep'

param prefix = 'ai300dev'
param workspaceName = 'ws-ai300-lab3'
param computeClusterName = 'cpu-cluster-lab3'
```

The `using` statement links this parameter file to `main.bicep`. Parameters not specified here use their Bicep defaults. The `prod.bicepparam` file would specify larger compute SKUs and stricter network settings — same template, different values.

### Step 4 — Validate the template (what-if)

Before deploying, run a what-if to see what would be created:

```bash
cd courses/AI-300/repo

az deployment group what-if \
  --resource-group rg-ai300-dev \
  --template-file bicep/main.bicep \
  --parameters bicep/environments/dev.bicepparam
```

The output shows every resource that would be created or modified, with green `+` indicators for new resources and yellow `~` for changes. Review it before deploying — this is the infrastructure equivalent of reviewing a code diff before merging.

> **Exam note:** `--what-if` is the Bicep equivalent of Terraform's `plan`. It's a read-only dry run — nothing is created. Always run it before a deployment in production.

### Step 5 — Deploy the Bicep template

```bash
az deployment group create \
  --resource-group rg-ai300-dev \
  --template-file bicep/main.bicep \
  --parameters bicep/environments/dev.bicepparam \
  --name lab03-workspace-deploy
```

Watch the output — each module deploys sequentially: storage → key vault → workspace → compute. The full deployment takes 4–8 minutes.

### Step 6 — Verify the deployment

```bash
# Check deployment status
az deployment group show \
  --resource-group rg-ai300-dev \
  --name lab03-workspace-deploy \
  --query "{provisioningState:properties.provisioningState, duration:properties.duration}"

# List all AML workspaces in the resource group
az ml workspace list \
  --resource-group rg-ai300-dev \
  --query "[].{name:name, location:location}" \
  -o table
```

You should see both `ws-ai300-dev` (from Lab 1) and `ws-ai300-lab3` (from this deployment) in the list.

In the Azure portal: navigate to **`rg-ai300-dev` → Deployments**. Click `lab03-workspace-deploy` to see the deployment timeline and per-resource provisioning details.

### Step 7 — Simulate a second environment

To see the power of parameterized IaC, create a minimal staging parameters file:

```bash
cat > /tmp/staging.bicepparam << 'EOF'
using '../main.bicep'

param prefix = 'ai300stg'
param workspaceName = 'ws-ai300-staging'
param computeClusterName = 'cpu-cluster-staging'
EOF
```

Run what-if to see what a staging deployment would create:

```bash
az deployment group what-if \
  --resource-group rg-ai300-dev \
  --template-file bicep/main.bicep \
  --parameters /tmp/staging.bicepparam
```

You don't need to actually deploy it — the what-if output demonstrates that the same template, with different parameters, produces a completely isolated environment. Same process for prod — change the prefix and SKUs in the `.bicepparam` file.

## Verification

```bash
# Deployment succeeded
az deployment group show \
  -g rg-ai300-dev \
  -n lab03-workspace-deploy \
  --query "properties.provisioningState" -o tsv
# Expected: Succeeded

# New workspace from Bicep exists
az ml workspace show \
  -n ws-ai300-lab3 \
  -g rg-ai300-dev \
  --query "provisioningState" -o tsv
# Expected: Succeeded

# Compute cluster in new workspace
az ml compute show \
  -n cpu-cluster-lab3 \
  -w ws-ai300-lab3 \
  -g rg-ai300-dev \
  --query "provisioningState" -o tsv
# Expected: Succeeded
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `BicepCompilationFailure` | Syntax error in Bicep | Run `az bicep build --file bicep/main.bicep` to get precise error location |
| `ResourceAlreadyExists` | Resource with same name already exists in the group | Change `prefix` in the `.bicepparam` file to a unique value |
| Storage deployment fails: name conflict | Storage account names are globally unique | The template prefixes names with `prefix` — ensure prefix is 6–12 alphanumeric characters |
| `dependsOn` cycle error | Circular module dependency | Check that each module only depends on modules deployed before it |
| `what-if` shows unexpected changes | Drift between ARM state and Bicep template | This is expected if you made manual portal changes — IaC detects and corrects drift |

## Cleanup

The `ws-ai300-lab3` workspace created by this lab is not used in subsequent labs. Clean it up to avoid unnecessary charges:

```bash
# Delete the Bicep-provisioned workspace (keeps ws-ai300-dev intact)
az ml workspace delete \
  --name ws-ai300-lab3 \
  --resource-group rg-ai300-dev \
  --yes --no-wait
```

## Exam Tie-In & Key Takeaways

- **`Microsoft.MachineLearningServices/workspaces`** is the ARM resource type for AML workspaces. The exam may show ARM/Bicep snippets and ask you to identify what resource type is being deployed.
- **Module decomposition in Bicep** follows the single-responsibility principle: one module per resource type. `dependsOn` handles ordering explicitly.
- **`.bicepparam` files enable environment-specific configuration** without changing the template. One template, multiple environments — the IaC repeatability principle.
- **`what-if` before deploy** is the MLOps best practice for infrastructure changes. It surfaces unintended changes before they're applied — the infrastructure equivalent of a code review.

**What's next:** Lab 4 dives into experiment tracking with MLflow — the first hands-on session on the ML model lifecycle.
