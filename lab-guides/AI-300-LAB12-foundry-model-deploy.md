# Lab 12 — Deploy Models from the Foundry Catalog

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 4, Section 3 (Serverless API vs. PTU Deployments)
**Exam topics:** D3 — serverless API deployment, PTU vs. pay-as-you-go, model versioning, date-stamped model versions, auto-update policy
**Estimated time:** 25 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Azure AI Foundry Studio + CLI. Requires the hub and project from Lab 11.

---

## Objectives

By the end of this lab, you'll be able to:

- Deploy a model from the Foundry catalog using the serverless API deployment type.
- Understand the difference between serverless API (pay-per-token) and PTU (provisioned throughput).
- Configure model version selection and auto-update policy.
- Call the deployed model via the REST API.
- Understand when to choose each deployment type.

## Prerequisites

- Lab 11 completed — `hub-ai300-lab11` and `proj-ai300-lab11` provisioned with the Azure AI Services connection.
- Access to the AI Foundry Studio URL from Lab 11.
- A valid Azure subscription with Azure OpenAI service access enabled.

> **Note:** Serverless API deployments require that your subscription has been approved for Azure OpenAI access. If you haven't already, request access at aka.ms/oai/access (approval typically takes 1–3 business days).

## Lab Environment

| Resource | Notes |
|---|---|
| AI Project | `proj-ai300-lab11` in `rg-ai300-genai` |
| Deployment (serverless) | `gpt-4o-serverless` — pay-per-token, no reservation |
| Deployment (model version) | `gpt-4o-2024-11-20` — date-stamped version with explicit update policy |
| Test prompt | Simple classification prompt to verify the deployment |

## Scenario

Your team needs to deploy GPT-4o for a new summarization application. Usage is unpredictable in the early weeks — could be 100 requests per day or 10,000. The team also has a separate customer-facing chatbot already in production that processes 500K tokens/day consistently. You'll deploy GPT-4o as a serverless API for the new summarizer and understand how PTU would be used for the chatbot.

## Steps

### Step 1 — Understand deployment types

**Serverless API (pay-per-token)**
- You pay for the tokens you use: `(prompt_tokens + completion_tokens) × price_per_1M`
- No capacity reservation — Azure handles scaling automatically
- Rate limits: tokens-per-minute (TPM) and requests-per-minute (RPM) enforced by the platform
- Best for: variable workloads, development, new applications with unknown traffic

**Provisioned Throughput Unit (PTU)**
- You purchase reserved capacity in PTUs — one PTU is a fixed amount of model compute
- Consistent, guaranteed throughput — no rate limit throttling
- Monthly cost: fixed regardless of actual token usage
- Best for: high-volume production workloads with predictable, consistent traffic (> 500K tokens/day)

> **Exam key — the exam decision scenario:**
> - "Rate limiting is causing intermittent failures during peak hours" → SWITCH TO PTU (eliminates rate-limit-based throttling)
> - "Traffic is unpredictable and costs need to stay variable" → USE SERVERLESS API (pay only for what you use)
> - "We need guaranteed capacity for 2M tokens/day" → PTU (reserved capacity, no throttling)

### Step 2 — Deploy GPT-4o via serverless API (Studio)

Navigate to the AI Foundry Studio URL for `proj-ai300-lab11`.

In the left nav: **Deployments → + Deploy model → Deploy base model**.

Search for `gpt-4o` and select it. Click **Confirm**.

In the deployment configuration:
- **Deployment name:** `gpt-4o-serverless`
- **Deployment type:** Serverless API (Global Standard)
- **Model version:** Select `gpt-4o-2024-11-20` (a date-stamped version)
- **Content filter:** DefaultV2 (leave default)

Click **Deploy**. Deployment takes 1–2 minutes.

Alternatively, deploy via CLI:

```bash
# Deploy GPT-4o serverless via Azure CLI
az ai model deployment create \
  --workspace-name proj-ai300-lab11 \
  --resource-group rg-ai300-genai \
  --name gpt-4o-serverless \
  --model-name gpt-4o \
  --model-version "2024-11-20" \
  --sku-name GlobalStandard \
  --capacity 1
```

### Step 3 — Understand model version naming

Azure OpenAI model versions use a date-stamped format: `gpt-4o-YYYY-MM-DD`. This is different from a simple version number:

```
GPT-4o version history (illustrative):
├── gpt-4o-2024-05-13  (original release)
├── gpt-4o-2024-08-06  (capability update)
├── gpt-4o-2024-11-20  (current latest as of Dec 2024)
└── gpt-4o-latest      (always points to the most recent stable version)
```

**Auto-update policy** — controls whether your deployment auto-upgrades to newer model versions:

| Policy | Behavior | Use case |
|---|---|---|
| `no-auto-update` | Stays on the exact version you deployed | Production — predictable, validated behavior |
| `once` | Upgrades once to the latest available version, then freezes | One-time migration without continuous updates |
| `auto` | Continuously updates to the latest version as new versions release | Dev/test environments where cutting-edge is preferred over stability |

> **Exam key:** In production, always use `no-auto-update` or `once`. The `auto` policy can cause unexpected behavior changes when a new model version releases with different output style, token usage, or content filter behavior.

### Step 4 — Deploy with explicit version and update policy (CLI)

```bash
# Deploy with explicit version and no-auto-update policy
az cognitiveservices account deployment create \
  --resource-group rg-ai300-genai \
  --name aiservices-ai300 \
  --deployment-name gpt-4o-prod \
  --model-name gpt-4o \
  --model-version "2024-11-20" \
  --model-format OpenAI \
  --sku-name GlobalStandard \
  --capacity 1
```

> **Note:** Foundry deployments are stored in the underlying Azure AI Services resource. The `--name aiservices-ai300` refers to the Cognitive Services account, not the hub or project. The project's connection to AI Services makes the deployment available in the project.

Check the deployment status:

```bash
az cognitiveservices account deployment show \
  --resource-group rg-ai300-genai \
  --name aiservices-ai300 \
  --deployment-name gpt-4o-prod \
  --query "{provisioningState:properties.provisioningState, model:properties.model.name, version:properties.model.version}"
```

### Step 5 — Test the deployment via REST API

Get the endpoint URL and API key:

```bash
# Get the endpoint URL
ENDPOINT=$(az cognitiveservices account show \
  --name aiservices-ai300 \
  --resource-group rg-ai300-genai \
  --query "properties.endpoint" -o tsv)

# Get the API key
API_KEY=$(az cognitiveservices account keys list \
  --name aiservices-ai300 \
  --resource-group rg-ai300-genai \
  --query "key1" -o tsv)

echo "Endpoint: $ENDPOINT"
```

Test with a curl call:

```bash
curl "${ENDPOINT}openai/deployments/gpt-4o-serverless/chat/completions?api-version=2024-10-21" \
  -H "Content-Type: application/json" \
  -H "api-key: $API_KEY" \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a helpful assistant. Respond in 1 sentence."},
      {"role": "user", "content": "What is Azure AI Foundry?"}
    ],
    "max_tokens": 100
  }'
```

Expected response: a JSON object with `choices[0].message.content` containing a one-sentence summary of Azure AI Foundry.

Inspect the response's `usage` field:
```json
"usage": {
  "prompt_tokens": 35,
  "completion_tokens": 28,
  "total_tokens": 63
}
```

For serverless API billing: `total_tokens × price_per_1M_tokens = your_cost`. For PTU, this usage wouldn't affect cost — you pay for reserved capacity regardless.

### Step 6 — Compare deployment types in Studio

In the AI Foundry Studio: navigate to **Deployments**. You'll see both deployments (`gpt-4o-serverless` and `gpt-4o-prod`). Click each to compare:

- **Type**: `Global Standard` (serverless) vs. `Global Standard` (same SKU, different capacity model in PTU)
- **Version**: both show `2024-11-20`
- **Update policy**: `gpt-4o-prod` shows `no-auto-update`
- **Tokens per minute quota**: shown for serverless; N/A for PTU (you have reserved throughput)

## Verification

```bash
# Both deployments exist and are provisioned
az cognitiveservices account deployment list \
  --resource-group rg-ai300-genai \
  --name aiservices-ai300 \
  --query "[].{name:name, state:properties.provisioningState, model:properties.model.name}" \
  -o table
# Expected: gpt-4o-serverless and gpt-4o-prod, both Succeeded

# Test call returns valid response
curl "${ENDPOINT}openai/deployments/gpt-4o-serverless/chat/completions?api-version=2024-10-21" \
  -H "Content-Type: application/json" \
  -H "api-key: $API_KEY" \
  -d '{"messages":[{"role":"user","content":"Say hello"}], "max_tokens":10}' \
  -s | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `401 Unauthorized` on API call | Wrong API key or endpoint | Verify `$ENDPOINT` ends with `/` and `$API_KEY` is `key1` from the AI Services resource |
| Deployment stuck in `Scaling` state | Azure capacity for the region is constrained | Try a different region — add `--location swedencentral` to the deployment command |
| Model version `2024-11-20` not found | Version may have been retired | List available versions: `az cognitiveservices account list-models --name aiservices-ai300 -g rg-ai300-genai --query "[?name=='gpt-4o'].finetune_capabilities" -o table` |
| Project doesn't show the deployment | Deployment is in AI Services, not in the project | Check the connection: deployments appear in Foundry Studio via the AI Services connection from Lab 11 |

## Exam Tie-In & Key Takeaways

- **Serverless API = pay-per-token, variable cost, rate-limit enforced.** PTU = fixed reserved capacity, no rate limits, predictable cost. Choose PTU when you consistently hit rate limits or need guaranteed throughput.
- **Date-stamped model versions (`gpt-4o-2024-11-20`)** pin behavior to a specific model checkpoint. The `auto` update policy risks unexpected output changes when new versions release.
- **`no-auto-update` is the production best practice.** Validate a new model version in staging, then deploy it explicitly to production with a controlled blue/green swap.
- **The `api-version` query parameter** in the endpoint URL is the Azure OpenAI API version (e.g., `2024-10-21`) — NOT the model version. These are independent versioning axes.
- **Model retirement cascade:** when a base model is retired by Microsoft, all deployments using that version must be updated. `no-auto-update` won't update automatically — you must manually update or the deployment stops working on the retirement date.

**What's next:** Lab 13 builds prompt variants using Prompt Flow and versions them with Git for reproducible GenAI development.
