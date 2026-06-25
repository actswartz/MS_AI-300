# Lab 15 — Monitor a GenAI Application with Application Insights

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 5, Section 2 (GenAI Observability and Cost Management)
**Exam topics:** D4 — Application Insights telemetry, custom events, KQL queries, cost tracking via token usage, prompt logging, sampling strategy
**Estimated time:** 30 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — Azure Application Insights + Python. Requires Lab 11–12 resources.

---

## Objectives

By the end of this lab, you'll be able to:

- Wire OpenTelemetry / Application Insights telemetry into a GenAI Python application.
- Log custom events: prompt text, completion text, latency, and token usage.
- Write KQL queries to analyze cost, latency, and error rates in Application Insights.
- Implement a sampling strategy that captures 100% of errors and 5–10% of successful completions.
- Design an alert rule to notify on cost anomalies.

## Prerequisites

- Lab 12 completed — `gpt-4o-serverless` deployed, endpoint URL and API key available.
- An Azure Application Insights resource (create one below if not already available).
- Python 3.10+ with `azure-monitor-opentelemetry` and `openai` installed.

## Lab Environment

| Resource | Notes |
|---|---|
| AI Project | `proj-ai300-lab11` in `rg-ai300-genai` |
| Deployment | `gpt-4o-serverless` |
| Application Insights | `appi-ai300-lab15` in `rg-ai300-genai` |
| Log Analytics Workspace | Created automatically with Application Insights |
| Sampling | 100% of errors, 5% of successes |

## Scenario

Your GenAI chatbot just went to production. Within hours, users are asking how much it costs, whether it's fast enough, and whether certain prompts are failing. None of these questions can be answered without telemetry. You'll instrument the application, log the data that matters for GenAI cost and quality monitoring, and build the KQL queries that answer those questions from the Azure portal.

## Steps

### Step 1 — Create an Application Insights resource

```bash
# Create Application Insights (with its own Log Analytics workspace)
az monitor app-insights component create \
  --app appi-ai300-lab15 \
  --resource-group rg-ai300-genai \
  --location eastus \
  --kind web \
  --application-type web

# Get the connection string (used in the app, not the instrumentation key)
APPINSIGHTS_CONNECTION_STRING=$(az monitor app-insights component show \
  --app appi-ai300-lab15 \
  --resource-group rg-ai300-genai \
  --query "connectionString" -o tsv)

echo "Connection string: $APPINSIGHTS_CONNECTION_STRING"
export APPINSIGHTS_CONNECTION_STRING
```

> **Exam key:** Application Insights now uses a **connection string** (not an instrumentation key) for SDK initialization. The connection string embeds the instrumentation key plus the endpoint, eliminating the need for separate configuration.

### Step 2 — Understand what to monitor in GenAI applications

Traditional applications monitor CPU, memory, and request counts. GenAI applications need additional telemetry:

| Telemetry type | Why it matters | Example value |
|---|---|---|
| **Token usage** | Tokens = cost. Every request shows `prompt_tokens` + `completion_tokens`. | `prompt_tokens=350, completion_tokens=120` |
| **Latency** | Time-to-first-token (TTFT) and total response time. Slow responses hurt UX. | `latency_ms=2340` |
| **Model + version** | Which model and version handled the request. Critical after a blue/green swap. | `gpt-4o-2024-11-20` |
| **Prompt hash** | A hash of the system prompt — detects accidental prompt changes in deployment. | `sha256[:8]=a1b2c3d4` |
| **Content safety outcome** | Was the content flagged? Was a fallback triggered? | `safety_pass=True` |
| **Error type** | Rate limit (429), timeout, content filter block, or model error. | `error_type=rate_limit` |

> **Exam key:** Log `prompt_tokens` and `completion_tokens` as custom metrics. These are what you use to estimate and alert on cost. The exam may ask which telemetry to prioritize for cost visibility — answer is token usage.

### Step 3 — Instrument the GenAI application

Install dependencies:

```bash
pip install azure-monitor-opentelemetry openai --break-system-packages
```

Create `labs/lab15/genai_app.py`:

```python
# genai_app.py — instrumented GenAI chatbot with Application Insights telemetry
import os
import time
import hashlib
import random
from openai import AzureOpenAI
from azure.monitor.opentelemetry import configure_azure_monitor
from opentelemetry import trace
from opentelemetry.trace import SpanKind

# Initialize Azure Monitor with OpenTelemetry
configure_azure_monitor(
    connection_string=os.environ["APPINSIGHTS_CONNECTION_STRING"]
)

tracer = trace.get_tracer("genai-chatbot")

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-10-21"
)

SYSTEM_PROMPT = """You are a helpful assistant for Azure ML and AI Foundry questions.
Answer concisely based on Azure documentation. If unsure, say so."""

# Compute a stable hash of the system prompt to detect changes
SYSTEM_PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]

DEPLOYMENT = "gpt-4o-serverless"

# Cost per token for gpt-4o (illustrative — check current Azure pricing)
COST_PER_PROMPT_TOKEN = 0.0000025     # $2.50 per 1M prompt tokens
COST_PER_COMPLETION_TOKEN = 0.000010  # $10.00 per 1M completion tokens


def should_log_prompt(is_error: bool) -> bool:
    """
    Sampling strategy:
    - Always log on error (100% error capture)
    - 5% sampling for successful completions
    Returns True if this request should be logged.
    """
    if is_error:
        return True
    return random.random() < 0.05  # 5% of successes


def chat_completion(user_message: str) -> dict:
    """
    Calls GPT-4o and emits Application Insights telemetry.
    Returns a dict with the response and telemetry data.
    """
    with tracer.start_as_current_span(
        "gpt4o.chat_completion",
        kind=SpanKind.CLIENT,
        attributes={
            "genai.system": "openai",
            "genai.request.model": DEPLOYMENT,
            "genai.prompt_hash": SYSTEM_PROMPT_HASH
        }
    ) as span:
        start_time = time.time()
        is_error = False
        response_text = ""
        usage = {}

        try:
            response = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message}
                ],
                max_tokens=300,
                temperature=0.7
            )

            response_text = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }

            # Estimated cost for this request
            estimated_cost_usd = (
                usage["prompt_tokens"] * COST_PER_PROMPT_TOKEN +
                usage["completion_tokens"] * COST_PER_COMPLETION_TOKEN
            )

            # Emit token usage as span attributes (visible in App Insights traces)
            span.set_attribute("genai.usage.prompt_tokens", usage["prompt_tokens"])
            span.set_attribute("genai.usage.completion_tokens", usage["completion_tokens"])
            span.set_attribute("genai.usage.total_tokens", usage["total_tokens"])
            span.set_attribute("genai.cost.estimated_usd", round(estimated_cost_usd, 6))

        except Exception as e:
            is_error = True
            error_type = type(e).__name__
            span.set_attribute("error", True)
            span.set_attribute("error.type", error_type)
            span.record_exception(e)
            raise

        finally:
            latency_ms = int((time.time() - start_time) * 1000)
            span.set_attribute("genai.latency_ms", latency_ms)

            # Sampling: log prompt/completion text only for errors and 5% of successes
            if should_log_prompt(is_error):
                span.set_attribute("genai.request.user_message", user_message[:500])  # truncate
                span.set_attribute("genai.response.text", response_text[:500])

        return {
            "response": response_text,
            "usage": usage,
            "latency_ms": latency_ms
        }


# Test the instrumented app with several questions
test_questions = [
    "What is Azure ML compute cluster?",
    "How does blue/green deployment work in Azure ML?",
    "What is the Jensen-Shannon distance?",
    "What is PTU vs serverless deployment?",
    "How do I monitor data drift?"
]

print(f"System prompt hash: {SYSTEM_PROMPT_HASH}")
print(f"Running {len(test_questions)} test queries...\n")

for q in test_questions:
    result = chat_completion(q)
    print(f"Q: {q[:60]}")
    print(f"   Tokens: {result['usage']['prompt_tokens']} prompt + {result['usage']['completion_tokens']} completion")
    print(f"   Latency: {result['latency_ms']}ms")
    print()

print("Telemetry sent to Application Insights.")
print("Wait 2–5 minutes for data to appear in the Azure portal.")
```

```bash
# Run the instrumented app
export AZURE_OPENAI_ENDPOINT=$(az cognitiveservices account show \
  -n aiservices-ai300 -g rg-ai300-genai \
  --query "properties.endpoint" -o tsv)
export AZURE_OPENAI_API_KEY=$(az cognitiveservices account keys list \
  -n aiservices-ai300 -g rg-ai300-genai --query key1 -o tsv)

python labs/lab15/genai_app.py
```

### Step 4 — Query telemetry with KQL

After 2–5 minutes, navigate to the Application Insights resource in the Azure portal: `appi-ai300-lab15` → **Logs**.

**Query 1 — Token usage and cost per request:**

```kql
// Token usage and estimated cost per completion
traces
| where timestamp > ago(1h)
| where customDimensions["genai.system"] == "openai"
| extend
    prompt_tokens    = toint(customDimensions["genai.usage.prompt_tokens"]),
    completion_tokens = toint(customDimensions["genai.usage.completion_tokens"]),
    total_tokens     = toint(customDimensions["genai.usage.total_tokens"]),
    cost_usd         = todouble(customDimensions["genai.cost.estimated_usd"]),
    latency_ms       = toint(customDimensions["genai.latency_ms"])
| project timestamp, prompt_tokens, completion_tokens, total_tokens, cost_usd, latency_ms
| order by timestamp desc
```

**Query 2 — Per-hour cost estimate:**

```kql
// Estimated hourly cost trend — useful for anomaly detection
traces
| where timestamp > ago(24h)
| where customDimensions["genai.cost.estimated_usd"] != ""
| extend cost_usd = todouble(customDimensions["genai.cost.estimated_usd"])
| summarize
    total_cost_usd = sum(cost_usd),
    total_tokens   = sum(toint(customDimensions["genai.usage.total_tokens"])),
    request_count  = count()
  by bin(timestamp, 1h)
| order by timestamp asc
| render timechart
```

**Query 3 — P50/P95/P99 latency:**

```kql
// Latency percentiles — detect slow completions
traces
| where timestamp > ago(1h)
| where customDimensions["genai.latency_ms"] != ""
| extend latency_ms = toint(customDimensions["genai.latency_ms"])
| summarize
    p50 = percentile(latency_ms, 50),
    p95 = percentile(latency_ms, 95),
    p99 = percentile(latency_ms, 99),
    avg_latency = avg(latency_ms)
| project p50, p95, p99, avg_latency
```

**Query 4 — Error rate by error type:**

```kql
// Error breakdown — distinguish rate limits from content filter blocks
traces
| where timestamp > ago(1h)
| where customDimensions["error"] == "True"
| extend error_type = tostring(customDimensions["error.type"])
| summarize error_count = count() by error_type
| order by error_count desc
```

**Query 5 — Prompt hash drift detection:**

```kql
// Detect if the system prompt changed between deployments
traces
| where timestamp > ago(7d)
| where customDimensions["genai.prompt_hash"] != ""
| extend prompt_hash = tostring(customDimensions["genai.prompt_hash"])
| summarize request_count = count(), first_seen = min(timestamp), last_seen = max(timestamp)
  by prompt_hash
| order by first_seen asc
```

> **Exam key:** The KQL pattern `todouble(customDimensions["field"])` converts a string custom dimension to a numeric value for aggregation. The exam may ask which resource stores Application Insights query data — it's the **Log Analytics workspace** that Application Insights writes into.

### Step 5 — Set up a cost alert

Create an alert that fires when hourly token usage exceeds a threshold:

```bash
# Get the Application Insights resource ID
APPI_ID=$(az monitor app-insights component show \
  --app appi-ai300-lab15 \
  --resource-group rg-ai300-genai \
  --query id -o tsv)

# Create a metric alert on custom events (via Log Analytics scheduled query)
# In production, use the Azure portal to create a Log Analytics alert rule
# referencing the hourly cost KQL query above with threshold: $0.10/hour
echo "Alert setup: use Azure portal → Monitor → Alert rules → New alert rule"
echo "  Scope: Log Analytics workspace for appi-ai300-lab15"
echo "  Signal: Custom log search (use the per-hour cost query)"
echo "  Threshold: total_cost_usd > 0.10 (1 hour window)"
echo "  Action: Email notification to johndswartz@gmail.com"
```

> **Exam key:** GenAI cost alerts use **Log Analytics scheduled query alerts** (not simple metric alerts), because token usage is in custom dimensions rather than standard Azure Monitor metrics. The alert queries the Log Analytics workspace on a schedule and fires when the KQL result exceeds a threshold.

## Verification

In the Azure portal → `appi-ai300-lab15` → **Logs**:

Run Query 1 (token usage). You should see rows for the 5 test queries with non-zero `prompt_tokens` and `completion_tokens` values.

```bash
# Confirm Application Insights resource exists
az monitor app-insights component show \
  --app appi-ai300-lab15 \
  --resource-group rg-ai300-genai \
  --query "{name:name, state:provisioningState, connectionString:connectionString}" \
  -o table
```

In the portal: the **Performance** blade should show trace data for `gpt4o.chat_completion` spans. The **Failures** blade should be empty (no errors from the test run).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| No data in App Insights after 10 minutes | Connection string not set | Verify `APPINSIGHTS_CONNECTION_STRING` env var is non-empty before running the script |
| KQL query returns 0 rows | Telemetry still ingesting | App Insights has a 2–5 minute ingestion delay; refresh the Logs page |
| `configure_azure_monitor` import error | Package not installed | `pip install azure-monitor-opentelemetry --break-system-packages` |
| Custom dimensions missing in KQL | OpenTelemetry span attributes not flowing | Verify that `span.set_attribute()` calls occur inside the `with tracer.start_as_current_span(...)` block |

## Exam Tie-In & Key Takeaways

- **Log `prompt_tokens` and `completion_tokens` as custom telemetry.** These are your cost signal. Standard Azure Monitor metrics don't include token counts — you must emit them explicitly.
- **Sampling strategy for GenAI:** 100% of errors, 5–10% of successful completions. Full logging of every prompt/response at scale is expensive and introduces PII risks. The exam tests this trade-off.
- **KQL for GenAI monitoring** uses `customDimensions["field"]` to extract span attributes. The `todouble()` cast is necessary for numeric aggregations. Token cost = `sum(prompt_tokens × price + completion_tokens × price)`.
- **Cost alert = Log Analytics scheduled query alert**, not a metric alert. Custom dimensions don't surface as Azure Monitor metrics automatically.
- **Prompt hash monitoring detects silent prompt drift** — when a CD pipeline accidentally deploys the wrong system prompt. A hash that changes between deployments without a version bump is a bug indicator.

**What's next:** Lab 16 builds a complete RAG pipeline — from document ingestion through vector search to generation — and evaluates it with retrieval precision and answer faithfulness metrics.
