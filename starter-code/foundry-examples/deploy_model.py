"""
Lab 06 Starter: Deploy a Foundation Model via Microsoft Foundry
AI-300 Exam Domain 3 — D3.2 Deploy foundation models

Demonstrates:
- Serverless API deployment (pay-per-token, variable load — D3.2 exam topic)
- Managed compute deployment (PTUs for consistent throughput)
- Model selection guidance (context window, task type)

Prerequisites:
    pip install azure-ai-projects azure-identity
"""

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import (
    ServerlessEndpoint,
    ConnectionType,
)
from azure.identity import DefaultAzureCredential

# ── Connect to Foundry project ────────────────────────────────────────────────
# D3.1 exam: hub (shared infrastructure) vs project (team workspace)
project_client = AIProjectClient.from_connection_string(
    credential=DefaultAzureCredential(),
    conn_str="<YOUR_PROJECT_CONNECTION_STRING>",  # from Foundry portal → Settings
)

# ── Serverless API deployment ─────────────────────────────────────────────────
# D3.2 exam: serverless API = best for variable/unpredictable load, pay-per-token
# No quota reservation; latency may vary under high global demand.
#
# Use serverless when: dev/test, sporadic prod traffic, cost sensitivity matters
# Use PTUs when:       consistent high-volume, latency SLA required, reserved capacity

print("Available models for serverless deployment:")
for model in project_client.models.list():
    print(f"  {model.id} — context: {getattr(model, 'context_window', 'N/A')}")

# Deploy GPT-4o as serverless (model selection: D3.2 — context window is primary criterion)
# For 40K-token documents → need model with ≥128K context window
SERVERLESS_MODEL = "gpt-4o"   # 128K context — covers long documents (D3.2 exam topic)

# ── Invoke the deployed model ─────────────────────────────────────────────────
chat_client = project_client.inference.get_chat_completions_client()

response = chat_client.complete(
    model=SERVERLESS_MODEL,
    messages=[
        {"role": "system", "content": "You are an Azure ML expert."},
        {"role": "user",   "content": "Explain the difference between managed online endpoints and batch endpoints."},
    ],
    max_tokens=512,
    temperature=0.2,
)

print(f"\nModel: {SERVERLESS_MODEL}")
print(f"Response:\n{response.choices[0].message.content}")
print(f"\nToken usage: {response.usage}")
