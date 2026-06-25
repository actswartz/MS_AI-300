# Lab 13 — Design Prompt Variants and Version with Git

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 4, Section 4 (Prompt Engineering and Versioning)
**Exam topics:** D3 — prompt structure, prompt variants in Prompt Flow, Git versioning for prompts, CI evaluation gates
**Estimated time:** 40 minutes
**Difficulty:** Intermediate
**Lab type:** Hands-on — AI Foundry Studio Prompt Flow + Git. Requires Lab 11–12 resources.

---

## Objectives

By the end of this lab, you'll be able to:

- Build a Prompt Flow with a system prompt, user template, and few-shot examples.
- Define multiple prompt variants in Prompt Flow and run a variant comparison.
- Commit prompt variants to a Git repo with a semantic versioning convention.
- Understand how CI evaluation gates enforce quality before a prompt version reaches production.

## Prerequisites

- Lab 11 completed — `proj-ai300-lab11` with the Azure AI Services connection.
- Lab 12 completed — `gpt-4o-serverless` deployed to the project.
- Git installed locally. A GitHub repo (can reuse `ai-300-labs` from Lab 2).

## Lab Environment

| Resource | Notes |
|---|---|
| AI Project | `proj-ai300-lab11` in `rg-ai300-genai` |
| Prompt Flow | `rag-classifier-flow` — classifies support tickets as P1/P2/P3 |
| Variant A | Conservative few-shot prompt with 4 examples |
| Variant B | Chain-of-thought prompt with explicit reasoning steps |
| Git Branch | `prompt/v1.0.0` → `prompt/v1.1.0` |
| CI Gate | Groundedness > 0.80 on golden test set |

## Scenario

Your team built a support ticket classifier that routes tickets to P1 (critical), P2 (high), or P3 (standard) using GPT-4o. Two engineers disagree about the prompt: one prefers a concise few-shot approach, the other wants explicit chain-of-thought reasoning. Instead of arguing, you'll build both as Prompt Flow variants, run them against the same test inputs, and let the metrics decide — then commit the winner to Git with a CI gate that prevents regressions.

## Steps

### Step 1 — Understand prompt structure components

A production GenAI prompt has four components:

**System prompt** — sets the model's role, persona, and rules. Applied to every request.
```
You are a technical support ticket classifier for a cloud infrastructure company.
Classify each ticket as:
- P1: Service is completely down, affecting multiple users, requires immediate response
- P2: Significant degradation, workaround available, 4-hour SLA
- P3: Non-critical issue or feature request, 48-hour SLA
Respond with only the classification label and a one-sentence justification.
```

**User template** — the per-request structure with input variable placeholders:
```
Classify this support ticket:
Title: {{ticket_title}}
Description: {{ticket_description}}
```

**Few-shot examples** — 2–6 input/output pairs that show the model the expected behavior:
```
Example 1:
User: Title: Database unreachable for all tenants / Description: API calls returning 503 since 14:00 UTC
Assistant: P1 — Complete service outage affecting all tenants requires immediate escalation.

Example 2:
User: Title: Slow query performance on dashboard / Description: Reports taking 30s instead of 2s
Assistant: P2 — Significant performance degradation with workaround (cached views still functional).
```

**Token budget** — `max_tokens` controls the maximum output length. For a classification task outputting one label + one sentence, `max_tokens=100` is sufficient.

### Step 2 — Create the Prompt Flow in Studio

In AI Foundry Studio (`proj-ai300-lab11`) → **Prompt flow → + Create**.

Choose **Standard flow** from templates.

Delete the default nodes. Add:
1. **Input node**: add inputs `ticket_title` (string) and `ticket_description` (string)
2. **LLM node** named `classifier`:
   - Connection: `azure-ai-services`
   - Deployment: `gpt-4o-serverless`
   - API: Chat
   - max_tokens: 100
   - temperature: 0.0 (deterministic output for classification)

In the LLM node's prompt field, enter Variant A:

```
# system:
You are a technical support ticket classifier for a cloud infrastructure company.
Classify each ticket as P1, P2, or P3 based on severity and business impact.
- P1: Complete outage, all users affected, immediate response required
- P2: Significant degradation, workaround available, 4-hour SLA
- P3: Non-critical issue or feature request, 48-hour SLA
Respond with only the label (P1/P2/P3) and a one-sentence justification.

# few_shots:
user: Title: All API endpoints returning 503 / Description: Complete service unavailable since 09:15 UTC, no workaround
assistant: P1 — Complete API outage with no workaround requires immediate response.

user: Title: Email notifications delayed 30 minutes / Description: Notifications sending but delayed; core functionality unaffected
assistant: P3 — Non-critical delay in notification delivery, core service unaffected.

# user:
Classify this support ticket:
Title: {{ticket_title}}
Description: {{ticket_description}}
```

Save as `variant_0` (the Prompt Flow default variant name).

### Step 3 — Create Variant B (chain-of-thought)

In the LLM node, click **+ Add variant** to create `variant_1`:

```
# system:
You are a technical support ticket classifier. Think step by step before classifying.

Classification rules:
P1 = Complete service failure OR data loss risk OR security breach
P2 = Partial degradation with workaround OR SLA-affecting delay for multiple users
P3 = Single-user issue OR feature request OR cosmetic problem

# user:
Classify this support ticket step by step:
Title: {{ticket_title}}
Description: {{ticket_description}}

Step 1 — Is the service completely down for multiple users? (yes/no)
Step 2 — Is there a workaround available? (yes/no)
Step 3 — What is the business impact: critical / high / standard?
Final classification: (P1/P2/P3) — one sentence justification.
```

Note: `max_tokens` for variant_1 should be `150` (chain-of-thought needs more tokens for the reasoning steps).

### Step 4 — Run variant comparison

In Prompt Flow, click **Batch run** (the > icon with multiple lines).

Create a batch test with these inputs:

```json
[
  {
    "ticket_title": "Database cluster unreachable — all writes failing",
    "ticket_description": "MongoDB Atlas cluster showing 'Network timeout'. All write operations failing. Read replicas still accessible. Started 15 minutes ago, affecting all 500 active users."
  },
  {
    "ticket_title": "CSV export missing columns",
    "ticket_description": "When exporting reports to CSV, the 'created_at' column is missing. Workaround: use Excel export. Affects only CSV exports."
  },
  {
    "ticket_title": "Login page slow for users in Asia-Pacific",
    "ticket_description": "P99 latency for login is 8s for APAC users. US/EU users unaffected. APAC represents 20% of paid users."
  }
]
```

Select **Both variants** and run.

After completion (2–3 minutes): click **View outputs** → **Variant comparison**. You'll see both variants' outputs side by side. For the database outage ticket, both should classify P1. For the CSV export, both should classify P3. The APAC login latency may differ — P2 (partial degradation affecting a significant user segment) is the expected answer.

> **Exam key:** The exam tests what a prompt variant IS: the same flow with different prompt text, sampled over the same batch inputs, compared by a primary metric (e.g., accuracy against a golden dataset or groundedness score from the evaluator). Variants are not different models — the LLM connection is the same.

### Step 5 — Version prompts with Git

Create a `prompts/` directory in your Git repo:

```bash
mkdir -p courses/AI-300/prompts/ticket-classifier
```

Create `courses/AI-300/prompts/ticket-classifier/v1.0.0.json`:

```json
{
  "version": "1.0.0",
  "variant": "few-shot",
  "model": "gpt-4o-2024-11-20",
  "temperature": 0.0,
  "max_tokens": 100,
  "system_prompt": "You are a technical support ticket classifier for a cloud infrastructure company. Classify each ticket as P1, P2, or P3 based on severity and business impact. P1: Complete outage, all users affected, immediate response required. P2: Significant degradation, workaround available, 4-hour SLA. P3: Non-critical issue or feature request, 48-hour SLA. Respond with only the label (P1/P2/P3) and a one-sentence justification.",
  "few_shots": [
    {"user": "Title: All API endpoints returning 503 / Description: Complete service unavailable since 09:15 UTC, no workaround", "assistant": "P1 — Complete API outage with no workaround requires immediate response."},
    {"user": "Title: Email notifications delayed 30 minutes / Description: Notifications sending but delayed; core functionality unaffected", "assistant": "P3 — Non-critical delay in notification delivery, core service unaffected."}
  ],
  "user_template": "Classify this support ticket:\nTitle: {ticket_title}\nDescription: {ticket_description}",
  "eval_results": {
    "accuracy_on_golden_set": 0.84,
    "groundedness_mean": 0.86,
    "test_set_size": 25,
    "evaluated_date": "2026-06-25"
  }
}
```

Commit to a version branch:

```bash
git checkout -b prompt/v1.0.0
git add courses/AI-300/prompts/
git commit -m "prompt: ticket-classifier v1.0.0 — few-shot baseline (accuracy=0.84)"
git push origin prompt/v1.0.0
```

### Step 6 — CI evaluation gate pattern

The CI gate runs automatically when a new prompt version is pushed. In a real repo, this would be a GitHub Actions workflow:

```yaml
# .github/workflows/prompt-eval.yml
name: Prompt Evaluation Gate

on:
  push:
    paths: ['courses/AI-300/prompts/**']

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Azure Login (OIDC)
        uses: azure/login@v2
        with:
          client-id: ${{ secrets.AZURE_CLIENT_ID }}
          tenant-id: ${{ secrets.AZURE_TENANT_ID }}
          subscription-id: ${{ secrets.AZURE_SUBSCRIPTION_ID }}

      - name: Run Prompt Flow batch eval
        run: |
          az ml flow run submit \
            --flow courses/AI-300/prompts/ticket-classifier \
            --data golden_test_set.jsonl \
            --variant variant_0 \
            --resource-group rg-ai300-genai \
            --workspace-name proj-ai300-lab11

      - name: Check eval threshold
        run: |
          python scripts/check_eval_threshold.py \
            --metric groundedness \
            --threshold 0.80 \
            --fail-on-breach
```

The `check_eval_threshold.py` script queries the batch run result and returns exit code 1 if the metric is below threshold — which fails the CI job and blocks the PR from merging.

> **Exam key:** The CI gate pattern is the same principle as regression tests in software engineering. The "golden test set" is the curated dataset (typically 25–100 examples) against which every new prompt version is evaluated. A prompt that scores below the threshold on groundedness or accuracy is blocked from production — just as failing unit tests block a code merge.

## Verification

In AI Foundry Studio: navigate to **Prompt flow → rag-classifier-flow → Batch runs**. The comparison run shows both variants evaluated on the 3 test tickets. Variant outputs are visible side-by-side.

```bash
# Confirm the prompt version file is committed
git log --oneline prompt/v1.0.0
# Expected: shows commit with "prompt: ticket-classifier v1.0.0" message

# Confirm the prompts directory exists
ls courses/AI-300/prompts/ticket-classifier/
# Expected: v1.0.0.json
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| LLM node shows "Connection not found" | AI Services connection not visible in project | Refresh the Foundry Studio page; verify the `azure-ai-services` hub connection from Lab 11 |
| Variant comparison shows identical outputs | Prompt difference too subtle to detect | Verify variant_1 has the chain-of-thought reasoning steps; temperature=0.0 means same prompt = same output |
| Batch run fails: JSON parsing error | Test input JSON format incorrect | Ensure each test case is a separate JSON object on its own line (JSONL format for batch) |
| Git branch push fails | Remote doesn't accept the branch name format | Try `git push origin HEAD:prompt/v1.0.0` if the branch name has slashes |

## Exam Tie-In & Key Takeaways

- **Prompt variants are the same flow with different prompt text.** They share the same inputs, the same LLM connection, and the same batch test set — only the prompt content differs.
- **Git versioning for prompts** follows the same pattern as code versioning: semantic version in the branch name (`prompt/v1.1.0`), JSON metadata file with the prompt content and eval results, PR gate that blocks regressions.
- **CI evaluation gates** use a golden test set (curated correct answers) and a quality threshold. Any prompt change that drops below the threshold is rejected — this prevents silent quality regressions.
- **Few-shot vs. chain-of-thought:** few-shot is more token-efficient; chain-of-thought often improves accuracy for complex multi-step tasks. The exam may ask which to choose for a given task type.
- **Temperature=0.0 for deterministic classification tasks.** Higher temperature (0.7–1.0) for creative/generative tasks. The exam tests understanding of when each temperature range is appropriate.

**What's next:** Lab 14 builds automated quality and safety evaluation in Foundry — the systematic way to score GenAI output quality before production deployment.
