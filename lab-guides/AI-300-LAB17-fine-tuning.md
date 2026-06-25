# Lab 17 — Fine-Tune a Model in Foundry

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 5, Section 4 (Fine-Tuning and Continuous Improvement)
**Exam topics:** D5 — LoRA vs. QLoRA, Foundry fine-tuning (GPT-4o-mini, GPT-4o, Phi-3), synthetic training data, JSONL format, fine-tuning vs. RAG decision, distribution drift, base model retirement cascade
**Estimated time:** 45 minutes
**Difficulty:** Advanced
**Lab type:** Conceptual walkthrough + hands-on data preparation. Fine-tuning itself requires a paid Azure OpenAI tier; this lab prepares all artifacts and walks through the Studio steps.

---

## Objectives

By the end of this lab, you'll be able to:

- Decide when to use fine-tuning vs. RAG vs. prompt engineering for domain adaptation.
- Understand LoRA and QLoRA and how they reduce fine-tuning compute requirements.
- Prepare a JSONL fine-tuning dataset in the format required by Azure OpenAI.
- Generate synthetic training data using the self-instruct method.
- Configure and interpret a fine-tuning job in AI Foundry Studio.
- Design a fine-tuned model lifecycle strategy covering distribution drift, scheduled re-tuning, and base model retirement.

## Prerequisites

- Lab 11 completed — `proj-ai300-lab11` with Azure AI Services connection.
- Lab 12 completed — `gpt-4o-serverless` deployment (used for synthetic data generation).
- Python 3.10+ with `openai` installed.
- Understanding of Lab 16 (RAG) — this lab explicitly compares fine-tuning against RAG.

> **Note on cost:** Running a full fine-tuning job on GPT-4o-mini typically costs $3–$15 depending on dataset size and epochs. This lab walks through all steps up to job submission and provides full context for interpreting results.

## Lab Environment

| Resource | Notes |
|---|---|
| AI Project | `proj-ai300-lab11` in `rg-ai300-genai` |
| Fine-tuning target | `gpt-4o-mini` (most cost-effective for fine-tuning) |
| Training data | 50 synthetic Azure ML Q&A pairs in JSONL format |
| Epochs | 3 (default) |
| Output artifact | Fine-tuned model deployment `gpt-4o-mini-azureml-ft` |

## Steps

### Step 1 — Fine-tuning vs. RAG vs. prompt engineering

The exam heavily tests when to use each approach. Understand the decision framework:

| Approach | Best for | Not ideal for |
|---|---|---|
| **Prompt engineering** | Quick behavior adjustment, format changes, tone shifts | Teaching the model new domain knowledge, complex task patterns |
| **RAG** | Grounding answers in current documents, large knowledge bases, information that changes frequently | Teaching consistent output style, low-latency requirements (retrieval adds ~200–500ms) |
| **Fine-tuning** | Teaching consistent output FORMAT, style, or TASK BEHAVIOR across all requests; small-domain specialization; reducing prompt length | Injecting factual knowledge (fine-tuning memorizes poorly; use RAG), frequent knowledge updates |

> **Exam key — the "when to fine-tune" decision:**
> - "The model needs to always format output as YAML with specific keys" → FINE-TUNE (format consistency, baked into weights)
> - "The model needs to answer questions from our 10,000-page manual" → RAG (document grounding, too much for fine-tuning context)
> - "The model needs to classify support tickets in our internal taxonomy" → FINE-TUNE (task-specific behavior)
> - "The model needs today's stock prices" → NEITHER (use tool calling + API)
> - "The model gives verbose answers but we need concise ones" → PROMPT ENGINEERING first, fine-tuning if prompt doesn't work

### Step 2 — Understand LoRA and QLoRA

Full fine-tuning updates ALL model weights (7B–70B+ parameters for large models) — prohibitively expensive. LoRA and QLoRA are parameter-efficient fine-tuning (PEFT) methods:

**LoRA (Low-Rank Adaptation)**
- Freezes the pre-trained model weights
- Injects small trainable "adapter" matrices (rank r = 4–64) into the attention layers
- Only trains the adapter matrices (typically < 1% of total parameters)
- At inference: merge adapters back into the base model weights (no latency overhead)

**QLoRA (Quantized LoRA)**
- Same as LoRA but the frozen base model is 4-bit quantized (NF4 format)
- Reduces VRAM from ~14GB (fp16) to ~5GB (4-bit) for a 7B model
- Enables fine-tuning on a single consumer GPU
- Slight quality reduction vs. full LoRA due to quantization noise

**Foundry fine-tuning**: Microsoft's managed fine-tuning in AI Foundry handles LoRA internally. You don't configure LoRA rank directly — Foundry selects appropriate hyperparameters for the model size.

> **Exam key:** LoRA reduces GPU memory requirements by ~7–10× compared to full fine-tuning. QLoRA reduces by another 2–3×. The exam may ask which method to use when GPU budget is constrained — answer: QLoRA for maximum memory efficiency, LoRA for best quality-to-cost tradeoff.

### Step 3 — Prepare the training dataset

Azure OpenAI fine-tuning requires data in **JSONL format**, one example per line, each with `messages` in the chat format:

```json
{"messages": [
  {"role": "system", "content": "You are a concise Azure ML expert."},
  {"role": "user", "content": "What is AmlCompute?"},
  {"role": "assistant", "content": "AmlCompute is Azure ML's managed multi-node compute that scales from 0 to N nodes, with built-in idle scale-down."}
]}
```

Create `labs/lab17/generate_training_data.py` to generate synthetic training data using the self-instruct method (generating new examples from an existing LLM):

```python
# generate_training_data.py — generate synthetic training data via self-instruct
import os
import json
import time
from openai import AzureOpenAI

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-10-21"
)

SYSTEM_PROMPT = "You are a concise Azure ML and AI Foundry expert. Give direct, technical answers in 1-3 sentences. Always name the exact feature, parameter, or metric."

# Seed questions — use the existing 10 topics as seeds for generating 50 Q&A pairs
SEED_TOPICS = [
    "Azure ML compute cluster scale-down",
    "MLflow autolog vs manual logging",
    "AutoML early termination policies",
    "Hyperparameter sweep sampling algorithms",
    "Azure ML pipeline step caching",
    "MLflow model signature",
    "Online endpoint blue/green deployment traffic split",
    "Jensen-Shannon distance drift threshold",
    "AI Foundry hub-level connections",
    "GPT-4o auto-update policy no-auto-update",
    "Azure AI Search hybrid search RRF",
    "RAG retrieval precision vs recall",
    "ContentSafetyEvaluator severity scale",
    "LoRA adapter rank parameter",
    "QLoRA 4-bit quantization",
    "Azure ML pipeline uri_folder output type",
    "AzureML managed identity for storage access",
    "Model registry tags for lifecycle",
    "DirectAttack vs IndirectAttack jailbreak",
    "Bicep dependsOn deployment order",
    "MLflow log_metric step parameter",
    "AutoML VotingEnsemble StackEnsemble",
    "Bayesian vs random hyperparameter search",
    "AML compute cluster Low-priority preemption",
    "Azure OpenAI PTU provisioned throughput units"
]

def generate_qa_pair(topic: str) -> dict:
    """Generate one Q&A training example for a given topic."""
    prompt = f"""Generate ONE expert Q&A pair about: {topic}

Format:
Q: [specific technical question]
A: [1-3 sentence expert answer with exact parameter names, values, or metric names]

Keep the answer under 50 words. Be technically precise."""

    response = client.chat.completions.create(
        model="gpt-4o-serverless",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        temperature=0.7
    )

    text = response.choices[0].message.content.strip()

    # Parse Q/A from the response
    lines = text.split("\n")
    question = ""
    answer = ""
    for line in lines:
        if line.startswith("Q:"):
            question = line[2:].strip()
        elif line.startswith("A:"):
            answer = line[2:].strip()

    if not question or not answer:
        return None

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ]
    }


# Generate 2 Q&A pairs per topic (50 total from 25 topics)
training_examples = []
for topic in SEED_TOPICS:
    for attempt in range(2):
        pair = generate_qa_pair(topic)
        if pair:
            training_examples.append(pair)
        time.sleep(0.5)  # Rate limit protection

# Write training JSONL
with open("labs/lab17/training_data.jsonl", "w") as f:
    for example in training_examples:
        f.write(json.dumps(example) + "\n")

# Write validation JSONL (last 10 examples)
with open("labs/lab17/validation_data.jsonl", "w") as f:
    for example in training_examples[-10:]:
        f.write(json.dumps(example) + "\n")

print(f"Generated {len(training_examples)} training examples")
print(f"Validation set: 10 examples")
print("Files: labs/lab17/training_data.jsonl and validation_data.jsonl")
```

```bash
python labs/lab17/generate_training_data.py
```

Inspect the first example:
```bash
head -1 labs/lab17/training_data.jsonl | python3 -m json.tool
```

### Step 4 — Validate dataset format

Azure OpenAI validates JSONL datasets before fine-tuning. The key requirements:
- Each line: valid JSON with a `messages` array
- At least one `user` turn and one `assistant` turn per example
- Minimum training examples: 10 (GPT-4o-mini), recommended 50+
- Maximum tokens per example: 4096 for GPT-4o-mini

Create `labs/lab17/validate_dataset.py`:

```python
# validate_dataset.py — validate fine-tuning JSONL format
import json

def validate_file(path: str) -> None:
    errors = []
    examples = []

    with open(path) as f:
        for i, line in enumerate(f, 1):
            try:
                example = json.loads(line.strip())
            except json.JSONDecodeError:
                errors.append(f"Line {i}: invalid JSON")
                continue

            messages = example.get("messages", [])
            roles = [m["role"] for m in messages]

            if "system" not in roles:
                errors.append(f"Line {i}: missing system role")
            if "user" not in roles:
                errors.append(f"Line {i}: missing user role")
            if "assistant" not in roles:
                errors.append(f"Line {i}: missing assistant role")

            # Rough token estimate: 4 chars ≈ 1 token
            total_chars = sum(len(m.get("content", "")) for m in messages)
            if total_chars / 4 > 4096:
                errors.append(f"Line {i}: estimated tokens > 4096")

            examples.append(example)

    print(f"\nFile: {path}")
    print(f"  Examples: {len(examples)}")
    print(f"  Errors: {len(errors)}")
    for err in errors[:5]:
        print(f"    - {err}")

    if not errors and len(examples) >= 10:
        print(f"  Status: ✓ VALID — ready for fine-tuning")
    else:
        print(f"  Status: ✗ INVALID — fix errors before submitting")


validate_file("labs/lab17/training_data.jsonl")
validate_file("labs/lab17/validation_data.jsonl")
```

```bash
python labs/lab17/validate_dataset.py
```

### Step 5 — Submit a fine-tuning job (Studio walkthrough)

In AI Foundry Studio (`proj-ai300-lab11`) → **Fine-tuning → + Fine-tune a model**.

**Configuration steps:**

1. **Select base model**: `gpt-4o-mini` (most cost-effective; GPT-4o and Phi-3 are also available)
2. **Training data**: Upload `labs/lab17/training_data.jsonl`
3. **Validation data**: Upload `labs/lab17/validation_data.jsonl`
4. **Hyperparameters** (leave defaults):
   - Epochs: `3`
   - Batch size: `auto` (Azure selects based on dataset size)
   - Learning rate multiplier: `1.0` (scales the default learning rate)
5. **Deployment name**: `gpt-4o-mini-azureml-ft`
6. Click **Start training** (or **Submit** depending on Studio version)

Alternatively, submit via CLI:

```bash
# Upload training data to Azure OpenAI
TRAINING_FILE_ID=$(az cognitiveservices account files upload \
  --name aiservices-ai300 \
  --resource-group rg-ai300-genai \
  --file labs/lab17/training_data.jsonl \
  --purpose fine-tune \
  --query id -o tsv 2>/dev/null || echo "FILE_ID_NOT_AVAILABLE_IN_CLI")

# In practice, file upload for fine-tuning is done through the Azure OpenAI API directly:
echo "Upload via SDK:"
echo "from openai import AzureOpenAI"
echo "client = AzureOpenAI(...)"
echo "with open('training_data.jsonl', 'rb') as f:"
echo "    file = client.files.create(file=f, purpose='fine-tune')"
echo "job = client.fine_tuning.jobs.create(training_file=file.id, model='gpt-4o-mini')"
```

Create `labs/lab17/submit_finetuning.py`:

```python
# submit_finetuning.py — submit fine-tuning job via Azure OpenAI API
import os
from openai import AzureOpenAI

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-10-21"
)

# Step 1: Upload training data
print("Uploading training data...")
with open("labs/lab17/training_data.jsonl", "rb") as f:
    training_file = client.files.create(file=f, purpose="fine-tune")
print(f"  Training file ID: {training_file.id}")

# Step 2: Upload validation data
print("Uploading validation data...")
with open("labs/lab17/validation_data.jsonl", "rb") as f:
    validation_file = client.files.create(file=f, purpose="fine-tune")
print(f"  Validation file ID: {validation_file.id}")

# Step 3: Submit fine-tuning job
print("\nSubmitting fine-tuning job...")
job = client.fine_tuning.jobs.create(
    training_file=training_file.id,
    validation_file=validation_file.id,
    model="gpt-4o-mini",   # base model to fine-tune
    suffix="azureml-ft",    # appended to the fine-tuned model name
    hyperparameters={
        "n_epochs": 3
    }
)
print(f"  Job ID: {job.id}")
print(f"  Status: {job.status}")
print(f"\nMonitor job: az cognitiveservices account fine-tune show --name aiservices-ai300 --resource-group rg-ai300-genai --fine-tune-id {job.id}")

# Step 4: Poll status (wait ~10-30 minutes for completion)
print("\nPolling for completion (Ctrl+C to stop and check manually)...")
import time
while job.status not in ["succeeded", "failed", "cancelled"]:
    time.sleep(60)
    job = client.fine_tuning.jobs.retrieve(job.id)
    print(f"  {job.status} — events: {len(job.training_file or '')}")

print(f"\nFinal status: {job.status}")
if job.status == "succeeded":
    print(f"Fine-tuned model ID: {job.fine_tuned_model}")
```

> **Important:** Running `submit_finetuning.py` will incur Azure OpenAI fine-tuning costs. The script is provided for completeness. Run it only if you have verified your subscription has fine-tuning quota and you accept the cost.

### Step 6 — Fine-tuned model lifecycle

Fine-tuned models require active lifecycle management — more so than base model deployments:

**Distribution drift in fine-tuned models**

A fine-tuned model is optimized for the distribution of its training data. When the real-world distribution shifts (new terminology, new task patterns, user behavior changes), the fine-tuned model degrades faster than a base model because it has less generalization capacity.

Signs of fine-tuned model drift:
- Accuracy on a held-out test set drops below production threshold
- Users report responses that feel "stuck in the past" or miss new vocabulary
- Embedding distance between new production inputs and training examples increases

**Scheduled re-tuning cadence**

| Use case | Re-tuning cadence |
|---|---|
| Customer support classifier | Monthly (user language evolves) |
| Code generation assistant | Quarterly (API changes, new frameworks) |
| Medical report summarizer | Annually + on guideline update (regulatory) |
| Stable taxonomy classifier | Only on taxonomy version change |

**Base model retirement cascade**

Microsoft retires base models on a schedule. A fine-tuned model is derived from a base model — when the base model is retired, the fine-tuned model is retired with it (the LoRA adapters cannot be re-attached to a new base model version automatically).

Retirement cascade response:
1. Monitor Azure OpenAI retirement announcements (RSS feed: `azure.microsoft.com/en-us/updates`)
2. Re-run fine-tuning on the new base model version 6–8 weeks before retirement
3. Run your evaluation suite on the new fine-tuned model
4. Blue/green swap to the new fine-tuned model
5. Delete the old fine-tuned model deployment before the retirement date

> **Exam key:** "Base model retirement cascade" is a tested concept. When GPT-4o-mini 2024-07-18 is retired, your `gpt-4o-mini-azureml-ft` fine-tuned model stops working. You must re-fine-tune on `gpt-4o-mini-2025-XX-XX` (the next version). The `no-auto-update` policy does NOT help fine-tuned models — you must manually re-train on the new base.

## Verification

```bash
# Validate training data format before any submission
python labs/lab17/validate_dataset.py

# Confirm training JSONL exists and has enough examples
wc -l labs/lab17/training_data.jsonl
# Expected: 40-50 lines (40-50 training examples)

# Inspect two random examples
python3 -c "
import json
with open('labs/lab17/training_data.jsonl') as f:
    lines = f.readlines()
for line in lines[:2]:
    ex = json.loads(line)
    print('User:', ex['messages'][1]['content'])
    print('Assistant:', ex['messages'][2]['content'])
    print()
"
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Fine-tuning job fails: "Not enough training examples" | < 10 examples in JSONL | Add more examples (minimum 10, recommended 50+) |
| Fine-tuned model output worse than base model | Too few examples, too many epochs (overfit) | Add 3–5× more examples; reduce epochs to 1–2 |
| `validate_dataset.py` reports missing assistant role | JSONL includes examples with only system+user | Ensure every example has at least one `assistant` message |
| Base model retirement error at inference time | Fine-tuned model expired with base model | Re-run fine-tuning on the new base model version |
| Fine-tuning job quota exceeded | Subscription doesn't have fine-tuning quota | Request fine-tuning quota increase at aka.ms/oai/quota |

## Exam Tie-In & Key Takeaways

- **Fine-tune for FORMAT/TASK, not for KNOWLEDGE.** RAG is better for injecting factual knowledge (it's grounded and updatable). Fine-tuning is better for baking in consistent response format, specialized taxonomy classification, and task-specific output style.
- **LoRA freezes base weights and trains small adapter matrices.** QLoRA adds 4-bit quantization to reduce VRAM. Both are parameter-efficient alternatives to full fine-tuning. The exam tests the memory vs. accuracy trade-off.
- **JSONL format with `messages` array** is the required Azure OpenAI fine-tuning format. System + user + assistant roles, one example per line.
- **Self-instruct synthetic data generation** uses an existing LLM to generate Q&A pairs from seed topics. It's how you bootstrap a fine-tuning dataset when labeled examples are scarce — and an exam-relevant technique for D5.
- **Base model retirement cascades to fine-tuned models.** Plan ahead: monitor retirement announcements, re-fine-tune 6–8 weeks before retirement, deploy and validate before the deadline.
- **Distribution drift** in fine-tuned models is faster than in base models. Schedule re-tuning based on how frequently the target domain changes (monthly for user-facing classifiers, quarterly for code assistants).

---

**🎉 Lab 17 complete — you've finished all 17 AI-300 lab guides.**

**Course completion checklist:**
- ✓ Labs 01–10: Azure ML infrastructure, training pipelines, model management, and monitoring
- ✓ Labs 11–13: AI Foundry hub/project, model deployment, prompt engineering and versioning
- ✓ Labs 14–15: GenAI evaluation and observability
- ✓ Labs 16–17: RAG pipelines and fine-tuning

**Next steps:**
1. Update `templates/build-lab.js` header from `Cisco 300-640 DCAI | Hands-On Lab` to `AI-300: Azure MLOps & GenAIOps | Hands-On Lab`
2. Run `node templates/build-lab.js --course-dir courses/AI-300` to generate PDFs
3. Push to GitHub: `git push origin main` after John creates the `MS_AI-300` repo
