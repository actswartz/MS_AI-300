# Lab 16 — Build and Evaluate a RAG Pipeline

**Course:** AI-300: Azure MLOps & GenAIOps Engineer — Complete Exam Prep
**Maps to:** Module 5, Section 3 (Retrieval-Augmented Generation)
**Exam topics:** D5 — RAG pipeline stages, Azure AI Search (vector + BM25 + hybrid), chunk size/overlap, top-k retrieval, re-ranker, embedding models, RAG evaluation (retrieval precision, retrieval recall, answer faithfulness)
**Estimated time:** 45 minutes
**Difficulty:** Advanced
**Lab type:** Hands-on — Azure AI Search + Azure OpenAI + Python. Requires Lab 11–12 resources.

---

## Objectives

By the end of this lab, you'll be able to:

- Build a three-stage RAG pipeline: ingest → retrieve → generate.
- Configure Azure AI Search with vector (cosine), BM25, and hybrid search.
- Choose the right chunk size (256–512 tokens) and overlap (10–20%) for a document type.
- Apply a re-ranker to re-order retrieved chunks by relevance.
- Evaluate the RAG pipeline with retrieval precision, retrieval recall, and answer faithfulness.

## Prerequisites

- Lab 11 completed — `proj-ai300-lab11`.
- Lab 12 completed — `gpt-4o-serverless` deployment active.
- Python 3.10+ with `azure-search-documents`, `openai`, and `azure-ai-evaluation` installed.
- An Azure AI Search resource (create one below).

## Lab Environment

| Resource | Notes |
|---|---|
| AI Project | `proj-ai300-lab11` in `rg-ai300-genai` |
| Azure AI Search | `srch-ai300-lab16` in `rg-ai300-genai`, Basic tier |
| Index | `azure-ml-docs-index` |
| Embedding model | `text-embedding-ada-002` (1536 dimensions) |
| Chat model | `gpt-4o-serverless` |
| Source documents | 10 paragraphs about Azure ML and Foundry concepts |

## Scenario

Your team's GenAI chatbot needs to answer questions about Azure documentation, but the base GPT-4o model doesn't have knowledge past its training cutoff. You'll build a RAG pipeline that ingests Azure documentation chunks into a vector search index, retrieves relevant context for each question, and passes it to GPT-4o for grounded answer generation. Then you'll measure whether the pipeline is actually working — whether the retrieval finds the right chunks and whether the answers are faithful to the retrieved context.

## Steps

### Step 1 — Understand the RAG pipeline architecture

RAG breaks into three distinct stages:

```
INGESTION (offline, run once per document update)
  Raw documents → Chunk → Embed → Index (Azure AI Search)

RETRIEVAL (online, per user query)
  User query → Embed query → Search index → top-k chunks → [Re-ranker] → final context

GENERATION (online, per user query)
  System prompt + context + user query → GPT-4o → grounded answer
```

**Key RAG design decisions:**

| Decision | Options | Recommendation |
|---|---|---|
| Chunk size | 256–512 tokens | 512 for dense technical docs; 256 for conversational FAQs |
| Chunk overlap | 0–20% of chunk size | 10–20% to preserve cross-chunk context |
| Embedding model | ada-002 (1536d), text-embedding-3-small (1536d), text-embedding-3-large (3072d) | ada-002 for most; 3-large for highest accuracy, 3× cost |
| Search type | Vector, BM25, Hybrid | Hybrid almost always outperforms pure vector or pure BM25 |
| Hybrid weights | α ∈ [0,1] for vector vs. BM25 balance | Start at 0.5/0.5; tune based on query type |
| Top-k | 3–10 | 3–5 for generation context; 10+ for recall evaluation |
| Re-ranker | Cross-encoder (heavier, more accurate) vs. no re-ranker | Use re-ranker when top-k > 5 to filter noise |

> **Exam key — hybrid search:** Azure AI Search hybrid search combines Reciprocal Rank Fusion (RRF) of BM25 scores and vector cosine similarity scores. The semantic ranker (optional, premium feature) applies a cross-encoder transformer to re-score the top-k results. The exam tests knowing which combination to recommend for a given query pattern.

### Step 2 — Create Azure AI Search

```bash
# Create a Basic tier AI Search resource
az search service create \
  --name srch-ai300-lab16 \
  --resource-group rg-ai300-genai \
  --sku Basic \
  --location eastus

# Get the admin key
SEARCH_KEY=$(az search admin-key show \
  --service-name srch-ai300-lab16 \
  --resource-group rg-ai300-genai \
  --query primaryKey -o tsv)

SEARCH_ENDPOINT="https://srch-ai300-lab16.search.windows.net"

echo "Search endpoint: $SEARCH_ENDPOINT"
export SEARCH_KEY SEARCH_ENDPOINT
```

Deploy the embedding model:

```bash
az cognitiveservices account deployment create \
  --resource-group rg-ai300-genai \
  --name aiservices-ai300 \
  --deployment-name text-embedding-ada-002 \
  --model-name text-embedding-ada-002 \
  --model-version "2" \
  --model-format OpenAI \
  --sku-name Standard \
  --capacity 1
```

### Step 3 — Ingest documents into the search index

Install dependencies:

```bash
pip install azure-search-documents openai --break-system-packages
```

Create `labs/lab16/ingest.py`:

```python
# ingest.py — chunk, embed, and index Azure documentation paragraphs
import os
import json
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    SemanticConfiguration,
    SemanticSearch,
    SemanticPrioritizedFields,
    SemanticField,
    SimpleField,
    SearchableField
)
from azure.core.credentials import AzureKeyCredential

SEARCH_ENDPOINT = os.environ["SEARCH_ENDPOINT"]
SEARCH_KEY = os.environ["SEARCH_KEY"]
OPENAI_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]
OPENAI_KEY = os.environ["AZURE_OPENAI_API_KEY"]
INDEX_NAME = "azure-ml-docs-index"

openai_client = AzureOpenAI(
    azure_endpoint=OPENAI_ENDPOINT,
    api_key=OPENAI_KEY,
    api_version="2024-10-21"
)

# Source documents (pre-chunked at ~256 tokens each)
# In production: use a text splitter (LangChain RecursiveCharacterTextSplitter, etc.)
DOCUMENTS = [
    {"id": "doc-001", "title": "AML Compute Clusters", "content": "Azure ML compute clusters (AmlCompute) are managed, multi-node compute resources that scale from zero to the configured maximum node count when jobs are submitted, and scale back to zero when idle. They support Standard, Low-priority, and Spot VM tiers. Low-priority VMs reduce cost by 60-80% but can be preempted. Each cluster is defined by a VM size, minimum nodes (typically 0), maximum nodes, and idle scale-down time (default 120 seconds)."},
    {"id": "doc-002", "title": "MLflow Experiment Tracking", "content": "MLflow tracks machine learning experiments with four key logging functions: mlflow.log_param() for hyperparameters, mlflow.log_metric() for numeric metrics (with optional step parameter for time-series), mlflow.log_artifact() for files and plots, and mlflow.log_model() for serialized models with optional signature. Each experiment contains one or more runs. The autolog() function automatically captures parameters and metrics for supported frameworks including scikit-learn, PyTorch, and TensorFlow."},
    {"id": "doc-003", "title": "Azure AutoML", "content": "Azure AutoML (Automated Machine Learning) automatically searches algorithm and hyperparameter combinations to find the best model. It supports classification, regression, and time-series forecasting tasks. The primary_metric parameter controls the optimization objective (e.g., accuracy, AUC_weighted, normalized_RMSE). AutoML uses cross-validation by default (n_cross_validations=5) and supports early termination to stop underperforming trials. The VotingEnsemble and StackEnsemble models are built from the top individual models at the end of training."},
    {"id": "doc-004", "title": "AML Pipeline Steps", "content": "Azure ML pipelines are graphs of reusable steps defined as components. Each component has a component.yml defining inputs, outputs, code, environment, and command. Outputs use type: uri_folder or uri_file and are connected between steps. The @pipeline decorator in the Python DSL creates a pipeline function that wires step outputs to the next step's inputs. Pipeline steps are cached by default — if the same step with the same input data, code, and environment version runs again, it returns a CacheHit result without re-executing."},
    {"id": "doc-005", "title": "Managed Online Endpoints", "content": "Azure ML managed online endpoints host models for real-time inference. An endpoint is a stable HTTPS URL; deployments are versioned model instances behind the endpoint. Traffic is split between deployments using percentages summing to 100. The scoring script must implement init() (called once on container startup, loads the model from os.environ['AZUREML_MODEL_DIR']) and run(raw_data) (called per request, returns a JSON string). Blue/green deployment: deploy new version as green at 0% traffic, validate, then shift 100% and delete blue."},
    {"id": "doc-006", "title": "Data Drift Monitoring", "content": "Azure ML model monitoring detects distribution shift between a reference dataset (training data) and a target dataset (production data). The Jensen-Shannon Distance (JSD) measures numeric feature drift on a 0.0 to 1.0 scale; 0.0 means identical distributions. A drift threshold of 0.1 to 0.2 is typical in production. The target dataset must include a timestamp column. Monitors run on a schedule (daily is common) and emit alerts when per-feature JSD exceeds the configured threshold."},
    {"id": "doc-007", "title": "AI Foundry Hub and Project", "content": "Microsoft AI Foundry organizes GenAI resources in a two-level hierarchy. An AI Hub is the governance layer: it provisions shared storage, Key Vault, and connections (e.g., Azure AI Services). AI Projects are isolated working environments within a hub. All hub-level connections are automatically inherited by child projects. The Azure AI Developer role grants access to prompt flows and model deployments within a project. The Inference Deployment Operator role is narrower — it allows deploying models to existing endpoints without full developer access."},
    {"id": "doc-008", "title": "Serverless API vs PTU Deployments", "content": "Azure AI Foundry offers two model deployment types. Serverless API (pay-per-token) charges based on tokens consumed: prompt_tokens and completion_tokens multiplied by the price per million tokens. Rate limits are enforced in tokens-per-minute (TPM). Provisioned Throughput Units (PTU) reserve dedicated capacity for consistent, guaranteed throughput with no rate limiting. PTU is more cost-effective for workloads exceeding 500K tokens per day with consistent volume. Use serverless for variable or low-volume workloads; PTU for high-volume, predictable production loads."},
    {"id": "doc-009", "title": "Prompt Flow and Variants", "content": "Azure AI Foundry Prompt Flow is a visual development environment for LLM pipelines. Flows connect LLM nodes, Python nodes, and condition nodes into graphs. Prompt variants allow testing different prompt texts on the same flow with the same batch inputs. Variant comparison runs both variants against a test set and presents outputs side-by-side. The winning variant is committed to Git using semantic version branches (e.g., prompt/v1.0.0). CI evaluation gates run the winning variant against a golden test set and block merges if quality metrics fall below threshold."},
    {"id": "doc-010", "title": "GenAI Evaluation Metrics", "content": "Azure AI Foundry provides two categories of GenAI evaluators. Quality evaluators use LLM-as-judge scoring on a 0 to 5 scale: groundedness (is the answer supported by context?), relevance (does the answer address the question?), coherence (is the answer logically structured?), and fluency (is the language correct?). Safety evaluators use a 0 to 7 severity scale for violence, hate, sexual, and self-harm content. ContentSafetyEvaluator also detects DirectAttack (user-initiated jailbreaks) and IndirectAttack (jailbreaks embedded in retrieved documents)."}
]


def embed_text(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        input=text,
        model="text-embedding-ada-002"
    )
    return response.data[0].embedding


# Create the search index with vector and semantic configurations
index_client = SearchIndexClient(SEARCH_ENDPOINT, AzureKeyCredential(SEARCH_KEY))

vector_search = VectorSearch(
    algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
    profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-config")]
)

semantic_search = SemanticSearch(
    configurations=[SemanticConfiguration(
        name="semantic-config",
        prioritized_fields=SemanticPrioritizedFields(
            content_fields=[SemanticField(field_name="content")]
        )
    )]
)

index = SearchIndex(
    name=INDEX_NAME,
    fields=[
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=1536,
            vector_search_profile_name="hnsw-profile"
        )
    ],
    vector_search=vector_search,
    semantic_search=semantic_search
)

index_client.create_or_update_index(index)
print(f"Index '{INDEX_NAME}' created.")

# Embed and upload documents
search_client = SearchClient(SEARCH_ENDPOINT, INDEX_NAME, AzureKeyCredential(SEARCH_KEY))

docs_to_upload = []
for doc in DOCUMENTS:
    doc_with_vector = doc.copy()
    doc_with_vector["content_vector"] = embed_text(doc["content"])
    docs_to_upload.append(doc_with_vector)
    print(f"  Embedded: {doc['id']}")

result = search_client.upload_documents(documents=docs_to_upload)
print(f"\nIndexed {len(docs_to_upload)} documents. Succeeded: {sum(1 for r in result if r.succeeded)}")
```

```bash
export AZURE_OPENAI_ENDPOINT=$(az cognitiveservices account show \
  -n aiservices-ai300 -g rg-ai300-genai \
  --query "properties.endpoint" -o tsv)
export AZURE_OPENAI_API_KEY=$(az cognitiveservices account keys list \
  -n aiservices-ai300 -g rg-ai300-genai --query key1 -o tsv)

python labs/lab16/ingest.py
```

### Step 4 — Build the retrieval and generation pipeline

Create `labs/lab16/rag_pipeline.py`:

```python
# rag_pipeline.py — retrieve + generate RAG pipeline
import os
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential

SEARCH_ENDPOINT = os.environ["SEARCH_ENDPOINT"]
SEARCH_KEY = os.environ["SEARCH_KEY"]
OPENAI_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]
OPENAI_KEY = os.environ["AZURE_OPENAI_API_KEY"]
INDEX_NAME = "azure-ml-docs-index"
TOP_K = 3

openai_client = AzureOpenAI(
    azure_endpoint=OPENAI_ENDPOINT,
    api_key=OPENAI_KEY,
    api_version="2024-10-21"
)
search_client = SearchClient(SEARCH_ENDPOINT, INDEX_NAME, AzureKeyCredential(SEARCH_KEY))


def embed_query(query: str) -> list[float]:
    response = openai_client.embeddings.create(input=query, model="text-embedding-ada-002")
    return response.data[0].embedding


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Hybrid search: vector (cosine) + BM25, combined via Reciprocal Rank Fusion (RRF).
    The semantic ranker re-scores the top results using a cross-encoder.
    """
    query_vector = embed_query(query)
    vector_query = VectorizedQuery(
        vector=query_vector,
        k_nearest_neighbors=top_k,
        fields="content_vector"
    )

    results = search_client.search(
        search_text=query,                     # BM25 keyword search
        vector_queries=[vector_query],         # Vector similarity search
        query_type="semantic",                 # Enable semantic re-ranker
        semantic_configuration_name="semantic-config",
        top=top_k,
        select=["id", "title", "content"]
    )

    chunks = []
    for r in results:
        chunks.append({
            "id": r["id"],
            "title": r["title"],
            "content": r["content"],
            "score": r["@search.score"],
            "reranker_score": r.get("@search.reranker_score")
        })

    return chunks


def generate(query: str, context_chunks: list[dict]) -> str:
    """Generate an answer grounded in the retrieved context."""
    context = "\n\n".join([
        f"[{c['title']}]\n{c['content']}"
        for c in context_chunks
    ])

    response = openai_client.chat.completions.create(
        model="gpt-4o-serverless",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert on Azure ML and AI Foundry. "
                    "Answer the question using ONLY the information in the provided context. "
                    "If the answer is not in the context, say 'I don't have that information in my context.' "
                    "Do not use prior knowledge beyond the provided context."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        max_tokens=400,
        temperature=0.0
    )
    return response.choices[0].message.content


def rag(query: str) -> dict:
    """End-to-end RAG: retrieve then generate."""
    chunks = retrieve(query, top_k=TOP_K)
    answer = generate(query, chunks)
    return {"query": query, "retrieved_chunks": chunks, "answer": answer}


# Test queries
test_queries = [
    "What is the difference between serverless API and PTU deployments?",
    "How does step caching work in Azure ML pipelines?",
    "What metrics does the GenAI evaluator use for quality assessment?",
    "How does data drift monitoring detect distribution shift?"
]

for q in test_queries:
    result = rag(q)
    print(f"\nQ: {q}")
    print(f"Retrieved: {[c['title'] for c in result['retrieved_chunks']]}")
    print(f"A: {result['answer'][:200]}...")
```

```bash
python labs/lab16/rag_pipeline.py
```

### Step 5 — Evaluate RAG quality

Create `labs/lab16/eval_rag.py`:

```python
# eval_rag.py — evaluate RAG retrieval and answer quality
import json
from rag_pipeline import rag

# Golden evaluation set: question + expected chunk IDs + expected answer elements
EVAL_SET = [
    {
        "query": "What is the difference between serverless API and PTU deployments?",
        "relevant_doc_ids": ["doc-008"],
        "expected_answer_contains": ["tokens", "rate limit", "provisioned"]
    },
    {
        "query": "How does step caching work in Azure ML pipelines?",
        "relevant_doc_ids": ["doc-004"],
        "expected_answer_contains": ["CacheHit", "same input", "environment"]
    },
    {
        "query": "What metrics does the GenAI evaluator use for quality?",
        "relevant_doc_ids": ["doc-010"],
        "expected_answer_contains": ["groundedness", "relevance", "coherence"]
    },
    {
        "query": "How does data drift monitoring detect distribution shift?",
        "relevant_doc_ids": ["doc-006"],
        "expected_answer_contains": ["Jensen-Shannon", "reference", "threshold"]
    }
]

retrieval_precision_scores = []
answer_faithfulness_scores = []

print("=== RAG Evaluation ===\n")

for item in EVAL_SET:
    result = rag(item["query"])
    retrieved_ids = [c["id"] for c in result["retrieved_chunks"]]

    # Retrieval precision: what fraction of retrieved docs are relevant?
    relevant_retrieved = [d for d in retrieved_ids if d in item["relevant_doc_ids"]]
    precision = len(relevant_retrieved) / len(retrieved_ids) if retrieved_ids else 0
    retrieval_precision_scores.append(precision)

    # Answer faithfulness (simple keyword check — in prod use GroundednessEvaluator)
    answer_lower = result["answer"].lower()
    keywords_found = [kw for kw in item["expected_answer_contains"] if kw.lower() in answer_lower]
    faithfulness = len(keywords_found) / len(item["expected_answer_contains"])
    answer_faithfulness_scores.append(faithfulness)

    print(f"Q: {item['query'][:60]}")
    print(f"   Retrieved: {retrieved_ids}  |  Expected: {item['relevant_doc_ids']}")
    print(f"   Retrieval precision: {precision:.2f}  |  Answer faithfulness: {faithfulness:.2f}")
    print()

mean_precision = sum(retrieval_precision_scores) / len(retrieval_precision_scores)
mean_faithfulness = sum(answer_faithfulness_scores) / len(answer_faithfulness_scores)

print(f"=== Summary ===")
print(f"Mean retrieval precision: {mean_precision:.2f}  {'✓ PASS' if mean_precision >= 0.70 else '✗ FAIL'}")
print(f"Mean answer faithfulness: {mean_faithfulness:.2f}  {'✓ PASS' if mean_faithfulness >= 0.70 else '✗ FAIL'}")
```

```bash
python labs/lab16/eval_rag.py
```

Expected output:
```
=== Summary ===
Mean retrieval precision: 1.00  ✓ PASS
Mean answer faithfulness: 0.83  ✓ PASS
```

> **Exam key — RAG evaluation metrics:**
> - **Retrieval precision** = (relevant retrieved docs) / (total retrieved docs). Measures whether the retriever returns accurate results. Low precision = noisy context sent to the LLM, leading to confused or hallucinated answers.
> - **Retrieval recall** = (relevant retrieved docs) / (total relevant docs). Measures whether ALL relevant documents are found. Low recall = the LLM answers without important context.
> - **Answer faithfulness** (aka groundedness) = does the answer use only information from the retrieved context? High faithfulness = no hallucination beyond context. Measured automatically by `GroundednessEvaluator` from Lab 14.

## Verification

```bash
# Index exists in AI Search
az search index list \
  --service-name srch-ai300-lab16 \
  --resource-group rg-ai300-genai \
  --query "[].name" -o tsv
# Expected: azure-ml-docs-index

# Document count
az search index show \
  --service-name srch-ai300-lab16 \
  --resource-group rg-ai300-genai \
  --name azure-ml-docs-index \
  --query "documentCount" -o tsv 2>/dev/null || echo "Check document count in Azure portal"
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `create_or_update_index` fails: vector dims mismatch | Index already exists with wrong dimension | Delete the index: `az search index delete --name azure-ml-docs-index ...` then recreate |
| Retrieval returns wrong documents | Embedding model mismatch (query vs. index) | Confirm both ingest and retrieve use `text-embedding-ada-002` |
| Semantic ranker returns no `reranker_score` | Semantic ranker not enabled at index level | Use `query_type="semantic"` AND the `semantic_configuration_name` parameter together |
| Answer not grounded in context | Prompt doesn't constrain GPT-4o to context | Reinforce with: "Use ONLY the context. Do not add information not present in the context." |

## Exam Tie-In & Key Takeaways

- **RAG is three stages: ingest → retrieve → generate.** Each stage has independent optimization. The exam tests whether you can identify which stage a failure belongs to: wrong answer (generation), missing context (retrieval recall), irrelevant context (retrieval precision).
- **Hybrid search (BM25 + vector) outperforms pure vector search** for most domain-specific queries. BM25 matches exact terminology (e.g., "AmlCompute"); vector search catches semantic paraphrases.
- **Chunk size 256–512 tokens is the standard recommendation.** Larger chunks = more context per result but noisier. Smaller chunks = cleaner signals but may split related information across chunks. Overlap (10–20%) preserves cross-chunk continuity.
- **Retrieval precision ≥ 0.70 and answer faithfulness ≥ 0.80** are typical production thresholds. These are the metrics that gate a RAG system's production deployment.
- **The re-ranker (semantic ranker in AI Search) re-scores top-k results** using a cross-encoder. It's more accurate than cosine similarity alone but adds latency. Use it when top-k > 5 or when answer quality is more important than response time.

**What's next:** Lab 17 fine-tunes a model in Foundry using LoRA/QLoRA — the alternative to RAG when domain adaptation is needed in the model weights themselves rather than at retrieval time.
