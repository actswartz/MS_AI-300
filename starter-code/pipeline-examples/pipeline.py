"""
Lab 03 Starter: Azure ML Pipeline with Components
AI-300 Exam Domain 2 — D2.1 Implement training pipelines

Demonstrates:
- CommandComponent definition
- Pipeline with sequential steps via data dependencies
- Output caching (D2.1 exam topic)
- Submitting the pipeline as a job

Prerequisites:
    pip install azure-ai-ml azure-identity
    az login
"""

from azure.ai.ml import MLClient, Input, Output
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import CommandComponent, Environment, BuildContext
from azure.identity import DefaultAzureCredential

# ── Connect to workspace ──────────────────────────────────────────────────────
ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id="<YOUR_SUBSCRIPTION_ID>",   # replace
    resource_group_name="rg-ai300-lab",
    workspace_name="mlw-ai300-dev",
)

# ── Define reusable components (D1.2 exam topic) ──────────────────────────────
# Components are versioned, shareable pipeline steps.

prep_component = CommandComponent(
    name="data_prep",
    version="1",
    display_name="Data Preparation",
    description="Clean and split raw data into train/test sets",
    inputs={
        "raw_data": {"type": "uri_folder", "description": "Raw CSV data folder"},
        "test_split": {"type": "number", "default": 0.2},
    },
    outputs={
        "train_data": {"type": "uri_folder"},
        "test_data":  {"type": "uri_folder"},
    },
    environment="azureml://registries/azureml/environments/sklearn-1.5/labels/latest",
    command="python prep.py --raw_data ${{inputs.raw_data}} --test_split ${{inputs.test_split}} "
            "--train_data ${{outputs.train_data}} --test_data ${{outputs.test_data}}",
)

train_component = CommandComponent(
    name="model_training",
    version="1",
    display_name="Model Training",
    description="Train a classifier with MLflow tracking",
    inputs={
        "train_data":    {"type": "uri_folder"},
        "n_estimators":  {"type": "integer", "default": 100},
        "max_depth":     {"type": "integer", "default": 5},
    },
    outputs={
        "model_output": {"type": "mlflow_model"},
    },
    environment="azureml://registries/azureml/environments/sklearn-1.5/labels/latest",
    command="python train_with_mlflow.py --data_path ${{inputs.train_data}}/data.csv "
            "--n_estimators ${{inputs.n_estimators}} --max_depth ${{inputs.max_depth}}",
)

eval_component = CommandComponent(
    name="model_evaluation",
    version="1",
    display_name="Model Evaluation",
    description="Evaluate model; gate promotion on accuracy threshold",
    inputs={
        "model_input": {"type": "mlflow_model"},
        "test_data":   {"type": "uri_folder"},
        "min_accuracy": {"type": "number", "default": 0.80},
    },
    outputs={
        "eval_output": {"type": "uri_folder"},
    },
    environment="azureml://registries/azureml/environments/sklearn-1.5/labels/latest",
    command="python evaluate.py --model_input ${{inputs.model_input}} "
            "--test_data ${{inputs.test_data}} --min_accuracy ${{inputs.min_accuracy}} "
            "--eval_output ${{outputs.eval_output}}",
)

# ── Pipeline definition ───────────────────────────────────────────────────────
# Steps execute sequentially because each step's output feeds the next step's input.
# This is how Azure ML infers execution order (no explicit dependency graph needed).

@pipeline(
    display_name="AI-300 Lab 03 — Training Pipeline",
    description="Prep → Train → Evaluate pipeline with MLflow tracking",
    compute="gpu-cluster-01",
)
def training_pipeline(raw_data_path: str, n_estimators: int = 100, max_depth: int = 5):

    prep_step = prep_component(
        raw_data=Input(type="uri_folder", path=raw_data_path),
        test_split=0.2,
    )
    # D2.1 exam: pipeline step output caching — same inputs → skip rerun
    prep_step.settings.cache = True

    train_step = train_component(
        train_data=prep_step.outputs.train_data,  # data dependency → sequential order
        n_estimators=n_estimators,
        max_depth=max_depth,
    )

    eval_step = eval_component(
        model_input=train_step.outputs.model_output,
        test_data=prep_step.outputs.test_data,
        min_accuracy=0.80,
    )

    return {
        "trained_model": train_step.outputs.model_output,
        "eval_results":  eval_step.outputs.eval_output,
    }


# ── Submit ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pipeline_job = training_pipeline(
        raw_data_path="azureml://datastores/workspaceblobstore/paths/training-data/",
    )
    submitted_job = ml_client.jobs.create_or_update(pipeline_job)
    print(f"Pipeline job submitted: {submitted_job.name}")
    print(f"Studio URL: {submitted_job.studio_url}")
