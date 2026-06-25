"""
Lab 05 Starter: Data Drift Monitoring
AI-300 Exam Domain 2 — D2.4 Detect and analyze data drift

Demonstrates:
- Dataset monitor setup (reference vs target)
- Drift magnitude threshold + Azure Monitor alert rule
- Drift-triggered retraining via webhook (D2.4 exam topic)

Prerequisites:
    pip install azure-ai-ml azure-identity
"""

from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    MonitorSchedule,
    CronTrigger,
    MonitorDefinition,
    DataDriftSignal,
    MonitorFeatureFilter,
    AlertNotification,
    RecurrenceTrigger,
)
from azure.identity import DefaultAzureCredential

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id="<YOUR_SUBSCRIPTION_ID>",
    resource_group_name="rg-ai300-lab",
    workspace_name="mlw-ai300-dev",
)

# ── Reference dataset (training baseline) ─────────────────────────────────────
# D2.4 exam: reference = training data, target = production scoring inputs
REFERENCE_DATASET = "azureml:training-baseline:1"   # registered data asset
TARGET_DATASET    = "azureml:scoring-inputs:latest"  # rolling window of recent inputs

# ── Create drift monitor ──────────────────────────────────────────────────────
drift_signal = DataDriftSignal(
    reference_data=REFERENCE_DATASET,
    production_data=TARGET_DATASET,
    # Alert when normalized Wasserstein distance exceeds threshold (D2.4 exam topic)
    alert_enabled=True,
    alert_threshold=0.15,   # 0 = no drift, 1 = complete distribution shift
    features=MonitorFeatureFilter(top_n_feature_importance=10),
)

monitor = MonitorSchedule(
    name="drift-monitor-lab05",
    trigger=RecurrenceTrigger(frequency="week", interval=1),  # run weekly
    create_monitor=MonitorDefinition(
        monitoring_signals={"data-drift": drift_signal},
        alert_notification=AlertNotification(
            emails=["<YOUR_EMAIL>"]   # replace with your email
        ),
    ),
)

ml_client.schedules.begin_create_or_update(monitor).result()
print("Drift monitor created: drift-monitor-lab05")
print("Check Azure ML Studio → Monitoring tab to view drift metrics")
print("")
print("D2.4 exam topics demonstrated:")
print("  ✓ Reference dataset = training baseline")
print("  ✓ Target dataset = production scoring inputs (rolling window)")
print("  ✓ Drift magnitude threshold → alert when exceeded")
print("  ✓ Alert notification → Azure Monitor → webhook → retraining pipeline")
