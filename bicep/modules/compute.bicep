// Module: Azure ML Compute Instance + Compute Cluster
// Lab 02 — AI-300 exam topic: D1.1 Create and manage compute targets

@description('Name of the parent Azure ML workspace')
param workspaceName string

@description('Azure region')
param location string

@description('VM size for compute instance (interactive notebooks)')
param instanceVmSize string = 'Standard_DS3_v2'

@description('VM size for compute cluster (training jobs)')
param clusterVmSize string = 'Standard_NC6s_v3'

@description('Maximum nodes for the compute cluster')
param clusterMaxNodes int = 4

// Reference the existing workspace
resource workspace 'Microsoft.MachineLearningServices/workspaces@2024-04-01' existing = {
  name: workspaceName
}

// ── Compute Instance ─────────────────────────────────────────────────────────
// Single-node, always-on (or schedulable) VM for interactive notebook development
// D1 exam: compute instance vs compute cluster — instance for dev, cluster for training
resource computeInstance 'Microsoft.MachineLearningServices/workspaces/computes@2024-04-01' = {
  parent: workspace
  name: 'ci-dev-01'
  location: location
  properties: {
    computeType: 'ComputeInstance'
    properties: {
      vmSize: instanceVmSize
      // enableNodePublicIp: false  // set false for private VNet labs
    }
  }
}

// ── Compute Cluster ──────────────────────────────────────────────────────────
// Multi-node autoscaling cluster: scales to 0 when idle (cost control)
// D1 exam: spot instances (low-priority) reduce cost; require checkpointing
resource computeCluster 'Microsoft.MachineLearningServices/workspaces/computes@2024-04-01' = {
  parent: workspace
  name: 'gpu-cluster-01'
  location: location
  properties: {
    computeType: 'AmlCompute'
    properties: {
      vmSize: clusterVmSize
      vmPriority: 'LowPriority'   // spot pricing — jobs need checkpointing (D1 exam topic)
      scaleSettings: {
        minNodeCount: 0            // scale to zero when idle
        maxNodeCount: clusterMaxNodes
        nodeIdleTimeBeforeScaleDown: 'PT120S'
      }
    }
  }
}

// ── Outputs ──────────────────────────────────────────────────────────────────
output computeInstanceName string = computeInstance.name
output computeClusterName  string = computeCluster.name
