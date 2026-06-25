// AI-300 Lab Environment — Main Deployment
// Deploys: Resource Group resources for Azure ML workspace + compute + Key Vault
// Usage:
//   az deployment group create \
//     --resource-group rg-ai300-lab \
//     --template-file bicep/main.bicep \
//     --parameters bicep/environments/dev.bicepparam

targetScope = 'resourceGroup'

@description('Environment name: dev, staging, prod')
param environmentName string = 'dev'

@description('Azure region for all resources')
param location string = resourceGroup().location

@description('Base name for all resources (prefix)')
param baseName string = 'ai300'

@description('VM size for compute instance (interactive dev)')
param computeInstanceSize string = 'Standard_DS3_v2'

@description('VM size for compute cluster (training jobs)')
param computeClusterSize string = 'Standard_NC6s_v3'

@description('Max nodes for the compute cluster')
param computeClusterMaxNodes int = 4

// ── Resource names ──────────────────────────────────────────────────────────
var suffix       = '${baseName}-${environmentName}'
var workspaceName = 'mlw-${suffix}'
var storageName   = toLower(replace('st${suffix}', '-', ''))
var kvName        = 'kv-${suffix}'
var acrName       = toLower(replace('cr${suffix}', '-', ''))

// ── Storage Account ──────────────────────────────────────────────────────────
module storage 'modules/storage.bicep' = {
  name: 'storage'
  params: {
    name:        storageName
    location:    location
    environment: environmentName
  }
}

// ── Key Vault ────────────────────────────────────────────────────────────────
module keyvault 'modules/keyvault.bicep' = {
  name: 'keyvault'
  params: {
    name:        kvName
    location:    location
    environment: environmentName
  }
}

// ── Azure ML Workspace ───────────────────────────────────────────────────────
module workspace 'modules/workspace.bicep' = {
  name: 'workspace'
  params: {
    name:             workspaceName
    location:         location
    environment:      environmentName
    storageAccountId: storage.outputs.storageId
    keyVaultId:       keyvault.outputs.keyVaultId
    acrName:          acrName
  }
}

// ── Compute ──────────────────────────────────────────────────────────────────
module compute 'modules/compute.bicep' = {
  name: 'compute'
  dependsOn: [ workspace ]
  params: {
    workspaceName:      workspaceName
    location:           location
    instanceVmSize:     computeInstanceSize
    clusterVmSize:      computeClusterSize
    clusterMaxNodes:    computeClusterMaxNodes
  }
}

// ── Outputs ──────────────────────────────────────────────────────────────────
output workspaceName string = workspaceName
output workspaceId   string = workspace.outputs.workspaceId
output resourceGroup string = resourceGroup().name
output location      string = location
