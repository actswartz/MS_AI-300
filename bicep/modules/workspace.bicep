// Module: Azure Machine Learning Workspace
// Lab 01 — AI-300 exam topic: D1.1 Create and manage a workspace

@description('Name of the Azure ML workspace')
param name string

@description('Azure region')
param location string

@description('Environment tag')
param environment string

@description('Resource ID of the associated storage account')
param storageAccountId string

@description('Resource ID of the associated Key Vault')
param keyVaultId string

@description('Name for the associated Azure Container Registry (created here)')
param acrName string

// Container Registry (required by workspace)
resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
  tags: { environment: environment, course: 'AI-300' }
}

// Application Insights (for experiment tracking)
resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'appi-${name}'
  location: location
  kind: 'web'
  properties: { Application_Type: 'web' }
  tags: { environment: environment, course: 'AI-300' }
}

// Azure ML Workspace
resource workspace 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: name
  location: location
  identity: {
    type: 'SystemAssigned'   // D1 exam topic: managed identity (no credentials in config)
  }
  properties: {
    friendlyName: 'AI-300 Lab Workspace (${environment})'
    storageAccount:     storageAccountId
    keyVault:           keyVaultId
    containerRegistry:  acr.id
    applicationInsights: appInsights.id
    publicNetworkAccess: 'Enabled'  // Labs use public access; production would set 'Disabled'
  }
  tags: { environment: environment, course: 'AI-300' }
}

// ── Outputs ──────────────────────────────────────────────────────────────────
output workspaceId   string = workspace.id
output workspaceName string = workspace.name
output principalId   string = workspace.identity.principalId  // needed for RBAC assignments
