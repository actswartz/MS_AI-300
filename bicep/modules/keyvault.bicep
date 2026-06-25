// Module: Azure Key Vault (workspace secrets + CMK)
// AI-300 exam topic: D1.1 managed identity + secrets; D2.2 Key Vault for feature store

@description('Key Vault name')
param name string

@description('Azure region')
param location string

@description('Environment tag')
param environment string

resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: name
  location: location
  properties: {
    sku: { family: 'A', name: 'standard' }
    tenantId: subscription().tenantId
    enableRbacAuthorization: true    // D1 exam: RBAC on KV (not legacy access policies)
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
    enablePurgeProtection: environment == 'prod'  // prod only — required for CMK
    publicNetworkAccess: 'Enabled'   // set to 'Disabled' in private VNet labs
  }
  tags: { environment: environment, course: 'AI-300' }
}

output keyVaultId   string = kv.id
output keyVaultUri  string = kv.properties.vaultUri
output keyVaultName string = kv.name
