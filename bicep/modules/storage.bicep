// Module: Storage Account (Azure ML default datastore)
// AI-300 exam topic: D1.1 Create and manage datastores

@description('Storage account name (globally unique, lowercase, no hyphens)')
param name string

@description('Azure region')
param location string

@description('Environment tag')
param environment string

resource storage 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: name
  location: location
  sku: { name: environment == 'prod' ? 'Standard_GRS' : 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    supportsHttpsTrafficOnly: true
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false  // D1 exam: no anonymous blob access
  }
  tags: { environment: environment, course: 'AI-300' }
}

// Blob container for training data
resource trainingDataContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storage.name}/default/training-data'
  properties: { publicAccess: 'None' }
}

output storageId   string = storage.id
output storageName string = storage.name
