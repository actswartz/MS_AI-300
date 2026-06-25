// Dev environment parameters for AI-300 lab
// Usage: az deployment group create --parameters bicep/environments/dev.bicepparam

using '../main.bicep'

param environmentName       = 'dev'
param baseName              = 'ai300'
param computeInstanceSize   = 'Standard_DS3_v2'
param computeClusterSize    = 'Standard_NC6s_v3'
param computeClusterMaxNodes = 2
