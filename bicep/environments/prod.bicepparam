// Prod environment parameters (reference architecture — not deployed in labs)
using '../main.bicep'

param environmentName       = 'prod'
param baseName              = 'ai300'
param computeInstanceSize   = 'Standard_DS3_v2'
param computeClusterSize    = 'Standard_NC24rs_v3'
param computeClusterMaxNodes = 16
