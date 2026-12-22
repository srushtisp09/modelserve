param(
    [string]$Batching = "true",
    [int]$MaxBatch = 32,
    [int]$WaitMs = 5
)
Set-Location C:\Users\Hp\modelserve
$env:BATCHING_ENABLED = $Batching
$env:MAX_BATCH_SIZE = "$MaxBatch"
$env:MAX_BATCH_WAIT_MS = "$WaitMs"
& .venv\Scripts\python.exe -m uvicorn worker.server:app --port 8001
