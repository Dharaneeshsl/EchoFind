# Train EchoFind, then build the index, benchmark retrieval, and run the genre probe.
# Re-run the same command to resume after an interruption.
#   powershell -ExecutionPolicy Bypass -File train_all.ps1 [-CheckOnly] [-RunName simclr-b128] [-Epochs 100]
param([string]$RunName = "simclr-b128", [int]$Epochs = 100, [int]$Samples = 500, [switch]$CheckOnly)

Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot "data\python312\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

# Each run has its own folders, so checkpoints from earlier settings stay untouched.
$env:ECHOFIND_WEIGHTS_DIR = "weights/$RunName"
$env:ECHOFIND_RESULTS_DIR = "results/$RunName"
$env:PYTHONIOENCODING = "utf-8"

$trainArgs = @("-u", "start_training.py", "--require-cuda", "--epochs", $Epochs)
if ($CheckOnly) {
    & $python @trainArgs --check-only
    exit $LASTEXITCODE
}

# Prevent idle sleep while this window is running. Closing the lid can still suspend the laptop.
Add-Type -Namespace EchoFind -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[void][EchoFind.Power]::SetThreadExecutionState([uint32]2147483649)

$steps = @(
    @{ Name = "Training"; Args = $trainArgs },
    @{ Name = "Index"; Args = @("-u", "build_index.py") },
    @{ Name = "Benchmark"; Args = @("-u", "benchmark_retrieval.py", "--samples", $Samples) },
    @{ Name = "Genre probe"; Args = @("-u", "evaluate.py") }
)
foreach ($step in $steps) {
    Write-Host "`n== $($step.Name) =="
    $stepArgs = $step.Args
    & $python @stepArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$($step.Name) failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
}
Write-Host "`nFinished. Weights: $env:ECHOFIND_WEIGHTS_DIR  Results: $env:ECHOFIND_RESULTS_DIR"
