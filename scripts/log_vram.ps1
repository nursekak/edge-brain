# Sample GPU memory while a training run is in progress.
# This does not attach to the trainer and does not change hyperparameters.
param(
    [string]$Output = "experiments\detection\visdrone_yolo11n_baseline\vram_samples.csv",
    [int]$IntervalSec = 30,
    [int]$ParentPid = 0
)

$directory = Split-Path -Parent $Output
if ($directory) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}
if (-not (Test-Path $Output)) {
    "timestamp,gpu_util_pct,memory_used_mib,memory_total_mib,power_w" | Set-Content -Encoding utf8 $Output
}

while ($true) {
    if ($ParentPid -gt 0 -and -not (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue)) {
        break
    }
    $row = nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits
    $parts = $row.Split(",") | ForEach-Object { $_.Trim() }
    $stamp = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK")
    "$stamp,$($parts[0]),$($parts[1]),$($parts[2]),$($parts[3])" | Add-Content -Encoding utf8 $Output
    Start-Sleep -Seconds $IntervalSec
}
