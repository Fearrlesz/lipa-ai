param(
    [string]$MetricsFile = "C:\ai-finetune\train_metrics.jsonl",
    [double]$IntervalSeconds = 1.5
)

# Живой монитор обучения: GPU (nvidia-smi) + новые строки train_metrics.jsonl.
# Запуск во втором окне PowerShell:
#   powershell -ExecutionPolicy Bypass -File C:\ai-finetune\monitor.ps1
# Выход: Ctrl+C.

$ErrorActionPreference = "SilentlyContinue"
$seen = 0
Write-Host "Мониторинг запущен. Метрики: $MetricsFile"
Write-Host "Ctrl+C — выход.`n"

while ($true) {
    $stamp = Get-Date -Format "HH:mm:ss"

    if (Test-Path $MetricsFile) {
        $lines = @(Get-Content $MetricsFile -Encoding UTF8 | Where-Object { $_.Trim() -ne "" })
        if ($lines.Count -lt $seen) { $seen = 0 }  # файл перезаписан новым запуском
        while ($seen -lt $lines.Count) {
            $line = $lines[$seen]
            try {
                $m = $line | ConvertFrom-Json
                if ($m.event -eq "checkpoint") {
                    Write-Host "[$stamp] ЧЕКПОИНТ  step $($m.step)  epoch=$($m.epoch)  $($m.checkpoint)" -ForegroundColor Cyan
                } elseif ($m.event -eq "resume") {
                    Write-Host "[$stamp] ПРОДОЛЖЕНИЕ  step $($m.step)" -ForegroundColor Cyan
                } elseif ($m.phase -eq "eval") {
                    $parts = @("step $($m.step)/$($m.total_steps)", "eval_loss=$($m.eval_loss)")
                    if ($null -ne $m.eval_token_accuracy) { $parts += "eval_tok_acc=$($m.eval_token_accuracy)" }
                    if ($null -ne $m.vram_alloc_gb) { $parts += "VRAM=$($m.vram_alloc_gb)GB (peak $($m.vram_peak_gb)GB)" }
                    if ($null -ne $m.elapsed_sec) { $parts += "t=$($m.elapsed_sec)s" }
                    Write-Host "[$stamp] ВАЛИДАЦИЯ  $($parts -join '  ')" -ForegroundColor Yellow
                } else {
                    $parts = @("step $($m.step)/$($m.total_steps)", "loss=$($m.loss)")
                    if ($null -ne $m.grad_norm) { $parts += "grad_norm=$($m.grad_norm)" }
                    if ($null -ne $m.lr) { $parts += "lr=$($m.lr)" }
                    if ($null -ne $m.token_accuracy) { $parts += "tok_acc=$($m.token_accuracy)" }
                    if ($null -ne $m.vram_alloc_gb) { $parts += "VRAM=$($m.vram_alloc_gb)GB (peak $($m.vram_peak_gb)GB)" }
                    if ($null -ne $m.elapsed_sec) { $parts += "t=$($m.elapsed_sec)s" }
                    Write-Host "[$stamp] ОБУЧЕНИЕ  $($parts -join '  ')" -ForegroundColor Green
                }
            } catch {
                Write-Host "[$stamp] METRIC  $line"
            }
            $seen++
        }
    }

    $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null
    if ($gpu) {
        $v = $gpu.Trim() -split ',\s*'
        Write-Host "[$stamp] GPU  util=$($v[0])%  VRAM=$($v[1])/$($v[2]) MiB  temp=$($v[3])C  power=$($v[4])W" -ForegroundColor DarkGray
    }

    Start-Sleep -Milliseconds ([int]($IntervalSeconds * 1000))
}
