# Start the llama.cpp OpenAI-compatible server used in LR1.
# Usage:
#   .\scripts\start_server.ps1 -Slots 1 -Port 8080     # experiments 1-2
#   .\scripts\start_server.ps1 -Slots 4 -Port 8080     # experiment 3
param(
    [int]$Slots = 1,
    [int]$Port = 8080,
    [string]$Server = $env:LLAMA_SERVER,
    [string]$Model = $env:LLAMA_MODEL,
    [switch]$NoLog
)
$ErrorActionPreference = "Stop"
if (-not $Server) { $Server = "D:\新建文件夹\_tools\llama\pkg\llama-server.exe" }
if (-not $Model)  { $Model  = "D:\新建文件夹\_tools\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" }

# One slot: 8192 tokens (experiments 1-2 use prompts up to 4096).
# Four slots: 4096 tokens per slot, i.e. 16384 in total (experiment 3).
if ($Slots -le 1) { $ctx = 8192 } else { $ctx = 4096 * $Slots }
$logDir = Join-Path $PSScriptRoot "..\server"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "server_np$Slots.log"

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2

$args = @(
    "-m", $Model,
    "--alias", "qwen3-4b-instruct-2507-q4km",
    "-c", "$ctx",
    "-np", "$Slots",
    "-ngl", "99",
    "-fa", "on",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-t", "8",
    "--host", "127.0.0.1", "--port", "$Port",
    "--jinja", "--metrics", "-lv", "4"
)
Start-Process -FilePath $Server -ArgumentList $args -RedirectStandardOutput "$log.out" -RedirectStandardError $log -WindowStyle Hidden
Write-Host "starting: $Server $($args -join ' ')"
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 1
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 3 -UseBasicParsing
        if ($r.StatusCode -eq 200) { Write-Host "server is up on port $Port (log: $log)"; break }
    } catch { }
}
Select-String -Path $log -Pattern "KV cache|kv_size|n_ctx_slot|common_memory_breakdown" | ForEach-Object { $_.Line }
