# Start the llama.cpp OpenAI-compatible server used in LR1.
# Usage:
#   .\scripts\start_server.ps1 -Slots 1 -Port 8080     # experiments 1-2
#   .\scripts\start_server.ps1 -Slots 4 -Port 8080     # experiment 3
param(
    [int]$Slots = 1,
    [int]$Port = 8080,
    [string]$Server = $env:LLAMA_SERVER,
    [string]$Model = $env:LLAMA_MODEL
)
$ErrorActionPreference = "Stop"
if (-not $Server) { $Server = "D:\鏂板缓鏂囦欢澶筡_tools\llama\pkg\llama-server.exe" }
if (-not $Model)  { $Model  = "D:\鏂板缓鏂囦欢澶筡_tools\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" }

# One slot: 8192 tokens (experiments 1-2 use prompts up to 4096).
# Four slots: 2048 tokens per slot, i.e. 8192 in total. 16384 (4 x 4096) does not
# fit into the 4 GB of the RTX 3050: the KV cache allocation fails with cudaMalloc
# out of memory, see server/server_np4.log.
if ($Slots -le 1) { $ctx = 8192 } else { $ctx = 2048 * $Slots }

$logDir = Join-Path $PSScriptRoot "..\server"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "server_np$Slots.log"

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 3

$serverArgs = @(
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
Write-Host "starting: $Server"
Write-Host ($serverArgs -join " ")
Start-Process -FilePath $Server -ArgumentList $serverArgs `
    -RedirectStandardOutput "$log.out" -RedirectStandardError $log -WindowStyle Hidden

$up = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 3 -UseBasicParsing
        if ($r.StatusCode -eq 200) { $up = $true; Write-Host "server is up on port $Port"; break }
    } catch { }
}
if (-not $up) { Write-Host "server did not come up, see $log" }
Select-String -Path $log -Pattern "common_memory_breakdown|n_ctx_slot|offloaded" | ForEach-Object { $_.Line }
