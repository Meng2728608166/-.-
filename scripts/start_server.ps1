# Start the llama.cpp OpenAI-compatible server used in LR1.
# All paths are derived from the script location, so the file stays pure ASCII
# and does not depend on how the local code page reads non-ASCII characters.
#
#   .\scripts\start_server.ps1 -Slots 1 -Port 8080     # experiments 1-2
#   .\scripts\start_server.ps1 -Slots 4 -Port 8080     # experiment 3
param(
    [int]$Slots = 1,
    [int]$Port = 8080,
    [string]$Server = $env:LLAMA_SERVER,
    [string]$Model = $env:LLAMA_MODEL
)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $repoRoot
$toolsRoot = Join-Path $workspaceRoot "_tools"
if (-not $Server) { $Server = Join-Path $toolsRoot "llama\pkg\llama-server.exe" }
if (-not $Model) { $Model = Join-Path $toolsRoot "models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" }

# One slot: 8192 tokens (experiments 1-2 use prompts up to 4096).
# Four slots: 2048 tokens per slot, i.e. 8192 in total. 16384 (4 x 4096) does
# not fit into the 4 GB of the RTX 3050: the KV cache allocation fails with
# cudaMalloc out of memory (see server/server_np4.log).
if ($Slots -le 1) { $ctx = 8192 } else { $ctx = 2048 * $Slots }

$outDir = Join-Path $repoRoot "server"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir "server_np$Slots.log"

Write-Host "server : $Server"
Write-Host "exists : $(Test-Path $Server)"
Write-Host "model  : $Model"
Write-Host "exists : $(Test-Path $Model)"
if (-not (Test-Path $Server)) { throw "llama-server not found at $Server" }
if (-not (Test-Path $Model)) { throw "model not found at $Model" }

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
Write-Host ("args   : " + ($serverArgs -join " "))

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $Server
$psi.Arguments = (($serverArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true
$proc = [System.Diagnostics.Process]::Start($psi)
$proc.BeginOutputReadLine()
$proc.BeginErrorReadLine()
Add-Content -Path $log -Value ("started pid " + $proc.Id) -Encoding ASCII
$errWriter = New-Object System.IO.StreamWriter($log, $true)
$proc.add_ErrorDataReceived({ param($s, $e) if ($e.Data) { $errWriter.WriteLine($e.Data); $errWriter.Flush() } })

$up = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 3 -UseBasicParsing
        if ($r.StatusCode -eq 200) { $up = $true; Write-Host "server is up on port $Port after $i s"; break }
    } catch { }
}
if (-not $up) { Write-Host "server did not come up, see $log"; exit 1 }
Get-Content $log | Select-String -Pattern "common_memory_breakdown|n_ctx_slot|offloaded" | ForEach-Object { $_.Line }
