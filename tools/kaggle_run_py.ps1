# ==============================================================================
# tools/kaggle_run_py.ps1 — Native Python GPU/CPU Kernel Runner on Kaggle Cloud
# Proyek    : KAGGLE_AUTO_WIN (Praktikum Sains Data STA1581 — PRD v6.0)
# Fungsi    : Mengunggah skrip Python murni ke Kaggle Private Kernel via REST API
#             (GPU/CPU ready, 100% Parquet Output, ZERO R-bootstrap overhead).
# Catatan   : STRICTLY NON-SUBMISSION! Tidak pernah mengirim ke kompetisi Kaggle.
# ==============================================================================

param(
    [Parameter(Mandatory=$true)]
    [string]$ScriptPath,

    [Parameter(Mandatory=$true)]
    [string]$KernelSlug,

    [Parameter(Mandatory=$true)]
    [string]$Title,

    $EnableGpu = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if ($Title.Length -gt 50) {
    Write-Error "Title melebihi batas 50 karakter Kaggle API ($($Title.Length) chars): '$Title'"
    exit 1
}

$KaggleUsername  = ""
$KaggleKey       = ""
$CompetitionSlug = ""
$EnvFile = Join-Path $RepoRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match "^\s*KAGGLE_USERNAME=(.*)$")  { $KaggleUsername  = $matches[1].Trim().Trim('"').Trim("'") }
        if ($_ -match "^\s*KAGGLE_KEY=(.*)$")       { $KaggleKey       = $matches[1].Trim().Trim('"').Trim("'") }
        if ($_ -match "^\s*COMPETITION_SLUG=(.*)$") { $CompetitionSlug = $matches[1].Trim().Trim('"').Trim("'") }
    }
}

$KaggleJsonPath = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
if ((Test-Path $KaggleJsonPath) -and ([string]::IsNullOrWhiteSpace($KaggleUsername) -or [string]::IsNullOrWhiteSpace($KaggleKey))) {
    $kj = Get-Content $KaggleJsonPath -Raw | ConvertFrom-Json
    $KaggleUsername = $kj.username
    $KaggleKey      = $kj.key
}

if ([string]::IsNullOrWhiteSpace($KaggleUsername) -or [string]::IsNullOrWhiteSpace($KaggleKey) -or [string]::IsNullOrWhiteSpace($CompetitionSlug)) {
    Write-Error "KAGGLE_USERNAME, KAGGLE_KEY, dan COMPETITION_SLUG wajib diatur di .env atau ~/.kaggle/kaggle.json."
    exit 1
}

if (-not (Test-Path $ScriptPath)) {
    Write-Error "File skrip Python tidak ditemukan: $ScriptPath"
    exit 1
}

$absScriptPath = (Resolve-Path $ScriptPath).Path
$pyCode        = [System.IO.File]::ReadAllText($absScriptPath, [System.Text.Encoding]::UTF8)

$pair = "${KaggleUsername}:${KaggleKey}"
$b64  = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes($pair))
$headers = @{
    Authorization  = "Basic $b64"
    "Content-Type" = "application/json; charset=utf-8"
}

$useGpu = [bool]($EnableGpu -match '(?i)true|1')
$payload = @{
    slug                   = "$KaggleUsername/$KernelSlug"
    newTitle               = $Title
    text                   = $pyCode
    language               = "python"
    kernelType             = "script"
    isPrivate              = $true
    enableGpu              = $useGpu
    enableTpu              = $false
    enableInternet         = $true
    datasetDataSources     = @()
    competitionDataSources = @($CompetitionSlug)
    kernelDataSources      = @()
    categoryIds            = @()
} | ConvertTo-Json -Depth 4 -Compress
$bodyBytes = [System.Text.Encoding]::UTF8.GetBytes($payload)

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  KAGGLE CLOUD NATIVE PYTHON RUNNER (PRIVATE | GPU=$useGpu)" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Script Lokal : $ScriptPath"
Write-Host "  Target Kernel: $KaggleUsername/$KernelSlug"
Write-Host "  Title        : $Title ($($Title.Length)/50 chars)"
Write-Host "  Kompetisi    : $CompetitionSlug (NON-SUBMISSION)"

try {
    $resp = Invoke-RestMethod -Uri "https://www.kaggle.com/api/v1/kernels/push" -Headers $headers -Method Post -Body $bodyBytes
} catch {
    $errBody = ""
    if ($_.Exception.Response) {
        $sr = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
        $errBody = $sr.ReadToEnd()
    }
    Write-Host "[ERROR] Kaggle API Push Gagal: $($_.Exception.Message)" -ForegroundColor Red
    if ($errBody) { Write-Host "[ERROR-BODY] $errBody" -ForegroundColor Yellow }
    exit 1
}

Write-Host "[OK] Respon API Kaggle Push:" -ForegroundColor Green
Write-Host ($resp | ConvertTo-Json -Depth 4) -ForegroundColor Yellow
Write-Host "     Gunakan tools/kaggle_pull.ps1 -KernelSlug '$KernelSlug' untuk cek status & unduh .parquet." -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
