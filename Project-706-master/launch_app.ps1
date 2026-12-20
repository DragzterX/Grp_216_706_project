param(
    [switch]$Smoke,
    [switch]$CheckOnly,
    [string]$Video = "",
    [string]$Model = "",
    [double]$Duration = 5.0,
    [string]$Screenshot = "",
    [switch]$Grid
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $RepoDir ".venv\Scripts\python.exe"
$MainPy = Join-Path $RepoDir "main.py"

if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment not found: $VenvPy. See README.md for setup."
    exit 1
}

if (-not (Test-Path $MainPy)) {
    Write-Error "Entry point not found: $MainPy"
    exit 1
}

if ($CheckOnly) {
    $ModelsDir = Join-Path $RepoDir "data\models"
    $SamplesDir = Join-Path $RepoDir "data\samples"
    Write-Host "OK: python=$VenvPy"
    Write-Host "OK: main=$MainPy"
    Write-Host ("OK: models_dir={0} (exists={1})" -f $ModelsDir, (Test-Path $ModelsDir))
    Write-Host ("OK: samples_dir={0} (exists={1})" -f $SamplesDir, (Test-Path $SamplesDir))
    exit 0
}

$ArgsList = @($MainPy)
if ($Smoke) {
    $ArgsList += "--smoke"
    if (-not $Video) {
        $Video = Join-Path $RepoDir "data\samples\sample1.mp4"
    }
    $ArgsList += @("--duration", "$Duration")
}
if ($Video) { $ArgsList += @("--video", $Video) }
if ($Model) { $ArgsList += @("--model", $Model) }
if ($Screenshot) { $ArgsList += @("--screenshot", $Screenshot) }
if ($Grid) { $ArgsList += "--grid" }

Push-Location $RepoDir
try {
    & $VenvPy @ArgsList
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
