$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$ErrorActionPreference = 'Stop'

Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue

$python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "Missing virtual environment Python: $python"
    exit 1
}

& $python 'scripts\01_prepare_data.py'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python 'scripts\02_extract_features.py'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python 'scripts\03_train_vocoder.py' --steps 200000 --batch-size 16 --seg-frames 32 --gan-warmup 0 --val-every 2000 --save-every 2000 --auto-resume
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

exit 0
