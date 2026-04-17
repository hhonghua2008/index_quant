# Windows PowerShell deployment script
# Usage: powershell -ExecutionPolicy Bypass -File deploy.ps1 [env_name]
# Default env: pytorch_env
# Note: Huatai QMT client only supports Windows, service/huatai_trader.py must run on Windows

$ErrorActionPreference = "Stop"

# Default env name
$EnvName = if ($args.Count -gt 0) { $args[0] } else { "pytorch_env" }

# Script directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = $ScriptDir

Write-Host "=========================================="
Write-Host "Deploying project to Windows"
Write-Host "Project dir: $ProjectDir"
Write-Host "Env name: $EnvName"
Write-Host "=========================================="

# Find conda
$CondaCmd = $null
$CondaBase = $null

# Try from PATH
try {
    $condaInfo = conda info --base 2>$null
    if ($condaInfo) {
        $CondaBase = $condaInfo.Trim()
        $CondaCmd = "conda"
    }
} catch {}

# Try common install paths
$CondaPaths = @(
    "$env:USERPROFILE\anaconda3",
    "$env:USERPROFILE\miniconda3",
    "$env:USERPROFILE\AppData\Local\anaconda3",
    "$env:USERPROFILE\AppData\Local\miniconda3",
    "C:\ProgramData\anaconda3",
    "C:\ProgramData\miniconda3"
)

foreach ($path in $CondaPaths) {
    $condaExe = Join-Path $path "Scripts\conda.exe"
    if (Test-Path $condaExe) {
        $CondaBase = $path
        $env:PATH = "$path\Scripts;$path\Library\bin;$path;$env:PATH"
        $CondaCmd = "conda"
        break
    }
}

if (-not $CondaCmd) {
    Write-Host "Error: conda not found" -ForegroundColor Red
    Write-Host ""
    Write-Host "Try one of:"
    Write-Host "1. Install Miniconda:"
    Write-Host "   https://docs.conda.io/en/latest/miniconda.html"
    Write-Host "   Miniconda3-latest-Windows-x86_64.exe"
    Write-Host ""
    Write-Host "2. If conda is installed, add to PATH:"
    Write-Host "   - Run this script from Anaconda Prompt"
    Write-Host "   - Or add conda Scripts dir to system PATH"
    exit 1
}

Write-Host "Found conda: $CondaCmd"
Write-Host "Conda base: $CondaBase"

# Init conda (PowerShell)
$CondaHook = Join-Path $CondaBase "shell\condabin\conda-hook.ps1"
if (Test-Path $CondaHook) {
    Write-Host "Initializing conda..."
    . $CondaHook
}

# Check if env exists
$EnvExists = conda env list | Select-String -Pattern "^\s*$EnvName\s" -Quiet

if ($EnvExists) {
    $response = Read-Host "Env $EnvName exists. Recreate? (y/N)"
    if ($response -match "^[yY]") {
        Write-Host "Removing existing env..."
        conda env remove -n $EnvName -y
        $CreateEnv = $true
    } else {
        Write-Host "Using existing env $EnvName"
        $CreateEnv = $false
    }
} else {
    $CreateEnv = $true
}

# Create or update env
if ($CreateEnv) {
    Write-Host "=========================================="
    Write-Host "Creating conda env: $EnvName"
    Write-Host "=========================================="

    $EnvYaml = Join-Path $ProjectDir "environment-windows.yml"
    if (Test-Path $EnvYaml) {
        Write-Host "Using environment-windows.yml..."
        conda env create -n $EnvName -f $EnvYaml
    } else {
        Write-Host "Using requirements.txt..."
        conda create -n $EnvName python=3.9 -y
        conda activate $EnvName
        if (Test-Path (Join-Path $ProjectDir "requirements-windows.txt")) {
            pip install -r (Join-Path $ProjectDir "requirements-windows.txt")
        } elseif (Test-Path (Join-Path $ProjectDir "requirements.txt")) {
            pip install -r (Join-Path $ProjectDir "requirements.txt")
        }
        conda deactivate
    }
} else {
    Write-Host "=========================================="
    Write-Host "Updating conda env: $EnvName"
    Write-Host "=========================================="
    $EnvYaml = Join-Path $ProjectDir "environment-windows.yml"
    if (Test-Path $EnvYaml) {
        conda env update -n $EnvName -f $EnvYaml --prune
    }
}

# Activate and install deps
Write-Host "=========================================="
Write-Host "Activating env and installing deps"
Write-Host "=========================================="
conda activate $EnvName

$ReqFile = Join-Path $ProjectDir "requirements-windows.txt"
if (-not (Test-Path $ReqFile)) {
    $ReqFile = Join-Path $ProjectDir "requirements.txt"
}
if (Test-Path $ReqFile) {
    $MirrorArgs = @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--trusted-host", "pypi.tuna.tsinghua.edu.cn")
    Write-Host "Upgrading pip..."
    python -m pip install --upgrade pip @MirrorArgs
    Write-Host "Installing greenlet (wheel only, avoids C++ build)..."
    pip install "greenlet>=3.0.3" --only-binary=greenlet
    $GreenletOk = ($LASTEXITCODE -eq 0)
    if (-not $GreenletOk) {
        pip install "greenlet>=3.0.3" --only-binary=greenlet @MirrorArgs
        $GreenletOk = ($LASTEXITCODE -eq 0)
    }
    if (-not $GreenletOk) {
        Write-Host "greenlet wheel unavailable. Using core deps (no Jupyter)." -ForegroundColor Yellow
        $CoreFile = Join-Path $ProjectDir "requirements-windows-core.txt"
        if (Test-Path $CoreFile) { $ReqFile = $CoreFile }
    }
    Write-Host "Installing requirements..."
    pip install -r $ReqFile --upgrade --prefer-binary @MirrorArgs
    if ($LASTEXITCODE -ne 0 -and $GreenletOk) {
        Write-Host "Retrying with core deps (no Jupyter)..." -ForegroundColor Yellow
        $CoreFile = Join-Path $ProjectDir "requirements-windows-core.txt"
        if (Test-Path $CoreFile) {
            pip install -r $CoreFile --upgrade --prefer-binary @MirrorArgs
        }
    }
}

# Verify key packages
Write-Host "=========================================="
Write-Host "Verifying key packages"
Write-Host "=========================================="
try {
    python -c "import torch; print('PyTorch:', torch.__version__)"
} catch { Write-Host "Warning: PyTorch not installed correctly" -ForegroundColor Yellow }
try {
    python -c "import numpy; print('NumPy:', numpy.__version__)"
} catch { Write-Host "Warning: NumPy not installed correctly" -ForegroundColor Yellow }
try {
    python -c "import pandas; print('Pandas:', pandas.__version__)"
} catch { Write-Host "Warning: Pandas not installed correctly" -ForegroundColor Yellow }
try {
    python -c "import yaml; print('PyYAML OK')"
} catch { Write-Host "Warning: PyYAML not installed correctly" -ForegroundColor Yellow }

# Create dirs
Write-Host "=========================================="
Write-Host "Creating directories"
Write-Host "=========================================="
$Dirs = @(
    (Join-Path $ProjectDir "logs"),
    (Join-Path $ProjectDir "output"),
    (Join-Path $ProjectDir "output\predictions"),
    (Join-Path $ProjectDir "checkpoints")
)
foreach ($dir in $Dirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "Created: $dir"
    }
}

Write-Host "=========================================="
Write-Host "Deployment complete!"
Write-Host "=========================================="
Write-Host ""
Write-Host "Usage:"
Write-Host "1. Activate: conda activate $EnvName"
Write-Host "2. Run:"
Write-Host "   - Pipeline: python pipeline/pipeline.py -c yamls/pipeline/pipeline_windows.yaml"
Write-Host "   - usim: python usim/usim.py -c yamls/usim/usim.yaml --log ./logs/usim.log"
Write-Host "   - rama: python main_rama.py sample.yaml --runner DumpRunner"
Write-Host "   - atom: python main_atom.py predict -c yamls/atom/h_pred.yaml --runner Simple"
Write-Host "   - trader(huatai): python service/main.py --config yamls/service/service.yaml (broker=huatai)"
Write-Host ""
Write-Host "Tip: Use pipeline_windows.yaml for Windows (pipeline_linux.yaml for Linux)"
Write-Host ""
Write-Host "If greenlet build failed (need C++ Build Tools):"
Write-Host "  Install: https://visualstudio.microsoft.com/visual-cpp-build-tools/"
Write-Host "  Then re-run: .\deploy.ps1"
Write-Host "=========================================="
