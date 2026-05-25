# Install ORBIT plugin into Hermes (~/.hermes/plugins)
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PluginSrc = Join-Path $ProjectRoot "hermes-plugin\orbit-personalized"
$HermesPlugins = Join-Path $env:USERPROFILE ".hermes\plugins"
$PluginDest = Join-Path $HermesPlugins "orbit-personalized"

Write-Host "Project root: $ProjectRoot"
Write-Host "Plugin source: $PluginSrc"
Write-Host "Hermes plugins dir: $HermesPlugins"

if (-not (Test-Path $PluginSrc)) {
    throw "Plugin source not found: $PluginSrc"
}

New-Item -ItemType Directory -Force -Path $HermesPlugins | Out-Null

if (Test-Path $PluginDest) {
    Remove-Item -Recurse -Force $PluginDest
}

# Junction/symlink keeps code in 新建文件夹 while Hermes loads it from ~/.hermes/plugins
cmd /c mklink /J "$PluginDest" "$PluginSrc" | Out-Null
if (-not (Test-Path $PluginDest)) {
    Write-Host "mklink failed, copying plugin instead..."
    Copy-Item -Recurse -Force $PluginSrc $PluginDest
}

# Persist project path for imports
$envFile = Join-Path $env:USERPROFILE ".hermes\.env"
$line = "ORBIT_PROJECT_ROOT=$ProjectRoot"
if (Test-Path $envFile) {
    $content = Get-Content $envFile -Raw
    if ($content -notmatch "ORBIT_PROJECT_ROOT=") {
        Add-Content -Path $envFile -Value $line
    }
} else {
    New-Item -ItemType Directory -Force -Path (Split-Path $envFile) | Out-Null
    Set-Content -Path $envFile -Value $line
}

# numpy required by orbit package when Hermes loads the plugin
$HermesPython = Join-Path $env:USERPROFILE "AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"
$Uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
if ((Test-Path $HermesPython) -and (Test-Path $Uv)) {
    & $Uv pip install numpy --python $HermesPython 2>$null
}

# Enable plugin (Hermes plugins are opt-in)
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
if (Get-Command hermes -ErrorAction SilentlyContinue) {
    hermes plugins enable orbit-personalized 2>$null
}

Write-Host ""
Write-Host "Installed orbit-personalized plugin to: $PluginDest"
Write-Host "Plugin enabled. Restart Hermes and run /plugins to verify."
Write-Host ""
Write-Host "Optional offline eval:"
Write-Host "  python scripts/evaluate.py --dataset data/sample_dataset.jsonl"
