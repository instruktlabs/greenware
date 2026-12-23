<#
.SYNOPSIS
  Greenware's check script: runs everything that exists, and exits non-zero on any failure.

.DESCRIPTION
  Stages, in order. Each runs when its inputs exist. A stage whose inputs exist but whose tool is
  missing fails; it never skips quietly.
    1. environment  uv sync --locked, when pyproject.toml declares dependencies; then an `init`
                    workspace locked online once, so uv's cache holds its index metadata
    2. tests        pytest on every core (pytest-xdist), when tests/ exists, on Python 3.13. Each operation
                    runs through the SDK, the CLI and MCP once; the other tests call the SDK
                    (engine tests are marked and left to stage 4). -Gate adds Python 3.11, all three routes
                    in every test that names them.
    3. validator    builds the test set into out/check/ and runs the Khronos glTF validator on every GLB
    3c. native      (-Native) builds one native wheel and checks Python 3.11, 3.12 and 3.13 with both backends
    4. engines      (-Engines) the engine tests and `greenware matrix` on the test set, on this PC

  Engine paths come from environment variables (GREENWARE_UNREAL, GREENWARE_UNITY, GREENWARE_GODOT,
  GREENWARE_BLENDER, GREENWARE_CHROME) or from engines.local.json at the repository root, which is not
  committed. See docs/installation.md.

.EXAMPLE
  pwsh scripts/check.ps1
  pwsh scripts/check.ps1 -Gate
  pwsh scripts/check.ps1 -Gate -Engines
#>
[CmdletBinding()]
param(
    [switch]$Gate,          # a milestone's gate: both Pythons, all three routes, every test
    [switch]$Engines,
    [switch]$Native,
    [string[]]$Only = @()   # limit the engine stage to these engines, e.g. -Only blender,godot
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$failures = [System.Collections.Generic.List[string]]::new()
$results = [ordered]@{}

function Write-Stage([string]$name) { Write-Host "`n== $name ==" -ForegroundColor Cyan }
function Add-Result([string]$stage, [bool]$ok, [string]$note = '') {
    $results[$stage] = if ($ok) { "ok $note".Trim() } else { "FAILED $note".Trim() }
    if (-not $ok) { $failures.Add("${stage}: $note") }
}
function Test-Tool([string]$name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }

# 1. environment --------------------------------------------------------------------------------
Write-Stage 'environment'
$pyproject = Get-Content (Join-Path $Root 'pyproject.toml') -Raw
$hasDeps = $pyproject -match '(?m)^\s*dependencies\s*='
if ($hasDeps) {
    if (-not (Test-Tool 'uv')) { Add-Result 'environment' $false 'uv is not on PATH' }
    else {
        uv sync --locked --all-extras --all-groups
        $syncExit = $LASTEXITCODE
        # A workspace made by `init` resolves Greenware's dependencies through uv. Lock one online, so
        # uv's cache holds their index metadata (nothing is installed) and test_init can lock offline.
        $prime = Join-Path ([System.IO.Path]::GetTempPath()) "greenware-prime-$PID"
        $venvPy = Join-Path $Root '.venv/Scripts/python.exe'
        if (-not (Test-Path $venvPy)) { $venvPy = Join-Path $Root '.venv/bin/python' }
        & $venvPy -m greenware init --path (Join-Path $prime 'ws') | Out-Null
        Push-Location (Join-Path $prime 'ws'); uv lock --quiet; $primeExit = $LASTEXITCODE; Pop-Location
        Remove-Item -Recurse -Force $prime
        Add-Result 'environment' ($syncExit -eq 0 -and $primeExit -eq 0) "uv sync exit $syncExit, workspace lock exit $primeExit"
    }
} else { Add-Result 'environment' $true 'no dependencies declared yet' }

$py = Join-Path $Root '.venv/Scripts/python.exe'
if (-not (Test-Path $py)) { $py = Join-Path $Root '.venv/bin/python' }

$marks = 'not engine'
$routesBefore = $env:GREENWARE_ALL_ROUTES
if ($Gate) {
    $marks = 'not engine'
    $env:GREENWARE_ALL_ROUTES = '1'
}

# 2. tests --------------------------------------------------------------------------------------
Write-Stage 'tests'
if (Test-Path (Join-Path $Root 'tests')) {
    if (-not (Test-Path $py)) { Add-Result 'tests' $false 'tests exist but there is no .venv' }
    else {
        & $py -m pytest -q -n auto --dist worksteal -m $marks tests
        # exit 5 means no tests were collected: that is a failure once tests/ exists
        Add-Result 'tests' ($LASTEXITCODE -eq 0) "pytest exit $LASTEXITCODE"
    }
} else { Add-Result 'tests' $true 'no tests yet' }

# 2b. the oldest supported Python (3.11, which Unreal 5.9 embeds) --------------------------------
if ($Gate) {
    Write-Stage 'python 3.11'
    uv run --python 3.11 --isolated --all-groups python -m pytest -q -n auto --dist worksteal -m $marks tests
    Add-Result 'python3.11' ($LASTEXITCODE -eq 0) "pytest exit $LASTEXITCODE"
}

# 3. validator ----------------------------------------------------------------------------------
Write-Stage 'validator'
$testSet = Join-Path $Root 'tests/programs'
if (Test-Path $testSet) {
    $programs = @(Get-ChildItem $testSet -File -Filter '*.gw.py')
    # Validate the same author examples that the engine checks load, without duplicating their source.
    foreach ($relative in @('examples/solid_edges/worklight.gw.py', 'examples/solid_edges/station.gw.py',
                            'tests/fixtures/ranger.gw.py')) {
        $programs += Get-Item -LiteralPath (Join-Path $Root $relative) -ErrorAction Stop
    }
    $out = Join-Path $Root 'out/check'
    if (Test-Path $out) { Remove-Item -Recurse -Force $out }
    New-Item -ItemType Directory -Force $out | Out-Null
    $progArgs = @($programs | ForEach-Object { $_.FullName })
    $buildBatch = @'
import os, subprocess, sys
out = sys.argv[1]
programs = sys.argv[2:]
workers = min(len(programs), 8)
worker_code = (
    "import sys, greenware\n"
    "out = sys.argv[1]\n"
    "rc = 0\n"
    "for p in sys.argv[2:]:\n"
    "    try:\n"
    "        greenware.build(program=p, out=out, pictures=False)\n"
    "    except Exception as exc:\n"
    "        print(f'build failed: {p}: {exc}', file=sys.stderr)\n"
    "        rc = 1\n"
    "sys.exit(rc)\n"
)
env = {**os.environ, "GREENWARE_TEST_REUSE_CHILD": "1"}
chunks = [programs[i::workers] for i in range(workers)]
procs = [subprocess.Popen([sys.executable, "-c", worker_code, out, *c], env=env) for c in chunks if c]
rc = 0
for proc in procs:
    if proc.wait() != 0:
        rc = 1
sys.exit(rc)
'@
    & $py -c $buildBatch $out @progArgs
    $built = ($LASTEXITCODE -eq 0)
    $glbs = Get-ChildItem $out -Recurse -Filter '*.glb'
    $validator = Join-Path $Root 'tools/validate-gltf.mjs'
    if (-not $built) { Add-Result 'validator' $false 'a test program failed to build' }
    elseif ($glbs.Count -eq 0) { Add-Result 'validator' $false 'test programs exist but no GLB was written' }
    elseif (-not (Test-Tool 'node')) { Add-Result 'validator' $false 'GLBs exist but node is not on PATH' }
    elseif (-not (Test-Path (Join-Path $Root 'node_modules/gltf-validator'))) {
        Add-Result 'validator' $false 'GLBs exist but gltf-validator is not installed (npm ci)'
    } else {
        node $validator @($glbs.FullName)
        Add-Result 'validator' ($LASTEXITCODE -eq 0) "$($glbs.Count) GLBs, validator exit $LASTEXITCODE"
    }
} else { Add-Result 'validator' $true 'no test programs yet' }

# 3b. skills ------------------------------------------------------------------------------------
$skillCheck = Join-Path $Root 'scripts/check_skills.py'
if (Test-Path $skillCheck) {
    Write-Stage 'skills'
    & $py $skillCheck
    Add-Result 'skills' ($LASTEXITCODE -eq 0) "check_skills exit $LASTEXITCODE"
}

# 3c. native wheels -----------------------------------------------------------------------------
if ($Native) {
    Write-Stage 'native wheel'
    & $py (Join-Path $Root 'scripts/check_native.py')
    Add-Result 'native' ($LASTEXITCODE -eq 0) "check_native exit $LASTEXITCODE"
}

# 4. engines ------------------------------------------------------------------------------------
if ($Engines) {
    Write-Stage 'engines'
    if (-not (Test-Path $py)) { Add-Result 'engines' $false 'no .venv' }
    else {
        $marker = 'engine'
        $Only = @($Only | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() })
        if ($Only.Count -gt 0) { $marker = 'engine and (' + (($Only | ForEach-Object { $_ }) -join ' or ') + ')' }
        # One at a time: two editors cannot share a project folder. The slowest tests are listed.
        $selected = if ($Only.Count -gt 0) { $Only -join ',' } else { 'all' }
        & $py -m scripts.check_engines $selected -q --durations=10 -m $marker tests
        Add-Result 'engines' ($LASTEXITCODE -eq 0) "pytest exit $LASTEXITCODE"
    }
}

# summary ---------------------------------------------------------------------------------------
Write-Host "`n== summary ==" -ForegroundColor Cyan
foreach ($k in $results.Keys) { Write-Host ("{0,-12} {1}" -f $k, $results[$k]) }
if ($failures.Count -gt 0) {
    Write-Host "`nCHECK FAILED" -ForegroundColor Red
    exit 1
}
Write-Host "`nCHECK PASSED" -ForegroundColor Green
exit 0
