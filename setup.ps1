# Windows setup: double-click setup.bat (or run it from a terminal). "setup.bat -Check" only tests the machine.
# Mirrors setup.sh. NOT TESTED ON WINDOWS. Pink IK is not installed by this: see README.md, "Windows".
[CmdletBinding()]  # rejects a mistyped option instead of starting the download
param([switch]$Check)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$Lab = 'third_party\IsaacLab'
$Commit = '0e073af84d22439a71dcbb5078d37e354673c058'

function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }
function Run($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { Fail "$exe $args failed (exit code $LASTEXITCODE)" }
}

if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { Fail 'needs 64-bit Windows 10/11 on x86_64' }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail 'needs an NVIDIA GPU with a working driver (nvidia-smi not found)' }
& nvidia-smi | Out-Null
if ($LASTEXITCODE -ne 0) { Fail 'needs an NVIDIA GPU with a working driver (nvidia-smi failed)' }
if (-not (Test-Path "$Lab\.venv")) {
    $freeGb = [math]::Floor((Get-Item -LiteralPath $PSScriptRoot).PSDrive.Free / 1GB)
    if ($freeGb -lt 40) { Fail "needs about 40 GB free on this drive, found $freeGb GB" }
}
$longPaths = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem').LongPathsEnabled
if ($longPaths -ne 1) {
    Fail ("Windows long-path support is off. In an administrator PowerShell run this, then start setup again:`n" +
        '  New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force')
}

$tools = [ordered]@{ git = 'Git.Git'; ffmpeg = 'Gyan.FFmpeg'; uv = 'astral-sh.uv' }
$missing = @($tools.Keys | Where-Object { -not (Get-Command $_ -ErrorAction SilentlyContinue) })
if ($Check) {
    if ($missing) { Fail "missing: $($missing -join ', ') (a normal run installs them with winget)" }
    Write-Host 'Machine checks passed. (Pink IK is not checked here.)'
    exit 0
}
if ($missing) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Fail "missing: $($missing -join ', '). winget is not available; install 'App Installer' from the Microsoft Store, or install these by hand."
    }
    foreach ($t in $missing) {
        Write-Host "Installing $t with winget. winget may ask you to accept its terms."
        Run winget install --exact --id $tools[$t] --source winget
        # pick up the new PATH entries without opening a new terminal
        $env:Path = @($env:Path, [Environment]::GetEnvironmentVariable('Path', 'Machine'), [Environment]::GetEnvironmentVariable('Path', 'User')) -join ';'
        if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Fail "$t was installed but is not on PATH yet. Close this window and run setup again." }
    }
}

# Warn before the large download, not after it.
Write-Host ''
Write-Host 'WARNING: Isaac Lab does not support Pink IK on Windows, and the simulation in this project needs it.' -ForegroundColor Yellow
Write-Host 'This setup can install Isaac Lab and Isaac Sim, but run.bat will NOT work with that install alone.' -ForegroundColor Yellow
Write-Host 'Read the "Windows" section of README.md first.'
if ((Read-Host 'Type YES to download anyway (tens of GB)') -cne 'YES') { Fail 'stopped, nothing downloaded' }

# Isaac Sim is under NVIDIA's licence: the user has to accept it, the script will not do it silently.
if ($env:OMNI_KIT_ACCEPT_EULA -cne 'YES') {
    Write-Host 'Isaac Sim licence: https://docs.isaacsim.omniverse.nvidia.com/latest/common/licenses-isaac-sim.html'
    if ((Read-Host 'Type YES to accept it') -cne 'YES') { Fail 'licence not accepted' }
}

if (-not (Test-Path "$Lab\.git")) {
    Run git init -q $Lab
    Run git -C $Lab remote add origin https://github.com/isaac-sim/IsaacLab.git
}
$head = & git -C $Lab rev-parse -q --verify HEAD
if ($head -ne $Commit) {
    Run git -C $Lab fetch -q --depth 1 origin $Commit
    Run git -c core.longpaths=true -C $Lab checkout -q FETCH_HEAD
}
Push-Location $Lab
Run uv sync --frozen --python '3.12' --extra isaacsim
Pop-Location

$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$py = Join-Path $PSScriptRoot "$Lab\.venv\Scripts\python.exe"
Run $py -c "import isaacsim, isaaclab, torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'"

& $py -c "import inspect, pinocchio, pink, daqp, qpsolvers; assert 'daqp' in qpsolvers.available_solvers; assert 'primal_start' in inspect.signature(daqp.solve).parameters"
if ($LASTEXITCODE -ne 0) {
    Fail 'Isaac Sim and Isaac Lab are installed, but Pink IK is missing, so the simulation will not run. See README.md, "Windows".'
}
Write-Host 'Setup finished. Set OMNI_KIT_ACCEPT_EULA=YES, then:  run.bat sort'
