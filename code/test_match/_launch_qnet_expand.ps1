# Expand a promising Q-net arm to 16 games (seeds 100-107 x 2, --resume adds 12).
# WMI Win32_Process Create detached. PURE ASCII.
param(
    [string]$Arm = 'combo',   # combo | prioronly
    [int]$Jobs = 4
)
$ErrorActionPreference = 'Continue'
$env:PATH = 'D:\Program Files\Git\usr\bin;D:\Program Files\Git\bin;D:\Program Files\Git\cmd;' + $env:PATH
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
$env:PYTHONIOENCODING = 'utf-8'
$env:SEEDS = '100 101 102 103 104 105 106 107'
$env:JOBS = "$Jobs"
$env:W = '0.3'
$Bash = 'D:\Program Files\Git\usr\bin\bash.exe'
if ($Arm -eq 'combo') {
    $env:ARMS = 'combo'
    & $Bash code/run_logged.sh qnet_combo_16 bash code/test_match/_qnet_combo_ab.sh *>> '_tmp_qnet_combo_16.log'
} else {
    & $Bash code/run_logged.sh qnet_prioronly_16 bash code/test_match/_qnet_prioronly_ab.sh *>> '_tmp_qnet_prioronly_16.log'
}
