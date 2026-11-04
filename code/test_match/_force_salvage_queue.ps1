# Queue the force-salvage A/B AFTER the pin-inject A/B finishes (16 engine games).
# WMI Win32_Process Create detached. PURE ASCII.
param([int]$Jobs = 8)
$ErrorActionPreference = 'Continue'
$env:PATH = 'D:\Program Files\Git\usr\bin;D:\Program Files\Git\bin;D:\Program Files\Git\cmd;' + $env:PATH
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
$env:PYTHONIOENCODING = 'utf-8'
$log = 'match_results/force_salvage_ab/_queue.log'
$dir = 'match_results/force_salvage_ab'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Add-Content $log "$(Get-Date -Format 'HH:mm:ss') [queue] wait pin_inject 16/16"
$t0 = Get-Date
while ($true) {
    $n = 0
    Get-ChildItem 'match_results/pin_inject_ab/seed*_p*.log' -ErrorAction SilentlyContinue | ForEach-Object {
        if (Select-String -Path $_.FullName -Pattern 'verdict=engine' -Quiet) { $n++ }
    }
    $el = [int]((Get-Date) - $t0).TotalMinutes
    if ($n -ge 16 -or $el -ge 240) { break }
    Start-Sleep -Seconds 60
}
Add-Content $log "$(Get-Date -Format 'HH:mm:ss') [queue] pin_inject=$n/16, launch force_salvage jobs=$Jobs"
$Bash = 'D:\Program Files\Git\usr\bin\bash.exe'
$env:SEEDS = '100 101 102 103 104 105 106 107'
$env:JOBS = "$Jobs"
& $Bash code/run_logged.sh force_salvage_ab bash code/test_match/_force_salvage_ab.sh *>> $log
Add-Content $log "$(Get-Date -Format 'HH:mm:ss') [queue] ALL_DONE"
