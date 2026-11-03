# Watch the s1mix A/B (combo+s1mix vs combo, 16 games) and auto-run analysis.
# WMI Win32_Process Create detached. PURE ASCII.
param(
    [string]$Py = 'D:/anaconda3/envs/pytorch-gpu/python.exe',
    [int]$Total = 16,
    [int]$PollSec = 300,
    [int]$MaxMin = 600
)
$ErrorActionPreference = 'Continue'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
$env:PYTHONIOENCODING = 'utf-8'
$dir = 'match_results/qnet_s1mix_ab'
$log = Join-Path $dir '_watch.log'
$t0 = Get-Date

function Count-Engine {
    $n = 0
    Get-ChildItem (Join-Path $dir 'seed*_p*.log') -ErrorAction SilentlyContinue | ForEach-Object {
        if (Select-String -Path $_.FullName -Pattern 'verdict=engine' -Quiet) { $n++ }
    }
    return $n
}

Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] start, waiting for $Total engine games"
while ($true) {
    $done = Count-Engine
    $el = [int]((Get-Date) - $t0).TotalMinutes
    Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] engine=$done/$Total elapsed=${el}min"
    if ($done -ge $Total) { break }
    if ($el -ge $MaxMin) {
        Add-Content -Path $log -Value "[watch] hit ${MaxMin}min cap, analyzing whatever is present"
        break
    }
    Start-Sleep -Seconds $PollSec
}

$out = Join-Path $Repo ($dir + '/_analysis.txt')
$json = Join-Path $Repo ($dir + '/summary.json')
$cmd = "$Py -u code/test_match/analyze_qnet_prior_ab.py --out-dir $dir --stderr-tag qs1mix --label-a `"A(combo+s1mix)`" --seeds 100-107 --json `"$json`" > `"$out`" 2>&1"
& cmd.exe /d /c $cmd
Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] analysis done -> $out"
Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] ALL_DONE"
