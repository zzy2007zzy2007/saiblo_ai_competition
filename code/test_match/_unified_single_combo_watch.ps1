# Watch unified_single_combo A/B (two groups, 16 games each) and auto-analyze when done.
# WMI Win32_Process Create detached. PURE ASCII.
param(
    [string]$Py = 'D:/anaconda3/envs/pytorch-gpu/python.exe',
    [int]$Total = 16,
    [int]$PollSec = 300,
    [int]$MaxMin = 720
)
$ErrorActionPreference = 'Continue'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Repo
$env:PYTHONIOENCODING = 'utf-8'
$root = 'match_results/unified_single_combo_ab'
$log = Join-Path $root '_watch.log'
$t0 = Get-Date

function Count-Engine($dir) {
    $n = 0
    Get-ChildItem (Join-Path $dir 'seed*_p*.log') -ErrorAction SilentlyContinue | ForEach-Object {
        if (Select-String -Path $_.FullName -Pattern 'verdict=engine' -Quiet) { $n++ }
    }
    return $n
}

Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] start, waiting for vs_usingle+vs_pin each $Total engine games"
while ($true) {
    $n1 = Count-Engine (Join-Path $root 'vs_usingle')
    $n2 = Count-Engine (Join-Path $root 'vs_pin')
    $el = [int]((Get-Date) - $t0).TotalMinutes
    Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] vs_usingle=$n1/$Total vs_pin=$n2/$Total elapsed=${el}min"
    if ($n1 -ge $Total -and $n2 -ge $Total) { break }
    if ($el -ge $MaxMin) {
        Add-Content -Path $log -Value "[watch] hit ${MaxMin}min cap, analyzing whatever is present"
        break
    }
    Start-Sleep -Seconds $PollSec
}

foreach ($grp in @('vs_usingle', 'vs_pin')) {
    $out = Join-Path $Repo ($root + '/' + $grp + '/_analysis.txt')
    $json = Join-Path $Repo ($root + '/' + $grp + '/summary.json')
    if ($grp -eq 'vs_usingle') { $lb = 'B(unified_single)' } else { $lb = 'B(pin)' }
    $cmd = "$Py -u code/test_match/analyze_qnet_prior_ab.py --out-dir `"$root/$grp`" --stderr-tag usingle_combo_$grp --label-a `"A(usingle+Qnet)`" --label-b `"$lb`" --seeds 100-107 --json `"$json`" > `"$out`" 2>&1"
    & cmd.exe /d /c $cmd
    Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] analysis done $grp -> $out"
}
Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] ALL_DONE"
