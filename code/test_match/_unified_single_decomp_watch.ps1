# Watch unified_single_decomp A/B (two arms, 16 games each) and auto-analyze when done.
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
$root = 'match_results/unified_single_decomp_ab'
$log = Join-Path $root '_watch.log'
$t0 = Get-Date

function Count-Engine($dir) {
    $n = 0
    Get-ChildItem (Join-Path $dir 'seed*_p*.log') -ErrorAction SilentlyContinue | ForEach-Object {
        if (Select-String -Path $_.FullName -Pattern 'verdict=engine' -Quiet) { $n++ }
    }
    return $n
}

Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] start, waiting for prior+s2mix each $Total engine games"
while ($true) {
    $n1 = Count-Engine (Join-Path $root 'prior')
    $n2 = Count-Engine (Join-Path $root 's2mix')
    $el = [int]((Get-Date) - $t0).TotalMinutes
    Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] prior=$n1/$Total s2mix=$n2/$Total elapsed=${el}min"
    if ($n1 -ge $Total -and $n2 -ge $Total) { break }
    if ($el -ge $MaxMin) {
        Add-Content -Path $log -Value "[watch] hit ${MaxMin}min cap, analyzing whatever is present"
        break
    }
    Start-Sleep -Seconds $PollSec
}

foreach ($arm in @('prior', 's2mix')) {
    $out = Join-Path $Repo ($root + '/' + $arm + '/_analysis.txt')
    $json = Join-Path $Repo ($root + '/' + $arm + '/summary.json')
    $la = if ($arm -eq 'prior') { 'A(usingle+class_prior)' } else { 'A(usingle+s2mix)' }
    $cmd = "$Py -u code/test_match/analyze_qnet_prior_ab.py --out-dir `"$root/$arm`" --stderr-tag usingle_decomp_$arm --label-a `"$la`" --label-b `"B(pure unified_single)`" --seeds 100-107 --json `"$json`" > `"$out`" 2>&1"
    & cmd.exe /d /c $cmd
    Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] analysis done $arm -> $out"
}
Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss') [watch] ALL_DONE"
