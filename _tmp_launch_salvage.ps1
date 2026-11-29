# Run 1 game (both seats) with per-decision v3 + needy-only full-tree dump.
# ASCII only (Windows PowerShell 5.1).
$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
Set-Location $REPO
$env:PYTHONIOENCODING = "utf-8"
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$LOG = Join-Path $REPO "training_history\logs"
function Say($m) { "$(Get-Date -f 'HH:mm:ss') $m" | Tee-Object -FilePath (Join-Path $LOG "_salvage_run.log") -Append }

$BASE = (Select-String -Path code/test_match/_us_vs_external.sh -Pattern '^BASE="(.*)"$').Matches[0].Groups[1].Value
if (-not $BASE) { Say "!! BASE not found"; exit 2 }
$BRIDGE = (Join-Path $REPO "code/test_match/az_bridge_ai.py") -replace "\\", "/"
$OUT = "training_history/logs/_salvage_dump"

Say "P0: wait for other games"
$deadline = (Get-Date).AddHours(4)
while ((Get-Date) -lt $deadline) {
    $g = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match "match_via_sdk" }).Count
    if ($g -eq 0) { Say "clear"; break }
    Say ("still {0} games; sleep 120s" -f $g)
    Start-Sleep -Seconds 120
}

if (Test-Path $OUT) { Get-ChildItem $OUT -Filter *.jsonl | Remove-Item -Force }
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

# per-decision v3 + needy-only dump with FULL trees (TREES default 1), cap 600 decisions
$ENV1 = "$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;AZAI_SPARSE_UCB_PERDECISION=1;AZAI_SPARSE_UCB_FIRSTVISIT=1;AZAI_SPARSE_UCB_ROOT_C_PUCT=2.0;AZAI_SPARSE_UCB_MINVISIT=1;AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_PATH=$OUT;AZAI_SPARSE_UCB_DUMP_NEEDY=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_MAX=600"

$env:DSH_PROGRESS_TAG = "salvage_dump"
$env:DSH_PROGRESS_SUFFIX = ""
$env:MVS_STDERR_SUFFIX = ""
Say "launching 1 game (both seats), rounds=300, needy-only dump -> $OUT"
& $P -u code/test_match/match_via_sdk.py --rounds=300 --trace-ops `
    "--ai0=$BRIDGE" "--ai1=$BRIDGE" "--ai0-env=$ENV1" "--ai1-env=$ENV1" 100 *> (Join-Path $LOG "salvage_game.log")
Say ("game rc={0}" -f $LASTEXITCODE)
$d = Get-ChildItem (Join-Path $REPO $OUT) -Filter *.jsonl -ErrorAction SilentlyContinue
if ($d) { Say ("dump: {0} 个文件 / {1:N1} MB" -f $d.Count, (($d | Measure-Object Length -Sum).Sum / 1MB)) }
Say "done"
