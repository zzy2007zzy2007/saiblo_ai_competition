# Mirror A/B: K_ANT only (K_HP = 0 always). Three levels of K_ANT.
# Both arms: per-decision v3 sparse UCB; ONLY K_ANT differs. 16 games per group.
# Both arms dump full trees (TREES=1 + per-node state), every 4th decision.
# ASCII only.
$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
Set-Location $REPO
$env:PYTHONIOENCODING = "utf-8"
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$LOG = Join-Path $REPO "training_history\logs"
$runLog = Join-Path $LOG "_kant_ab_run.log"
function Say($m) { "$(Get-Date -f 'HH:mm:ss') $m" | Tee-Object -FilePath $runLog -Append }

$BASE = (Select-String -Path code/test_match/_us_vs_external.sh -Pattern '^BASE="(.*)"$').Matches[0].Groups[1].Value
if (-not $BASE) { Say "!! BASE not found"; exit 2 }
$BRIDGE = (Join-Path $REPO "code/test_match/az_bridge_ai.py") -replace "\\", "/"
$ROOT = "match_results/leaf_ant_k_only_vs_incumbent_ab_20261107"

$COMMON = "$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;" +
          "AZAI_SPARSE_UCB_PERDECISION=1;AZAI_SPARSE_UCB_FIRSTVISIT=1;" +
          "AZAI_SPARSE_UCB_ROOT_C_PUCT=2.0;AZAI_SPARSE_UCB_MINVISIT=1"
$DK = "AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"

$groups = @(
    @{ tag = "g1_kant005";  k = "0.005" },
    @{ tag = "g2_kant05";   k = "0.05" },
    @{ tag = "g3_kant144";  k = "0.144" }
)

Say "wait for idle"
$deadline = (Get-Date).AddHours(4)
while ((Get-Date) -lt $deadline) {
    $g = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match "match_via_sdk" }).Count
    if ($g -eq 0) { Say "clear"; break }
    Say ("still {0} games; sleep 120s" -f $g); Start-Sleep -Seconds 120
}

foreach ($grp in $groups) {
    $OUT = "$ROOT/" + $grp.tag
    New-Item -ItemType Directory -Force -Path (Join-Path $REPO $OUT) | Out-Null
    $envA = "$COMMON;AZAI_LEAF_ANT_K=$($grp.k);AZAI_LEAF_HP_K=0;$DK;AZAI_SPARSE_UCB_DUMP_PATH=$OUT/dump_a"
    $envB = "$COMMON;$DK;AZAI_SPARSE_UCB_DUMP_PATH=$OUT/dump_b"
    $smoke = Join-Path $LOG ("smoke_" + $grp.tag + ".log")
    Say ("smoke " + $grp.tag + " (A=K_ANT=" + $grp.k + ", K_HP=0; B=incumbent K=0)")
    $env:DSH_PROGRESS_TAG = "smoke_" + $grp.tag
    $env:DSH_PROGRESS_SUFFIX = ""
    $env:MVS_STDERR_SUFFIX = ""
    & $P -u code/test_match/match_via_sdk.py --rounds=24 --trace-ops `
        "--ai0=$BRIDGE" "--ai1=$BRIDGE" "--ai0-env=$envA" "--ai1-env=$envA" 100 *> $smoke
    $txt = Get-Content $smoke -Raw -ErrorAction SilentlyContinue
    if ($null -eq $txt) { $txt = "" }
    $ill = ([regex]::Matches($txt, "ILLEGAL seed=")).Count
    $hasRes = $txt -match "RESULT"
    $hasTb = $txt -match "Traceback"
    $hasK = $txt -match "AZAI_LEAF_ANT_K"
    $ndump = @(Get-ChildItem (Join-Path $REPO "$OUT/dump_b") -Filter *.jsonl -ErrorAction SilentlyContinue).Count
    Say ("smoke ILLEGAL={0} RESULT={1} Traceback={2} env_has_K={3} dump_files={4}" -f `
        $ill, $hasRes, $hasTb, $hasK, $ndump)
    if ($ill -ne 0 -or (-not $hasRes) -or $hasTb -or (-not $hasK)) { Say "!! smoke failed -> stop"; exit 5 }

    Say ("launching 16 games -> " + $OUT)
    $env:DSH_PROGRESS_TAG = $OUT
    $env:MVS_STDERR_SUFFIX = "1"
    $env:AB_SEARCH_SUFFIX_TAG = "_" + $grp.tag
    & $P -u code/test_match/ab_search_modes.py `
        --seeds 100 101 102 103 104 105 106 107 --jobs 8 --paired-sides `
        --out-dir $OUT --flat-env $envA --mcts-env $envB `
        --resume --retry-invalid 1 --game-timeout-s 14400 *> (Join-Path $REPO "$OUT\_run.log")
    Say ("A/B finished rc={0}" -f $LASTEXITCODE)
    & $P -u code/test_match/analyze_fireable_vs_hardcode_ab.py `
        --out-dir $OUT --stderr-tag $grp.tag --seeds 100-107 `
        --label-a "A(K_ANT=$($grp.k))" --label-b "B(incumbent K=0)" `
        --json "$OUT/summary.json" *> (Join-Path $REPO "$OUT\summary.log")
    Say ("analysis rc={0} -> {1}/summary.log" -f $LASTEXITCODE, $OUT)
}
Say "K_ANT-only A/B all done"
