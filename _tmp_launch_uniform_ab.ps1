# Two mirror A/Bs: (1) uniform prior vs prob prior; (2) uniform+KILL_K vs incumbent.
# A = tested arm, B = incumbent (per-decision v3 both sides, full-tree dump).
$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
Set-Location $REPO
$env:PYTHONIOENCODING = "utf-8"
$P = "D:/anaconda3/envs/pytorch-gpu/python.exe"
$LOG = Join-Path $REPO "training_history\logs"
$runLog = Join-Path $LOG "_uniform_ab_run.log"
function Say($m) { "$(Get-Date -f 'HH:mm:ss') $m" | Tee-Object -FilePath $runLog -Append }

$BASE = (Select-String -Path code/test_match/_us_vs_external.sh -Pattern '^BASE="(.*)"$').Matches[0].Groups[1].Value
if (-not $BASE) { Say "!! BASE not found"; exit 2 }
$BRIDGE = (Join-Path $REPO "code/test_match/az_bridge_ai.py") -replace "\\", "/"

$COMMON = "$BASE;AZAI_CAND_MODE=unified;AZAI_CAND_VERBOSE=1;AZAI_FLAT_SPARSE_UCB=1;" +
          "AZAI_SPARSE_UCB_PERDECISION=1;AZAI_SPARSE_UCB_FIRSTVISIT=1;" +
          "AZAI_SPARSE_UCB_ROOT_C_PUCT=2.0;AZAI_SPARSE_UCB_MINVISIT=1;AZAI_LEAF_KILL_K=0"
$DK = "AZAI_SPARSE_UCB_DUMP=1;AZAI_SPARSE_UCB_DUMP_CANDS=chosen;AZAI_SPARSE_UCB_DUMP_EVERY=4"

$groups = @(
    @{ tag = "g1_uniform";  root = "match_results/uniform_prior_vs_prob_ab_20261107";
       a_extra = "AZAI_SPARSE_UCB_PRIOR_MODE=uniform";
       b_extra = "AZAI_SPARSE_UCB_PRIOR_MODE=prob";
       la = "A(uniform)"; lb = "B(prob=incumbent)"; smoke_k = "uniform" },
    @{ tag = "g2_uniform_kill"; root = "match_results/uniform_kill_combo_vs_incumbent_ab_20261107";
       a_extra = "AZAI_SPARSE_UCB_PRIOR_MODE=uniform;AZAI_LEAF_KILL_K=0.01";
       b_extra = "AZAI_SPARSE_UCB_PRIOR_MODE=prob";
       la = "A(uniform+KILL=0.01)"; lb = "B(incumbent)"; smoke_k = "uniform+kill" }
)

Say "wait for idle"
$deadline = (Get-Date).AddHours(8)
while ((Get-Date) -lt $deadline) {
    $g = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match "match_via_sdk" }).Count
    if ($g -eq 0) { Say "clear"; break }
    Say ("still {0} games; sleep 120s" -f $g); Start-Sleep -Seconds 120
}

foreach ($grp in $groups) {
    $OUT = "$($grp.root)/" + $grp.tag
    New-Item -ItemType Directory -Force -Path (Join-Path $REPO $OUT) | Out-Null
    $envA = "$COMMON;$($grp.a_extra);$DK;AZAI_SPARSE_UCB_DUMP_PATH=$OUT/dump_a"
    $envB = "$COMMON;$($grp.b_extra);$DK;AZAI_SPARSE_UCB_DUMP_PATH=$OUT/dump_b"
    Say ("smoke " + $grp.tag + " (" + $grp.smoke_k + ")")
    $env:DSH_PROGRESS_TAG = "smoke_" + $grp.tag
    $env:DSH_PROGRESS_SUFFIX = ""
    $env:MVS_STDERR_SUFFIX = ""
    & $P -u code/test_match/match_via_sdk.py --rounds=24 --trace-ops `
        "--ai0=$BRIDGE" "--ai1=$BRIDGE" "--ai0-env=$envA" "--ai1-env=$envA" 100 *> (Join-Path $LOG ("smoke_" + $grp.tag + ".log"))
    $smoke = Get-Content (Join-Path $LOG ("smoke_" + $grp.tag + ".log")) -Raw -ErrorAction SilentlyContinue
    if ($null -eq $smoke) { $smoke = "" }
    $ill = ([regex]::Matches($smoke, "ILLEGAL seed=")).Count
    $hasMode = $smoke -match "PRIOR_MODE"
    Say ("smoke ILLEGAL={0} RESULT={1} Traceback={2} env_has_MODE={3}" -f `
        $ill, ($smoke -match "RESULT"), ($smoke -match "Traceback"), $hasMode)
    if ($ill -ne 0 -or -not ($smoke -match "RESULT")) { Say "!! smoke failed -> stop"; exit 5 }

    Say ("launching 16 games -> " + $OUT)
    $env:DSH_PROGRESS_TAG = "g" + $grp.tag
    $env:MVS_STDERR_SUFFIX = "1"
    $env:AB_SEARCH_SUFFIX_TAG = "_" + $grp.tag
    & $P -u code/test_match/ab_search_modes.py `
        --seeds 100 101 102 103 104 105 106 107 --jobs 8 --paired-sides `
        --out-dir $OUT --flat-env $envA --mcts-env $envB `
        --resume --retry-invalid 1 --game-timeout-s 14400 *> (Join-Path $REPO "$OUT\_run.log")
    Say ("A/B finished rc={0}" -f $LASTEXITCODE)
    & $P -u code/test_match/analyze_fireable_vs_hardcode_ab.py `
        --out-dir $OUT --stderr-tag $grp.tag --seeds 100-107 `
        --label-a $grp.la --label-b $grp.lb `
        --json "$OUT/summary.json" *> (Join-Path $REPO "$OUT\summary.log")
    Say ("analysis rc={0}" -f $LASTEXITCODE)
}
Say "uniform A/B all done"
