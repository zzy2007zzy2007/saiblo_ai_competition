# fireable 值网（不硬编码 HOLD_ONLY） vs 硬编码 HOLD_ONLY 上界 —— A/B 跑批（2026-11-07）
#
# 为什么是 .ps1 而不是 .sh：本机 `bash` 是 WSL 桩，`code/run_logged.sh` 与历史 `*.sh`
# 跑批脚本都起不来；`ab_search_modes.py` 本身是纯 python，直接调用即可。
#
# 两个臂（只有"经济平衡"这一件事不同）：
#   A（fireable，不硬编码）= BASE + unified_single + FORCE_SALVAGE_LIGHT=2
#                            + AZAI_FEAT_FIREABLE=1 + 66 维 ckpt（posnet_A_k5_m32_fireable_m1）
#                            **不加** AZAI_CAND_LIGHT_HOLD_ONLY
#   B（硬编码上界）        = BASE + unified_single + FORCE_SALVAGE_LIGHT=2
#                            + AZAI_CAND_LIGHT_HOLD_ONLY=1 + 42 维现役 ckpt
#   两臂都挂 AZAI_QNET_CKPT + AZAI_QNET_S2_MIX=0.3（= 历史 93.8% / 打 pin 75% 那条臂的配置）。
#
# BASE 逐字取自 `code/test_match/_us_vs_external.sh:68`（部署口径）。⚠️ `_parse_env` 是
# `dict[k]=v` 顺序覆盖，所以 A 臂把 `AZAI_CKPT=` 追加在 BASE 之后**才能**生效。
#
# 用法：
#   pwsh -File code/test_match/_fireable_vs_hardcode_ab.ps1                # A vs B（默认）
#   pwsh -File code/test_match/_fireable_vs_hardcode_ab.ps1 -Opponent pin  # A vs pin
param(
    [ValidateSet("b", "pin")][string]$Opponent = "b",
    [int[]]$Seeds = @(100, 101, 102, 103, 104, 105, 106, 107),
    [int]$Jobs = 8,
    [int]$Retry = 1,
    [int]$GameTimeoutS = 10800
)
$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$P = if ($env:PYTHON) { $env:PYTHON } else { "D:/anaconda3/envs/pytorch-gpu/python.exe" }

$BASE = "AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt;AZAI_ITERS=256;AZAI_DEPTH=4;AZAI_SAMPLE_MULT=15;AZAI_MODE=pos-only;AZAI_POSPIN=mc_quiet;AZAI_MC_EVERY=1;AZAI_MC_ROOTONLY=1;AZAI_MC_CELLS=4;AZAI_SKIP1=1;AZAI_TCLASS=0.5;AZAI_TPOS=1.0;AZAI_TEMP=1e-6;AZAI_POSPRIOR=off;AZAI_SEARCH=flat;AZAI_MC_HORIZON=16;AZAI_MC_SCORE=net;AZAI_MC_NET_SAMPLES=4;AZAI_FLAT_BATCH=32;AZAI_FLAT_HORIZON=16;AZAI_FLAT_SHARE_PREFIX=1;AZAI_K=48;AZAI_FLAT_ROLLOUTS=64;AZAI_FLAT_ROLLOUT_MODE=random;AZAI_FLAT_RANDOM_SIDE=opponent;AZAI_FLAT_PROB_MODE=decay;AZAI_FLAT_DECAY_C=1.0;AZAI_FLAT_DECAY_K=3.0;AZAI_FLAT_ROUNDS=49152;AZAI_FLAT_SEED=53"
$QNET = "AZAI_QNET_CKPT=checkpoints/qnet_terminal.pt;AZAI_QNET_S2_MIX=0.3"

$A_ENV = "$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1;AZAI_FORCE_SALVAGE_LIGHT=2;" +
         "AZAI_FEAT_FIREABLE=1;AZAI_CKPT=checkpoints/posnet_A_k5_m32_fireable_m1.pt;$QNET"
switch ($Opponent) {
    "b" {
        $B_ENV = "$BASE;AZAI_CAND_MODE=unified_single;AZAI_CAND_VERBOSE=1;AZAI_FORCE_SALVAGE_LIGHT=2;" +
                 "AZAI_CAND_LIGHT_HOLD_ONLY=1;$QNET"
        $OutDir = "match_results/fireable_vs_hardcode_ab_20261107"
        $Tag = "fvh"
        $BDesc = "B(硬编码 HOLD_ONLY)"
    }
    "pin" {
        $B_ENV = "$BASE;AZAI_CAND_MODE=pin;AZAI_CAND_VERBOSE=1"
        $OutDir = "match_results/fireable_vs_pin_ab_20261107"
        $Tag = "fvp"
        $BDesc = "B(pin)"
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:MVS_STDERR_SUFFIX = "1"
$env:AB_SEARCH_SUFFIX_TAG = "_$Tag"

Write-Host "=============================================================="
Write-Host "[fvh] A(fireable 66维, **不加** HOLD_ONLY) vs $BDesc   seeds=$($Seeds -join ',') jobs=$Jobs"
Write-Host "[fvh] A: AZAI_FEAT_FIREABLE=1 + AZAI_CKPT=checkpoints/posnet_A_k5_m32_fireable_m1.pt"
Write-Host "[fvh] B: AZAI_CAND_LIGHT_HOLD_ONLY=1 + AZAI_CKPT=checkpoints/posnet_A_k5_m32.pt"
Write-Host "[fvh] BASE 与 _us_vs_external.sh:68 逐字相同（$($BASE.Length) 字符）"
Write-Host "[fvh] $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=============================================================="

& $P -u code/test_match/ab_search_modes.py `
    --seeds $Seeds --jobs $Jobs --paired-sides `
    --out-dir $OutDir --flat-env $A_ENV --mcts-env $B_ENV `
    --resume --retry-invalid $Retry --game-timeout-s $GameTimeoutS `
    2>&1 | Tee-Object -FilePath "$OutDir/_run.log"
$rc = $LASTEXITCODE
Write-Host "[fvh] 结束 rc=$rc  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "[fvh] 分析："
Write-Host "  $P -u code/test_match/analyze_fireable_vs_hardcode_ab.py --out-dir $OutDir --stderr-tag $Tag --seeds $($Seeds -join ',')"
exit $rc
