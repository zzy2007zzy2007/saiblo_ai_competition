# β2 塌缩审计：把可疑的旧训练用 β2=0.9 重跑少量 epoch，与原版（β2=0.999）对比。
#
# 背景：docs/adam_beta2_collapse_20261102.md —— Adam 默认 β2=0.999 在"大模型解冻 + 弱/稀有信号"
# 下会把输出锁死在"全输出 ~先验"，症状与"优化到信息上限"无法肉眼区分。
# 本脚本是 docs/beta2_collapse_audit_20261102.md 的复现入口。
#
# 产物全部落在 `training_history/beta2_audit/`（已被 .gitignore 忽略），**不碰 checkpoints/**。
#
# 用法（PowerShell）：
#   pwsh -File code/test_match/beta2_audit/run_all.ps1              # 全部 4 组
#   pwsh -File code/test_match/beta2_audit/run_all.ps1 -Only value  # 只跑值网 terminal 组
param(
  [string]$Only = "all",
  [string]$Py = "D:\anaconda3\envs\pytorch-gpu\python.exe"
)

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path          # code/test_match/beta2_audit
$Repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $ScriptDir))   # 仓库根
Set-Location $Repo
$Out = "training_history/beta2_audit"
$Logs = "$Out/logs"
New-Item -ItemType Directory -Force -Path $Logs, "$Out/ckpt" | Out-Null
if (-not (Test-Path $Logs)) { throw "无法创建 $Logs（cwd=$((Get-Location).Path)）" }
$env:AZAI_TORCH_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
$env:PYTHONIOENCODING = "utf-8"

function Run([string]$tag, [string[]]$argv) {
  $log = "$Logs/$tag.log"
  Write-Host ("=" * 78)
  Write-Host "[run] $tag  $(Get-Date -Format 'HH:mm:ss')"
  Write-Host "[run] $Py $($argv -join ' ')"
  $t0 = Get-Date
  & $Py @argv *> $log
  $rc = $LASTEXITCODE
  $sec = [int](((Get-Date) - $t0).TotalSeconds)
  Write-Host ("[run] $tag rc=$rc  ${sec}s  -> $log")
  return $rc
}

$CK = "checkpoints/posnet_A_k5_m32.pt"
$CACHE = "training_history/value_retrain_v1/cache_snap1"
$rc_all = 0

# ---------------------------------------------------------------- A. 值网 terminal 回归
# 原训练：`_train_value_arms.sh` 的 terminal 臂（2026-11-01，value_net_retrain_v1）
#   3 epoch: val MSE 0.23550 → 0.21545（−8.5%），r +0.552 → +0.596
if ($Only -eq "all" -or $Only -eq "value") {
  foreach ($b2 in @("0.999", "0.9")) {
    $tag = "A_valnet_terminal_b$($b2.Replace('.',''))"
    $rc_all = (Run $tag @(
        "-u", "code/my_ai/az_intent/train_value_net.py",
        "--ckpt", $CK, "--cache", $CACHE,
        "--epochs", "5", "--lr", "3e-4", "--label-mode", "terminal",
        "--val-games", "20", "--freeze-bn", "--beta2", $b2,
        "--out", "$Out/ckpt/$tag.pt"))
  }
}

# ---------------------------------------------------------------- B. 位置网 soft-CE 蒸馏（解冻 trunk）
# 原训练：`code/my_ai/_train_prior_v2_12ep.sh`（2026-10-25，run 20261025_133144_prior_v2_train12）
#   loss 3.4933 → 3.4641(ep3) → **恒 3.4639 到 ep11**；留出 @1=13.8% @4=28.8% @24=82.9%
if ($Only -eq "all" -or $Only -eq "prior_v2") {
  foreach ($b2 in @("0.999", "0.9")) {
    $tag = "B_prior_v2_b$($b2.Replace('.',''))"
    $rc_all = (Run $tag @(
        "-u", "code/my_ai/train_prior_v2.py",
        "--pattern", "g93*.npz", "--epochs", "4", "--batch", "8",
        "--unfreeze", "trunk", "--lr", "1e-4", "--beta2", $b2,
        "--out", "$Out/ckpt/$tag.pt"))
  }
}

# ---------------------------------------------------------------- C. 位置网 z-score + hard CE（解冻 trunk）
# 原训练：`code/my_ai/_train_hard_ce.sh`（2026-10-27，run 20261027_153738_train_hard_ce）
#   loss 4.9776 → 4.3114（在降），但留出 @1 7.8% → 8.3/9.1/8.5/8.6 → **7.7%**（不动）
#   ⚠️ 本次 GPU 被另一批 `pmulti_net.py` 实验占用（实测每 epoch 慢 4 倍），C 组只跑 **2 epoch**：
#      4 epoch 版跑到 ep2 被中止，其 ep1/ep2（loss 4.9699/4.8479、@1 8.1/8.7%）与 2026-10-27 那次
#      12 epoch 的 ep1/ep2 一致 ⇒ 2 epoch 足够回答"β2 有没有把平台抬起来"。
if ($Only -eq "all" -or $Only -eq "prior_z") {
  foreach ($b2 in @("0.999", "0.9")) {
    $tag = "C_prior_z_hardce_b$($b2.Replace('.',''))"
    $rc_all = (Run $tag @(
        "-u", "code/my_ai/train_prior_z.py",
        "--pattern", "g93*.npz", "--epochs", "2", "--batch", "32", "--lr", "5e-4",
        "--unfreeze", "trunk", "--ce-weight", "1", "--ce-hard", "--eval-every", "1",
        "--beta2", $b2, "--out", "$Out/ckpt/$tag.pt"))
  }
}

# ---------------------------------------------------------------- D. 低质量值网 R² 天花板（32/3 Transformer）
# 原训练：`train_value_stream.py`（2026-10-19/27，runs lowq_value_f64_3seed / small_value_32_3）
#   val_R² 0.3764(ep1) → 0.4568(ep2) → 0.4638(ep3) → **0.45~0.47 抖到 ep10**（被当成"数据信息上限"）
if ($Only -eq "all" -or $Only -eq "stream") {
  foreach ($b2 in @("0.999", "0.9")) {
    $tag = "D_lowq_stream_b$($b2.Replace('.',''))"
    $rc_all = (Run $tag @(
        "-u", "code/my_ai/entity_transformer/train_value_stream.py",
        "--data", "training_history/distill_top2/lowq_f64", "--label-file", "label.npy",
        "--width", "32", "--blocks", "3", "--seeds", "0", "--epochs", "4",
        "--batch-size", "512", "--shard-games", "50", "--val-games", "500",
        "--beta2", $b2, "--out-dir", "$Out/ckpt/$tag",
        "--log-file", "$Logs/$tag.stream.log"))
  }
}

# ---------------------------------------------------------------- E. 类头 CE（数据已不存在那条线的**复刻**）
# 原训练：`code/my_ai/az_intent/train_class_outcome.py`（2026-10-05~10-11，数据已不存在）
#   历史读数：「loss 7.46→1.88 但跨局面 logit std 恒 0.023（常数基准≈0.02）」= 输出停在先验
#   这里用现存的 `qnet_action/cache`（同一 encoder、同一"实际执行类"目标）复刻同样的任务。
if ($Only -eq "all" -or $Only -eq "action_ce") {
  foreach ($b2 in @("0.999", "0.9")) {
    $tag = "E_action_ce_b$($b2.Replace('.',''))"
    $rc_all = (Run $tag @(
        "-u", "code/test_match/beta2_audit/train_action_ce.py",
        "--epochs", "3", "--beta2", $b2, "--out", "$Out/ckpt/$tag.pt"))
  }
}

Write-Host ("=" * 78)
Write-Host "[done] 全部跑完（最后 rc=$rc_all）"
exit $rc_all
