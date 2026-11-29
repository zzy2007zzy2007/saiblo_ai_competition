# Wait for the active 50-iter no-Q run, then reproduce iter 31/41 and report raw advantages.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = 'D:/anaconda3/envs/pytorch-gpu/python.exe'
$bash = 'D:/Program Files/Git/bin/bash.exe'
$run = Join-Path $root 'training_history/ppo_e3_vsep_g99_tierandom_noq_50x64_20261129'
$log = Join-Path $run 'class_advantage_watch.log'
$trainPid = 19856
Set-Location $root

function Write-Watch([string] $message) {
    ('[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $message) |
        Out-File -FilePath $log -Append -Encoding utf8
}

Write-Watch 'Waiting for no-Q train to complete.'
while (Get-Process -Id $trainPid -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 45
}
if (-not (Test-Path (Join-Path $run 'iter0050.pt'))) {
    Write-Watch 'Stopped: iter0050.pt missing; training did not complete.'
    exit 2
}
$nRows = (Get-Content (Join-Path $run 'train.jsonl') | Measure-Object -Line).Lines
if ($nRows -ne 50) {
    Write-Watch "Stopped: expected 50 train rows, got $nRows."
    exit 2
}
Write-Watch 'Training completed. Starting sequential replay probes.'

foreach ($spec in @(@{ck=30; end=31; row=30}, @{ck=40; end=41; row=40})) {
    # Baseline is six resident Python processes (dashboard, keepawake, other
    # legacy helpers); 8 workers + coordinator keeps the total at 15.
    while (@(Get-Process python -ErrorAction SilentlyContinue).Count -gt 6) {
        Write-Watch 'Another Python job is active; postponing replay.'
        Start-Sleep -Seconds 60
    }
    $ck = ('iter{0:d4}.pt' -f $spec.ck)
    $tag = ('iter{0:d2}' -f $spec.end)
    $buffer = "training_history/ppo_e3_noq_adv_$tag/buffer.pt"
    $outDir = "training_history/ppo_e3_noq_adv_$tag"
    $report = "training_history/ppo_e3_noq_adv_$tag/class_advantage.json"
    Write-Watch "Collecting $tag from $ck."
    & $bash code/run_logged.sh "e3_noq_adv_collect_$tag" env `
        PYTHONIOENCODING=utf-8 AZAI_S1HP_TIEBREAK=random AZAI_S1HP_TIEBREAK_SEED=53 `
        AZAI_PPO_V3_POS_MAX_MS=1500 $python -u code/my_ai/az_intent/ppo_v3_train.py `
        --arch small --pos-source s1hp --head-mlp 64 --critic vsep --gae-lam 1.0 `
        --resume "training_history/ppo_e3_vsep_g99_tierandom_noq_50x64_20261129/$ck" `
        --resume-allow-missing-explore-state 1 --collect-iter-index $spec.row `
        --iters $spec.end --iters-mode total --collect-only --games-per-iter 64 --workers 8 `
        --max-rounds 512 --gamma 0.99 --aux-lambda 0 --minibatch 4096 --seed 31 --device cuda `
        --save-buffer $buffer --out-dir $outDir *>> $log
    if ($LASTEXITCODE -ne 0) {
        Write-Watch "Collect $tag failed with exit $LASTEXITCODE."
        exit $LASTEXITCODE
    }
    Write-Watch "Reporting $tag."
    & $bash code/run_logged.sh "e3_noq_adv_report_$tag" env PYTHONIOENCODING=utf-8 `
        $python -u code/test_match/report_ppo_class_advantage.py `
        --buffer $buffer `
        --ckpt "training_history/ppo_e3_vsep_g99_tierandom_noq_50x64_20261129/$ck" `
        --train-jsonl "training_history/ppo_e3_vsep_g99_tierandom_noq_50x64_20261129/train.jsonl" `
        --iter $spec.row --out $report --gamma 0.99 --device cuda *>> $log
    if ($LASTEXITCODE -ne 0) {
        Write-Watch "Report $tag failed with exit $LASTEXITCODE."
        exit $LASTEXITCODE
    }
    Write-Watch "Finished $tag."
}
Write-Watch 'Both reports completed.'
