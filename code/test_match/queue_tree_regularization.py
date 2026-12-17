"""Follow the original B16 run, then complete the 2 × 2 regularization experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = "tree_ppo_c090_20x64_20261217"
ARMS = [
    ("tree_ppo_c090_l2_20x64_20261217", "--correction-l2", "0.01"),
    ("tree_ppo_c090_wd_20x64_20261217", "--weight-decay", "0.1"),
    ("tree_ppo_c090_l2_wd_20x64_20261217", "--correction-l2", "0.01", "--weight-decay", "0.1"),
]
HISTORY = ROOT / "training_history"


def completed(name):
    run, = (HISTORY / "runs").glob("*_" + name)
    for _ in range(120):
        meta = (run / "meta.txt").read_text(encoding="utf8").splitlines()
        rc = [line for line in meta if line.startswith("exit_code:")]
        if rc:
            if rc != ["exit_code: 0"]:
                raise RuntimeError((name, rc))
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"{name} wrapper did not finish")
    folder = HISTORY / name
    rows = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines()]
    if (len(rows) != 20 or not (folder / "iter0020.pt").is_file()
            or any(r["iter"] != i or r["terminal_games"] != 64 or
                   max(r["q_max_error"], r["ratio_epoch0_logerr"]) > 1e-4
                   for i, r in enumerate(rows))):
        raise RuntimeError(f"{name} incomplete or invalid")
    print(name, "completed", rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bash", required=True)
    parser.add_argument("--base-pid", required=True, type=int)
    args = parser.parse_args()
    import psutil
    if psutil.pid_exists(args.base_pid):
        proc = psutil.Process(args.base_pid)
        if BASE not in " ".join(proc.cmdline()):
            raise RuntimeError("Unexpected process for baseline")
        print("Waiting for", proc.pid, BASE, flush=True)
        proc.wait()
    reference = completed(BASE)
    exe = Path(sys.executable)
    python = "/" + exe.drive[0].lower() + exe.as_posix()[2:]
    for name, *options in ARMS:
        if not (HISTORY / name).exists():
            print("Starting", name, *options, flush=True)
            subprocess.run([
                args.bash, "code/run_logged.sh", name, "env", "PYTHONUTF8=1",
                "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                "AZAI_FEAT_FAST_BOARD=1", python, "-u", "code/my_ai/az_intent/ppo_tree_train.py",
                "--out-dir", "training_history/" + name, "--games", "64", "--workers", "10",
                "--iters", "20", "--budget", "16", "--seed", "51236000", *options,
            ], cwd=ROOT, check=True)
        rows = completed(name)
        for key in ("actions", "decisions", "hp_diff"):
            if rows[0][key] != reference[0][key]:
                raise RuntimeError(f"{name} initial self-play differed in {key}")
    print("All four arms complete", flush=True)


if __name__ == "__main__":
    main()
