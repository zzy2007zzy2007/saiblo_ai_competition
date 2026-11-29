"""NaN 防护回归：
1) 造一个含 NaN/Inf 的假 run（各种位置：标量、dict、list、meta），
2) 过一遍 `payload_progress` + `json.dumps(allow_nan=False)`（= 服务器实际路径），
3) 起 HTTP 请求打 `/api/progress`、`/api/runs`、`/api/sources`、`/api/source?name=ppo_train`，
   全部必须 200，且 NaN 位置变成 null / 显示 `—`。
4) 打完删掉假 run。
"""
import json
import math
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, "code")
import check_progress as cp  # noqa: E402
import check_progress_web as cw  # noqa: E402

BASE = "http://127.0.0.1:8770"
FAKE = cp.HIST / "_tmp_nan_check"

ROW = {
    "iter": 0, "games": 2, "decisions": 100, "hold_pct": 50.0,
    "class_hist": [10, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 5, 6, 0, 0, 7, 0, 0, 50],
    # 标量 NaN / Inf
    "goal_bias_p_eff": float("nan"),
    "goal_bias_eta_scale": float("inf"),
    "explore_beta": float("-inf"),
    # dict 里 NaN
    "goal_bias_w_sum": float("nan"),
    "goal_bias_n_draw": {"5": 3, "9": float("nan")},
    "goal_bias_eta_eff": {"5": float("inf"), "9": 10.8},
    # list 里 NaN + 数组通道
    "explore_counts": [1, 2, float("nan")] + [0] * 21,
    "explore_avail_counts": [float("inf")] + [0] * 23,
    "coins_hist": [1, 2, 3, 4, 5],
    "coins_p50": float("nan"),
    "anneal_Mp": 150.0,
}


def make_fake():
    if FAKE.exists():
        shutil.rmtree(FAKE)
    FAKE.mkdir(parents=True)
    with (FAKE / "train.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(ROW, allow_nan=True) + "\n")   # 故意写出 NaN 字面量（trainer 就是这样）
    (FAKE / "status.txt").write_text("total=1 done=1 W=1 L=1\n", encoding="utf-8")


def find_nonfinite(o, path=""):
    out = []
    if isinstance(o, float) and not math.isfinite(o):
        out.append(path or "<root>")
    elif isinstance(o, dict):
        for k, v in o.items():
            out += find_nonfinite(v, f"{path}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            out += find_nonfinite(v, f"{path}[{i}]")
    return out


def http_json(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=20) as r:
            body = r.read().decode("utf-8")
            return r.status, json.loads(body)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:200]
    except Exception as e:                                  # noqa: BLE001
        return 0, repr(e)


def find_nan_run():
    """找一个真的含 NaN/Infinity 字面量的 run（trainer 写的），验证真数据路径。"""
    for p in sorted(cp.HIST.iterdir(), key=lambda q: q.name):
        f = p / "train.jsonl"
        if not f.is_file():
            continue
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            continue
        if not lines:
            continue
        if "NaN" in lines[-1] or "Infinity" in lines[-1]:
            return p
    return None


def main():
    make_fake()
    results = []
    try:
        # ---- 纯内存路径：payload → dumps(allow_nan=False)
        p = cw.payload_progress(FAKE)
        bad = find_nonfinite(p)
        dumps_ok = True
        try:
            json.dumps(p, ensure_ascii=False, allow_nan=False)
        except ValueError as e:
            dumps_ok = False
            results.append(("dumps(payload)", False, str(e)))
        results.append(("payload 里没有非有限值", not bad, f"{len(bad)} 个 {bad[:5]}"))
        results.append(("dumps(allow_nan=False) 不抛", dumps_ok, ""))

        # ---- HTTP 路径（服务器实际代码）
        for path in ("/api/progress?run=_tmp_nan_check", "/api/runs", "/api/sources",
                     "/api/source?name=ppo_train&light=1"):
            code, data = http_json(path)
            ok = code == 200
            results.append((f"HTTP 200 {path}", ok, "" if ok else f"{code} {data}"))

        # ---- 真 run：找一个**真的**含 NaN 字面量的（不写死 run 名 —— 坏 run 会被清理，
        #      例如原来触发 500 的 `ppo_v3_e30_count_100it` 后来就被删了）
        real = find_nan_run()
        if real is None:
            results.append(("含 NaN 的真 run（没有则跳过）", True, "SKIP：当前没有写出 NaN 的 run"))
        else:
            code, data = http_json(f"/api/progress?run={real.name}")
            results.append((f"HTTP 200 真 NaN run（{real.name}）", code == 200,
                            "" if code == 200 else str(data)[:200]))
            if code == 200 and isinstance(data, dict):
                meta = data.get("meta_rows") or []
                bad = [m for m in meta if any(isinstance(v, float) and not math.isfinite(v) for v in m.values())]
                results.append(("该 run 的 meta_rows 里非有限值已变 null", not bad, f"{len(bad)} 个"))
                results.append(("该 run 行数 > 0", len(data.get("rows") or []) > 0,
                                f"rows={len(data.get('rows') or [])}"))
    finally:
        if FAKE.exists():
            shutil.rmtree(FAKE)

    print()
    ok_all = True
    for name, ok, extra in results:
        ok_all &= bool(ok)
        print(("  PASS  " if ok else "  FAIL  ") + name + ("" if not extra else f"   [{extra}]"))
    print("\n结论:", "全部通过" if ok_all else "有失败项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
