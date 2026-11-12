"""把重训臂的 `value_state` 嫁接到现役 ckpt 上（cosmetic 之外的**逐位**校验）（2026-11-08）。

用法：
    python code/test_match/graft_value_state.py \
        --base checkpoints/posnet_A_k5_m32.pt \
        --arm training_history/value_retrain_v1/arm_abs50.pt \
        --out checkpoints/abs50_grafted.pt
    python code/test_match/graft_value_state.py --verify checkpoints/abs50_grafted.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 值网的架构开关：必须跟 value_state 一起搬，否则 load_state_dict 会错/静默用错配置
VALUE_FLAGS = ("value_no_bn", "value_gn", "value_gn_groups", "value_value_pool",
               "no_bn", "gn", "gn_groups", "value_pool", "stats_dim")


def load(p: Path) -> dict:
    return torch.load(p, map_location="cpu", weights_only=False)


def graft(base_p: Path, arm_p: Path, out_p: Path) -> int:
    base, arm = load(base_p), load(arm_p)
    out = dict(base)                       # class/pos 及所有元数据照抄
    out["value_state"] = arm["value_state"]
    moved = []
    for k in VALUE_FLAGS:
        if k in arm and arm.get(k) != base.get(k):
            out[k] = arm[k]
            moved.append((k, base.get(k), arm[k]))
    for k, a, b in moved:
        print(f"  [flag] {k}: {a!r} -> {b!r}")
    out["graft_source"] = str(arm_p)
    out["graft_base"] = str(base_p)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_p)
    print(f"[graft] {out_p}  ({out_p.stat().st_size/1048576:.1f} MB)")

    def cmp(x, y, nm):
        a, b = x[nm], y[nm]
        ka, kb = list(a.keys()), list(b.keys())
        if ka != kb:
            print(f"  [{nm}] key 顺序不同（{len(ka)} vs {len(kb)}）")
        worst = 0.0
        for k in ka:
            if k not in b:
                return False, f"{nm}.{k} 缺失"
            d = float((a[k].float() - b[k].float()).abs().max()) if a[k].dtype.is_floating_point \
                else float((a[k] != b[k]).sum())
            worst = max(worst, d)
        return worst == 0.0, f"max|Δ|={worst}"

    # 嫁接后的 value_state 应**逐位等于 arm**、且**不同于 base**
    ok_c, msg_c = cmp(out, base, "class_state")
    ok_p, msg_p = cmp(out, base, "pos_state")
    same_arm = all(torch.equal(out["value_state"][k], arm["value_state"][k])
                   for k in arm["value_state"])
    n_diff_base = sum(0 if torch.equal(out["value_state"][k], base["value_state"][k]) else 1
                      for k in base["value_state"] if k in out["value_state"])
    print(f"[verify] class_state 与 base 逐位相同: {ok_c} ({msg_c})")
    print(f"[verify] pos_state   与 base 逐位相同: {ok_p} ({msg_p})")
    print(f"[verify] value_state 与 arm 逐位相同: {same_arm}；"
          f"与 base 不同的张量: {n_diff_base}/{len(base['value_state'])}")
    return 0 if (ok_c and ok_p and same_arm and n_diff_base > 0) else 1


#: 值网 state_dict 里**本来就该相同**的非学习项（2026-11-12 修：旧版把这两类也算进"应不同"的
#: 分母，导致 `v1_terminal_grafted.pt` 被误判 ❌——39 个 BN running buffer 因为 `--freeze-bn` 冻结，
#: 10 个 action_map_conv/policy_* 因为 `train_value_net.py` 只对 `model(...)["value"]` 反传而拿不到梯度）
_FROZEN_BUFFER_SUFFIX = ("running_mean", "running_var", "num_batches_tracked")
_UNUSED_PARAM_PREFIX = ("action_map_conv.", "policy_base.", "policy_heads.")


def _tensor_class(k: str) -> str:
    if k.endswith(_FROZEN_BUFFER_SUFFIX):
        return "frozen_bn_buffer"
    if k.startswith(_UNUSED_PARAM_PREFIX):
        return "unused_policy_head"
    return "learned_param"


def verify(p: Path, base_p: Path) -> int:
    d, base = load(p), load(base_p)
    ok = True
    for nm in ("class_state", "pos_state"):
        bad = [k for k in d[nm] if not torch.equal(d[nm][k], base[nm][k])]
        same_keys = list(d[nm].keys()) == list(base[nm].keys())
        print(f"[verify] {p.name} {nm}: 逐位相同={not bad}（key 一致={same_keys}，"
              f"不同张量 {len(bad)} 个）")
        ok &= (not bad) and same_keys

    vb, vd = set(base["value_state"]), set(d["value_state"])
    stat: dict[str, list[bool]] = {}
    for k in d["value_state"]:                     # True = 与现役相同
        same = (k in base["value_state"]
                and torch.equal(d["value_state"][k], base["value_state"][k]))
        stat.setdefault(_tensor_class(k), []).append(same)
    n_same_all = sum(sum(v) for v in stat.values())
    print(f"[verify] value_state: 与现役**相同**的张量 {n_same_all}/{len(vd)}；key 一致={vb == vd}")
    for cat, flags in sorted(stat.items()):
        print(f"          · {cat:<20} {len(flags):>3} 个：与现役相同 {sum(flags)} 个"
              f"（不同 {len(flags) - sum(flags)} 个）")
    learned = stat.get("learned_param", [])
    n_l, n_l_same = len(learned), sum(learned)
    # 判据：真正参与训练的学习参数必须绝大多数不同（≤20% 相同），frozen/未用的项不问
    ok_val = n_l > 0 and n_l_same <= 0.2 * n_l
    # 强校验：value_state 必须与 graft_source 指的那个臂**逐位相同**
    src = d.get("graft_source")
    ok_arm = True
    if src:
        sp = Path(src) if Path(src).is_absolute() else REPO / src
        if sp.exists():
            arm = load(sp)
            badk = [k for k in d["value_state"]
                    if k not in arm["value_state"]
                    or not torch.equal(d["value_state"][k], arm["value_state"][k])]
            ok_arm = not badk
            print(f"[verify] value_state 与 graft_source（{Path(src).name}）逐位相同={ok_arm}"
                  f"（不同 {len(badk)} 个）")
        else:
            print(f"[verify] ⚠️ graft_source 文件不存在，跳过逐位比对：{sp}")
    print(f"[verify] 结论: "
          f"{'✅ class/pos 逐位相同、value 已换（学习参数 ' + str(n_l - n_l_same) + '/' + str(n_l) + ' 不同）' if (ok and ok_val and ok_arm) else '❌'}")
    return 0 if (ok and ok_val and ok_arm) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--arm")
    ap.add_argument("--out")
    ap.add_argument("--verify")
    a = ap.parse_args()
    base = REPO / a.base
    if a.verify:
        return verify(REPO / a.verify, base)
    if not (a.arm and a.out):
        raise SystemExit("need --arm/--out or --verify")
    return graft(base, REPO / a.arm, REPO / a.out)


if __name__ == "__main__":
    raise SystemExit(main())
