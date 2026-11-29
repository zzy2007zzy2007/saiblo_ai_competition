"""M36 离线诊断：**cd × coins 的二维交互** —— "闪电快好 & 钱不够 ⇒ 拆塔" 这个 AND 假说。

为什么之前没测到（父任务 2026-11-21）：今晚的诊断只看 **一维边际**
（`P(类|cd)` 平滑单调、`P(类|coins)` 单调），**两者的二维格子从未算过**。

## 做什么
对每个 ckpt（默认 `m5_long/iter0200` 线性头 + `E2/iter0040` MLP 头 64）：
1. 自对弈 2 局（真 facade），逐决策记录：可用类、masked softmax 概率、**我方闪电 cd**
   （`weapon_cooldowns[player][1]`，注意列 0 恒 0）、**我方金币**；
2. 报 **P(DOWNGRADE | cd 桶 × coins 桶)** 二维表（同时报 P(BUILD) 与格内 n，n<10 标灰）；
3. 报总 `P(DOWN)`、`P(BUILD)`、`P(LIGHT)`，以及 ops/局（churn 的直接读数）。

## 判据
* **cd 小 AND coins<90** 那格的 P(DOWN) 显著高于 **cd 大 AND coins<90** ⇒ **交互存在**（假说成立）；
* 各 cd 行几乎相同（只随 coins 变）⇒ **无交互**（假说被否）。

## 跨 ckpt
MLP 头的表**形状不同**（交互被表达、churn 更少）⇒ 非线性确实能修；
形状几乎相同 ⇒ 非线性不是约束（E2 vs E1 的 62.5% 就只是噪声）。

用法： python _tmp_cd_coins_2d.py [n_games] [ckpt ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
for p in (REPO, REPO / "code", REPO / "Ant-Game"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CD_BINS = [(0, 0), (1, 5), (6, 15), (16, 25), (26, 40)]
COIN_BINS = [(0, 29), (30, 59), (60, 89), (90, 10**9)]
DOWN, BUILD, LIGHT, HOLD = 16, 0, 17, 23


def label(bins, v: int) -> int:
    for i, (lo, hi) in enumerate(bins):
        if lo <= v <= hi:
            return i
    return -1


def collect(ckpt: str, n_games: int = 2) -> list[tuple]:
    from my_ai.az_intent.ppo_v3 import masked_log_softmax
    from my_ai.az_intent.ppo_v3_collect import default_feat, make_facade, policy_spec
    from my_ai.az_intent.ppo_v3_pos import available_classes, decode_action
    from my_ai.az_intent.ppo_v3_train import load_ckpt

    pol, _ = load_ckpt(ckpt, device="cpu")
    pol.eval()
    feat = default_feat()
    macro = tuple(int(c) for c in policy_spec(pol, ckpt_path=None)["macro"])
    out = []
    for gi in range(n_games):
        st = make_facade(7000000 + gi, what=f"2d {Path(ckpt).stem}")
        gen = torch.Generator().manual_seed(7000000 + gi)
        for _r in range(500):
            if st.terminal:
                break
            for pl in (0, 1):
                av = available_classes(st, int(pl), macro=macro)
                if not av:
                    continue
                obs = feat.encode_observation(st, int(pl), np.zeros(96))
                mask = np.zeros(len(macro), dtype=bool)
                for m_id, _c in av:
                    mask[int(m_id)] = True
                with torch.no_grad():
                    lg = pol({"board": torch.from_numpy(np.asarray(obs["board"], np.float32)).unsqueeze(0),
                              "stats": torch.from_numpy(np.asarray(obs["stats"], np.float32)).unsqueeze(0)})
                    lp = masked_log_softmax(lg.view(1, -1),
                                            torch.from_numpy(mask).view(1, -1))[0]
                pr = lp.exp().cpu().numpy()
                prob = {int(c): float(pr[i]) for i, c in enumerate(macro)}
                cd = int(st.weapon_cooldowns[int(pl)][1])     # ⚠️ 列 1（列 0 恒 0）
                coins = int(st.coins[int(pl)])
                out.append((cd, coins, prob))
                # 采样一手（与训练同分布）
                m_id = int(torch.multinomial(lp.exp(), 1, generator=gen).item())
                op = decode_action(st, int(pl), int(macro[m_id]))
                if op is not None and st.can_apply_operation(int(pl), op):
                    st.apply_operation_list(int(pl), [op])
            if st.terminal:
                break
            st.advance_round()
    return out


def table(points: list[tuple]) -> None:
    cnt = np.zeros((len(CD_BINS), len(COIN_BINS)))
    pd = np.zeros_like(cnt)
    pb = np.zeros_like(cnt)
    for cd, coins, prob in points:
        i, j = label(CD_BINS, cd), label(COIN_BINS, coins)
        if i < 0 or j < 0:
            continue
        cnt[i, j] += 1
        pd[i, j] += prob.get(DOWN, 0.0)
        pb[i, j] += prob.get(BUILD, 0.0)

    def show(name, acc):
        print(f"\n  {name}（行=cd 桶，列=coins 桶；格内 n<10 标 ~）")
        def _cn(j):
            hi = COIN_BINS[j][1]
            return f"c{COIN_BINS[j][0]}-" + ("inf" if hi >= 10**8 else str(hi))
        hdr = "    " + "".join(f"{_cn(j):>14s}" for j in range(len(COIN_BINS)))
        print(hdr)
        for i, (lo, hi) in enumerate(CD_BINS):
            row = f"    cd{lo}-{hi:<3d}"
            for j in range(len(COIN_BINS)):
                n = int(cnt[i, j])
                if n == 0:
                    row += f"{'--':>14s}"
                else:
                    v = 100.0 * acc[i, j] / n
                    row += f"{f'{v:5.1f}% (n={n})' if n >= 10 else f'~{v:4.1f}% (n={n})':>14s}"
            print(row)

    show("P(DOWNGRADE)", pd)
    show("P(BUILD)", pb)

    n = max(sum(cnt.flatten()), 1)
    tot = {k: 100.0 * sum(p.get(k, 0.0) for _c, _m, p in points) / n for k in (DOWN, BUILD, LIGHT, HOLD)}
    print(f"\n  总计（{int(n)} 个决策点）：P(DOWN)={tot[DOWN]:.1f}%  P(BUILD)={tot[BUILD]:.1f}%  "
          f"P(LIGHT)={tot[LIGHT]:.1f}%  P(HOLD)={tot[HOLD]:.1f}%")


def main(argv: list[str]) -> int:
    n_games = int(argv[1]) if len(argv) > 1 else 2
    ckpts = argv[2:] or ["training_history/ppo_v3_m5_long/iter0200.pt",
                         "training_history/ppo_v3_e2_s1hp_mlp/iter0040.pt"]
    for ck in ckpts:
        print(f"\n{'='*90}\n{ck}\n{'='*90}")
        pts = collect(ck, n_games)
        if not pts:
            print("  没有采到决策点")
            continue
        table(pts)
    print("\n判据：'cd 小 AND coins<90' 那格的 P(DOWN) 显著高于 'cd 大 AND coins<90' ⇒ 交互存在；"
          "\n      各 cd 行几乎相同 ⇒ 无交互（假说被否）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
