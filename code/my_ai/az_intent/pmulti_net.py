"""多重集输出网 P_multi(s)（行为克隆）+ 偏导探针 + 串成 V_chain(s)=Q(s, P_multi(s))。

① P_multi：局面（42 stats + board）→ 24 维多重集向量（每维 = 该类动作在多重集里的数量，
   与 Q 网动作编码同一套：0-15 塔 / 16 降级 / 17 闪电 / 18-20 超武 / 21-22 基地 / 23 HOLD）。
   复用值网 encoder（冻结），输出过 softplus 保证非负；目标 = chosen 动作多重集（cache 的 action.npy），MSE。
② 偏导：autograd ∂输出[c]/∂coins（stats[22]）、∂输出[c]/∂cd（stats[26]），按金币/cd 分层。
③ V_chain(s) = Q_terminal(s, P_multi(s))：P_multi 输出当 Q 网（terminal，冻结）动作输入，
   测 ∂V_chain/∂coins、条件斜率比、90 币折点。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO / "Ant-Game", _REPO / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from my_ai.az_intent.az_selfplay import load_three_models
from my_ai.az_intent.qnet_action import load_cache, _game_offsets, N_CLASS, HOLD, CD_IDX

HP_SCALE = 20.0
COIN_IDX = 22


class PMultiNet(nn.Module):
    """state → 24 维多重集（softplus 非负）。encoder 冻结。"""

    def __init__(self, value_model, head_dim: int = 128, train_encoder: bool = False):
        super().__init__()
        self.encoder = value_model
        self.train_encoder = bool(train_encoder)
        if not self.train_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        else:
            for p in self.encoder.parameters():
                p.requires_grad = False
            for name, p in self.encoder.named_parameters():
                if name.startswith("stats_mlp") or name.startswith("initial_conv.0") \
                        or ".conv1." in name or ".conv2." in name:
                    p.requires_grad = True
        self.encoder.eval()
        self.state_dim = int(value_model.LATENT_DIM) * (int(value_model.value_mult) + 1)
        self.p_head = nn.Sequential(
            nn.Linear(self.state_dim, head_dim), nn.ReLU(),
            nn.Linear(head_dim, N_CLASS), nn.Softplus(),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, board, stats):
        if self.train_encoder:
            se = self.encoder(board, stats)["state_emb"]   # 梯度流回 encoder conv/linear
        else:
            with torch.no_grad():
                se = self.encoder(board, stats)["state_emb"]
        return self.p_head(se)

    def forward_grad(self, board, stats):
        se = self.encoder(board, stats)["state_emb"]   # 梯度流回 stats
        return self.p_head(se)


class VChain(nn.Module):
    """V_chain(s) = Q(s, P_multi(s))：P_multi 输出 → Q 网动作路径。两个 encoder 共享同一冻结 value_model。"""

    def __init__(self, value_model, p_head, q_action_mlp, q_head):
        super().__init__()
        self.encoder = value_model
        self.p_head = p_head
        self.q_action_mlp = q_action_mlp
        self.q_head = q_head
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, board, stats):
        se = self.encoder(board, stats)["state_emb"]
        p = self.p_head(se)                  # 24 维 soft multiset
        a = self.q_action_mlp(p)
        return self.q_head(torch.cat([se, a], dim=1)).squeeze(-1)


def _load_value_model(ckpt_path, dev):
    _, _, vm = load_three_models(ckpt_path)
    vm.to(dev).eval()
    return vm


def train_main(args) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    counts = meta["counts"]
    offs = _game_offsets(counts)
    N = int(counts.sum())
    vm = _load_value_model(args.ckpt, dev)
    model = PMultiNet(vm, train_encoder=args.unfreeze_encoder).to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[pmulti:train] N={N} 可训参数 {n_tr:,}（{'encoder 解冻 conv/linear + p_head' if args.unfreeze_encoder else 'p_head；encoder 冻结'}）",
          flush=True)

    rng = np.random.default_rng(args.seed)
    gi = rng.permutation(len(counts))
    val_g = set(int(x) for x in gi[:args.val_games])
    val_idx = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in sorted(val_g)])
    tr_idx = np.concatenate([np.arange(offs[g], offs[g + 1])
                             for g in range(len(counts)) if g not in val_g])
    print(f"[pmulti:train] train {len(tr_idx)} / val {len(val_idx)}", flush=True)

    # 过采样（样本复制）：把训练集按 argmax 类做"类均衡"——每类等量采样（有放回），
    # 总规模 ≈ 原训练集。与 --weight（加权 loss）对比：梯度更匀、不靠大权重尖刺。
    tgt = np.asarray(a, dtype=np.float32)
    if args.oversample:
        tr_cls = tgt[tr_idx].argmax(axis=1)
        present = np.unique(tr_cls)
        n_per = max(1, len(tr_idx) // len(present))
        os_rng = np.random.default_rng(args.seed + 777)
        bal = []
        for c in present:
            ci = tr_idx[tr_cls == c]
            bal.append(ci[os_rng.choice(len(ci), n_per, replace=True)])
        tr_idx = np.concatenate(bal)
        print(f"[pmulti:train] 过采样：{len(present)} 类 × {n_per} = {len(tr_idx)} 个训练样本（类均衡）",
              flush=True)

    # 二进制均衡（lightning-only 专用）：按任务正负类（ch17>0 vs ==0）做 50/50 均衡，
    # 而非 24 类 argmax（后者闪电只占 1/11≈9%）。这才匹配"放不放闪电"这个二进制任务。
    if args.binary_balance and args.lightning_only:
        pos = tr_idx[tgt[tr_idx, 17] > 0.5]
        neg = tr_idx[tgt[tr_idx, 17] <= 0.5]
        os_rng = np.random.default_rng(args.seed + 888)
        pos_up = pos[os_rng.choice(len(pos), len(neg), replace=True)]
        tr_idx = np.concatenate([pos_up, neg])
        print(f"[pmulti:train] 二进制均衡：闪电 {len(pos_up)} + 非闪电 {len(neg)} = {len(tr_idx)}（50/50）",
              flush=True)

    if args.unfreeze_encoder:
        enc_params = [p for n, p in model.encoder.named_parameters() if p.requires_grad]
        head_params = [p for p in model.p_head.parameters()]
        opt = torch.optim.Adam([{"params": enc_params, "lr": args.encoder_lr},
                                {"params": head_params, "lr": args.lr}],
                               betas=(args.beta1, args.beta2))
    else:
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                               betas=(args.beta1, args.beta2))
    tgt = np.asarray(a, dtype=np.float32)

    # 反频率加权（稀有类如闪电 1% 不被 MSE 回归到均值 0）：w = min(1/freq, cap)，按 argmax 类。
    # 只对 freq>0 的类加权，并归一化到"训练样本平均权重 = 1"（保持 loss 尺度稳定）。
    sample_w = None
    if args.weight:
        tr_cls = tgt[tr_idx].argmax(axis=1)
        freq = np.bincount(tr_cls, minlength=N_CLASS).astype(np.float64) / len(tr_cls)
        cap = args.weight_cap
        w_cls = np.zeros(N_CLASS, dtype=np.float64)
        for c in range(N_CLASS):
            if freq[c] > 0:
                w_cls[c] = min(1.0 / freq[c], cap)
        w_cls = w_cls * (len(tr_cls) / max(float(w_cls[tr_cls].sum()), 1e-9))
        sample_w = w_cls[tr_cls].astype(np.float32)
        print(f"[pmulti:train] 反频率加权：w_cls = " +
              " ".join(f"{c}:{w_cls[c]:.2f}" for c in (0, 16, 17, 23)) + f"（cap={cap}）", flush=True)

    def evaluate(idx):
        model.eval()
        pr = np.zeros((len(idx), N_CLASS), dtype=np.float32)
        for i in range(0, len(idx), args.batch_size):
            j = idx[i:i + args.batch_size]
            bb = torch.from_numpy(np.asarray(b[j], np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(s[j], np.float32)).to(dev)
            with torch.no_grad():
                pr[i:i + len(j)] = model(bb, ss).cpu().numpy()
        tg = tgt[idx]
        mse = float(((pr - tg) ** 2).mean())
        pred_cls = pr.argmax(axis=1)
        true_cls = np.where(tg.sum(axis=1) > 0, tg.argmax(axis=1), HOLD)
        acc = float((pred_cls == true_cls).mean())
        lig_true = tg[:, 17] > 0.5
        r = {"mse": mse, "acc": acc,
             "lig_mse": float(((pr[:, 17] - tg[:, 17]) ** 2).mean()),
             "lig_mean_true": float(pr[lig_true, 17].mean()) if lig_true.any() else float("nan"),
             "lig_mean_false": float(pr[~lig_true, 17].mean())}
        return r

    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(tr_idx))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            j = tr_idx[order[i:i + args.batch_size]]
            bb = torch.from_numpy(np.asarray(b[j], np.float32)).to(dev)
            ss = torch.from_numpy(np.asarray(s[j], np.float32)).to(dev)
            vv = torch.from_numpy(np.asarray(tgt[j], np.float32)).to(dev)
            out = model(bb, ss)
            if args.lightning_only:
                # 只监督闪电通道（17），其余 23 通道不训（评估网络表达能力）
                d = out[:, 17] - vv[:, 17]
                if args.cosh:
                    loss = (torch.cosh(args.cosh_scale * d) - 1).mean()   # Σ偶次幂的解析闭式
                elif args.l4_weight > 0:
                    loss = (d ** 2 + args.l4_weight * d ** 4).mean()   # L2+λL4 = 加权L2
                elif args.power == 2:
                    loss = (d ** 2).mean()
                else:
                    loss = (d.abs() ** args.power).mean()
            elif sample_w is None:
                # 全 24 类多重集：--power 2=MSE，>2=高阶，--l4-weight>0=L2+λL4，--cosh=Σ偶次幂
                d = out - vv
                if args.cosh:
                    loss = (torch.cosh(args.cosh_scale * d) - 1).mean()
                elif args.l4_weight > 0:
                    loss = (d ** 2 + args.l4_weight * d ** 4).mean()
                elif args.power == 2:
                    loss = (d ** 2).mean()
                else:
                    loss = (d.abs() ** args.power).mean()
            else:
                ww = torch.from_numpy(sample_w[order[i:i + args.batch_size]]).to(dev)
                loss = ((out - vv) ** 2 * ww.unsqueeze(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        r = evaluate(val_idx)
        if args.lightning_only:
            print(f"[pmulti:train] epoch {ep}/{args.epochs}  train MSE={tot/max(nb,1):.5f} | "
                  f"val 闪电MSE={r['lig_mse']:.5f}  闪电预测均值(真/假)="
                  f"{r['lig_mean_true']:.4f}/{r['lig_mean_false']:.4f}", flush=True)
        else:
            print(f"[pmulti:train] epoch {ep}/{args.epochs}  train MSE={tot/max(nb,1):.5f} | "
                  f"val MSE={r['mse']:.5f}  argmax命中率 {r['acc']*100:.1f}%", flush=True)
    save = {"p_head": model.p_head.state_dict(), "encoder_ckpt": args.ckpt,
            "state_dim": model.state_dim}
    if args.unfreeze_encoder:
        save["encoder_state"] = model.encoder.state_dict()
    torch.save(save, args.out)
    print(f"[pmulti:train] 保存 → {args.out}", flush=True)


def probe_main(args) -> None:
    dev = torch.device("cuda")
    b, s, a, player, coins, cd, meta = load_cache(args.cache)
    N = int(meta["counts"].sum())
    coins_np = np.asarray(coins); cd_np = np.asarray(cd)

    vm = _load_value_model(args.ckpt, dev)
    psd = torch.load(args.model, map_location="cpu", weights_only=False)
    pm = PMultiNet(vm, train_encoder=("encoder_state" in psd)).to(dev)
    pm.p_head.load_state_dict(psd["p_head"])
    if "encoder_state" in psd:
        pm.encoder.load_state_dict(psd["encoder_state"])
    pm.eval()

    # Q 网（terminal 冻结）
    qsd = torch.load(args.qnet, map_location="cpu", weights_only=False)
    qam = nn.Sequential(nn.Linear(N_CLASS, 64), nn.ReLU()).to(dev)
    qam.load_state_dict(qsd["action_mlp"])
    qh = nn.Sequential(nn.Linear(pm.state_dim + 64, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
    qh.load_state_dict(qsd["q_head"])
    chain = VChain(vm, pm.p_head, qam, qh).to(dev)
    chain.eval()

    rng = np.random.default_rng(0)
    idx = rng.choice(N, 400, replace=False)
    board0 = np.asarray(b[idx], np.float32); stats0 = np.asarray(s[idx], np.float32)
    print(f"[pmulti:probe] 采样 {len(idx)} 局面", flush=True)

    # ── ② P_multi 偏导：∂输出[c]/∂coins、∂输出[c]/∂cd（autograd @真实局面）──
    with torch.enable_grad():
        st_t = torch.from_numpy(np.ascontiguousarray(stats0.copy())).to(dev).requires_grad_(True)
        bd_t = torch.from_numpy(np.ascontiguousarray(board0.copy())).to(dev)
        out = pm.forward_grad(bd_t, st_t)          # (400,24)
        # 各通道对 coins 的偏导：out[:,c] 对 stats[22]
        gs_c = {c: torch.autograd.grad(out[:, c].sum(), st_t, retain_graph=True)[0][:, COIN_IDX].cpu().numpy()
                for c in (0, 16, 17)}
        g_cd = {c: torch.autograd.grad(out[:, c].sum(), st_t, retain_graph=True)[0][:, CD_IDX].cpu().numpy()
                for c in (0, 16, 17)}

    def grp(vals, mask):
        return float(vals[mask].mean()) if mask.any() else float("nan")

    print("\n===== ② P_multi 输出通道的 ∂/∂coins 与 ∂/∂cd（按金币/cd 分层）=====", flush=True)
    print("  [∂输出/∂(coins/300)]", flush=True)
    for c, nm in ((0, "建塔"), (16, "降级"), (17, "闪电")):
        g = gs_c[c]
        print(f"    {nm}({c}): 全体 {g.mean():+.4f} | coins<90 {grp(g, coins_np[idx]<90):+.4f} "
              f"| coins>=90 {grp(g, coins_np[idx]>=90):+.4f}", flush=True)
    print("  [∂输出/∂(cd/35)]", flush=True)
    for c, nm in ((0, "建塔"), (16, "降级"), (17, "闪电")):
        g = g_cd[c]
        print(f"    {nm}({c}): 全体 {g.mean():+.4f} | cd=0 {grp(g, cd_np[idx]==0):+.4f} "
              f"| cd>0 {grp(g, cd_np[idx]>0):+.4f}", flush=True)

    # ── ②b 直接输出（非偏导）：P_multi 各通道 vs coins/cd 反事实 ──
    xs = np.linspace(0.0, 1.0, 41)
    cds = np.linspace(0.0, 1.0, 11)

    def out_coin_sweep(fix_cd=0.0):
        n = len(idx)
        st = np.repeat(stats0, len(xs), axis=0)
        st[:, COIN_IDX] = np.tile(xs, n)
        st[:, CD_IDX] = fix_cd
        bd = np.repeat(board0, len(xs), axis=0)
        with torch.no_grad():
            out = pm(torch.from_numpy(np.ascontiguousarray(bd)).to(dev),
                     torch.from_numpy(np.ascontiguousarray(st)).to(dev))
        return out.cpu().numpy().reshape(n, len(xs), N_CLASS)

    def out_cd_sweep(fix_coin=0.4):
        n = len(idx)
        st = np.repeat(stats0, len(cds), axis=0)
        st[:, CD_IDX] = np.tile(cds, n)
        st[:, COIN_IDX] = fix_coin
        bd = np.repeat(board0, len(cds), axis=0)
        with torch.no_grad():
            out = pm(torch.from_numpy(np.ascontiguousarray(bd)).to(dev),
                     torch.from_numpy(np.ascontiguousarray(st)).to(dev))
        return out.cpu().numpy().reshape(n, len(cds), N_CLASS)

    print("\n===== ②b 直接输出（反事实扫 coins/cd，非偏导）=====", flush=True)
    oc = out_coin_sweep(0.0)                       # cd=0，扫 coins
    key_coins = [0, 45, 89, 90, 120, 300]
    print("  [输出通道 vs coins（cd 钉 0）] 列=通道 建塔0/降级16/闪电17", flush=True)
    hdr = "coins".rjust(6) + "".join(f"{c:>8}" for c in ("建塔", "降级", "闪电"))
    print("   " + hdr, flush=True)
    for cval in key_coins:
        j = int(np.argmin(np.abs(xs - cval / 300.0)))
        print(f"   {cval:>5} " + "".join(f"{oc[:, j, ch].mean():>8.4f}" for ch in (0, 16, 17)), flush=True)
    od = out_cd_sweep(0.4)                         # coins=120（≥90），扫 cd
    print("  [输出通道 vs cd（coins 钉 120）]", flush=True)
    for cval in (0, 5, 20, 35):
        j = int(np.argmin(np.abs(cds - cval / 35.0)))
        print(f"   cd={cval:>2} " + "".join(f"{od[:, j, ch].mean():>8.4f}" for ch in (0, 16, 17)), flush=True)
    # 关键反事实差：闪电通道 @(coins=120,cd=0) vs @(coins=50,cd=0) vs @(coins=120,cd=20)
    j120 = int(np.argmin(np.abs(xs - 0.4))); j50 = int(np.argmin(np.abs(xs - 50 / 300.0)))
    jcd0 = 0; jcd20 = int(np.argmin(np.abs(cds - 20 / 35.0)))
    l_rich0 = oc[:, j120, 17].mean(); l_poor0 = oc[:, j50, 17].mean()
    l_rich_cd20 = od[:, jcd20, 17].mean(); l_rich_cd0 = od[:, jcd0, 17].mean()
    print(f"  闪电通道：coins=120&cd=0 → {l_rich0:.4f} | coins=50&cd=0 → {l_poor0:.4f} "
          f"（90 币门槛 Δ={l_rich0 - l_poor0:+.4f}）", flush=True)
    print(f"  闪电通道：coins=120&cd=0 → {l_rich_cd0:.4f} | coins=120&cd=20 → {l_rich_cd20:.4f} "
          f"（cd 条件 Δ={l_rich_cd0 - l_rich_cd20:+.4f}）", flush=True)

    # ── ③ V_chain 金币/冷却敏感性 ──

    def vchain_sweep(fix_cd=None):
        n = len(idx)
        st = np.repeat(stats0, len(xs), axis=0)
        st[:, COIN_IDX] = np.tile(xs, n)
        if fix_cd is not None:
            st[:, CD_IDX] = fix_cd
        bd = np.repeat(board0, len(xs), axis=0)
        with torch.no_grad():
            out = chain(torch.from_numpy(np.ascontiguousarray(bd)).to(dev),
                        torch.from_numpy(np.ascontiguousarray(st)).to(dev))
        return out.cpu().numpy().reshape(n, len(xs))

    def slope(curve, x):
        mean = curve.mean(axis=0)
        coef = np.polyfit(x, mean, 1)[0]
        per = np.polyfit(x, curve.T, 1)[0]
        return float(coef), float(np.median(per)), float(per.mean())

    print("\n===== ③ V_chain = Q(s, P_multi(s)) 金币/冷却敏感性 =====", flush=True)
    curve = vchain_sweep()
    s0 = slope(curve, xs)
    print(f"  ∂V_chain/∂coins：曲线斜率 {s0[0]:+.6f}/x (=每100币 {(s0[0]/3)*HP_SCALE:+.4f} HP) "
          f"| 逐局面 中位 {s0[1]:+.6f} 均值 {s0[2]:+.6f}", flush=True)

    # autograd ∂V_chain/∂coins @真实金币
    with torch.enable_grad():
        st_t = torch.from_numpy(np.ascontiguousarray(stats0.copy())).to(dev).requires_grad_(True)
        bd_t = torch.from_numpy(np.ascontiguousarray(board0.copy())).to(dev)
        gv = torch.autograd.grad(chain(bd_t, st_t).sum(), st_t)[0][:, COIN_IDX].cpu().numpy()
    print(f"  autograd @真实金币：中位 {np.median(gv):+.6f} 均值 {gv.mean():+.6f} 正占比 {(gv>0).mean():.0%}",
          flush=True)

    # 条件斜率比 cd=0 vs cd≥0.6 + 90 折点
    S = np.zeros((len(cds), len(xs)), dtype=np.float64)
    for i, cdv in enumerate(cds):
        S[i] = vchain_sweep(fix_cd=float(cdv)).mean(axis=0)
    s_cd0 = np.polyfit(xs, S[0], 1)[0]
    late = [i for i, c in enumerate(cds) if c >= 0.6 - 1e-9]
    s_late = float(np.mean([np.polyfit(xs, S[i], 1)[0] for i in late]))
    i90 = int(np.argmin(np.abs(xs - 0.30)))
    d1 = np.diff(S, axis=1) / np.diff(xs)
    rat90 = abs(d1[0, i90 - 1]) / max(abs(d1[0, i90]), 1e-12)
    dcd = [np.polyfit(cds, S[:, j], 1)[0] for j in (0, int(np.argmin(np.abs(xs - 0.15))), i90, len(xs) - 1)]
    print(f"  条件斜率比：cd=0 {s_cd0:+.6f} vs cd≥0.6 {s_late:+.6f} ⇒ {s_cd0/max(abs(s_late),1e-12):.2f}×"
          f"（{'cd=0 更值钱' if s_cd0 > s_late else '不分层/反'}）", flush=True)
    print(f"  90 币折点：左/右斜率比 {rat90:.2f}（1.0=无折点）", flush=True)
    print(f"  ∂V_chain/∂cd（coins=0/45/90/300）：" + " ".join(f"{d:+.6f}" for d in dcd), flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--cache", default="training_history/qnet_action/cache")
    ap.add_argument("--ckpt", default="checkpoints/posnet_A_k5_m32.pt")
    ap.add_argument("--model", default="training_history/qnet_action/pmulti.pt")
    ap.add_argument("--qnet", default="training_history/qnet_action/qnet_terminal.pt")
    ap.add_argument("--out", default="training_history/qnet_action/pmulti.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight", action="store_true", help="反频率加权（w=min(1/freq,cap)，按 argmax 类）")
    ap.add_argument("--weight-cap", type=float, default=100.0)
    ap.add_argument("--oversample", action="store_true", help="过采样（样本复制到类均衡，替代加权 loss）")
    ap.add_argument("--binary-balance", action="store_true", help="lightning-only 按正负类 50/50 均衡")
    ap.add_argument("--power", type=float, default=2.0, help="lightning-only 损失的幂次（2=MSE，3/4=高阶难样本加权）")
    ap.add_argument("--l4-weight", type=float, default=0.0, help="L2+λL4 混合损失（λ>0：误差²+λ·误差⁴，L2管小误差、L4管大误差）")
    ap.add_argument("--cosh", action="store_true", help="cosh 损失（cosh(c·误差)-1 = 所有偶次幂的自然叠加）")
    ap.add_argument("--cosh-scale", type=float, default=1.0, help="cosh 损失的缩放 c")
    ap.add_argument("--lightning-only", action="store_true",
                    help="损失只看闪电通道(17)，评估网络表达能力能否学到 coins≥90&cd=0 门槛")
    ap.add_argument("--unfreeze-encoder", action="store_true", help="解冻 encoder conv/linear（BN 仍 eval 冻结）")
    ap.add_argument("--encoder-lr", type=float, default=1e-5)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--val-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.train:
        train_main(args)
    elif args.probe:
        probe_main(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
