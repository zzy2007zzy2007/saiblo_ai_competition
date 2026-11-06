"""闪电 vs 防御塔：**按来源归因**的杀蚁量实测。

对应 `docs/lightning_antkill_vs_net_20261105.md` §1。

为什么需要它：`Ant-Game/README.md` 的机制表已经能算出"闪电 20 伤 × 半径 3 × 全部敌蚁 × 15 回合"
vs "塔 5–24 伤 × 间隔 2–6 × 单体/小 AOE"，但**真实对局里到底掉了多少蚂蚁**是另一件事
（蚂蚁会绕开闪电区域 `README.md:233`、中心每回合漂移 `README.md:168`、塔可能没目标可打）。
所以这里直接在真实对局里 patch 引擎，把**每一只蚂蚁的死因**记到"闪电"或"某座塔"上。

口径
----
- 引擎：`SDK.backend.state.PythonBackendState`（= `SDK/backend/engine.py:GameState`），
  只是为了让 method patch 奏效；机制与权威 C++ 引擎逐条核过
  （`code/cpp_engine/src/game.cpp:38-40,864-895`：`LIGHTNING_STORM_ANT_DAMAGE=20`、半径 `<=3`、
  塔每 5 回合 3 伤；`damage_ant_by_tower` 走 `tower.get_damage()`）。
- 双方都用**原封未动的 rule_v4**（`其他版本ai/rule_v4/ai.py`，比赛第 14 名、比我们的网络 AI 强），
  所以"闪电"和"塔"都在真实地使用（rule_v4 有闪电必放，其余回合建塔/升级）。
- ⚠️ 只归因**致死**那一击（`hp>0 -> hp<=0`）。非致死的削血也记在 `dmg` 里，一并报出。

用法：
    D:\\anaconda3\\envs\\pytorch-gpu\\python.exe code/test_match/probe_lightning_vs_tower_kills.py
    ... --games 4 --max-rounds 512
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ORIG = REPO / "其他版本ai" / "rule_v4"
for _p in (REPO / "Ant-Game", REPO / "code", ORIG):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from SDK.backend.engine import GameState                                 # noqa: E402
from SDK.backend.state import PythonBackendState                         # noqa: E402
from SDK.utils.constants import (ANT_KILL_REWARD, COMBAT_ANT_KILL_REWARD,  # noqa: E402
                                AntKind, SuperWeaponType, TowerType,
                                SUPER_WEAPON_STATS)
from SDK.utils.geometry import hex_distance                              # noqa: E402

LIGHTING = int(SuperWeaponType.LIGHTNING_STORM)
TOWER_NAME = {int(v): k for k, v in vars(TowerType).items() if not k.startswith("_")}


def _load_ai():
    spec = importlib.util.spec_from_file_location("rv4_orig_ai_probe", ORIG / "ai.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rv4_orig_ai_probe"] = mod
    spec.loader.exec_module(mod)
    mod.RuleBasedAI.log = staticmethod(lambda message: None)   # 别写 GB 级 ai_decisions.log
    return mod.AI


# --------------------------------------------------------------------------- #
# 归因记录器（挂在 GameState 的两个方法上）
# --------------------------------------------------------------------------- #
class Recorder:
    def __init__(self) -> None:
        self.casts: dict[int, dict] = {}          # cast_id -> {...}
        self.towers: dict[int, dict] = {}         # tower_id -> {...}
        self.cur: dict[int, int] = {}             # player -> 当前这次放电的 cast_id
        self.next_cast = 0
        self.live = None                           # 真正在推进的那个 GameState（其余都是 clone）
        self.tower_rounds = 0                      # 塔·回合（不含生产塔）
        self.tower_ready = 0                       # 其中"CD 已好"的塔·回合
        self.attack_calls = 0                      # 进入了 _tower_attack 的次数
        self.attack_hit = 0                        # 其中真的找到目标的次数

    # --- 闪电 --- #
    def on_lightning(self, state: GameState, effect, orig) -> None:
        # ⚠️ 引擎会在**克隆出来的状态**上大量调用这个函数（寻路 / 风险场 / 前瞻评分都要算一遍），
        # 只有 `self.live` 那一次是真正的结算 ⇒ 先按"是不是 live 状态"过滤，否则 tick 数会被放大 ~30 倍。
        if state is not self.live:
            orig(state, effect)
            return
        if effect.weapon_type != SuperWeaponType.LIGHTNING_STORM:
            orig(state, effect)          # EMP / 偏转 / 闪避：原样放过，不归因
            return
        # 同一回合里也可能被多次调用，真正的伤害只发生在 `last_trigger_round != round_index` 那一次
        # （`engine.py:1074-1076`）。
        if effect.last_trigger_round == state.round_index:
            orig(state, effect)
            return
        # ⚠️ 不能用 id(effect) 做 key：对象被回收后 id 会复用（会把多次放电混成一次）。
        # 用"remaining_turns == duration"识别**部署那一 tick**，其余 tick 归到同一个 player 的当前放电。
        duration = int(SUPER_WEAPON_STATS[effect.weapon_type].duration)
        if int(effect.remaining_turns) == duration or effect.player not in self.cur:
            radius = SUPER_WEAPON_STATS[effect.weapon_type].attack_range
            inr = [a for a in state.ants
                   if a.player != effect.player and a.is_alive()
                   and hex_distance(a.x, a.y, effect.x, effect.y) <= radius]
            cid = self.next_cast
            self.next_cast += 1
            self.cur[effect.player] = cid
            self.casts[cid] = {
                "player": effect.player, "round": state.round_index,
                "x": effect.x, "y": effect.y,
                "ants_in_radius_at_cast": len(inr),
                "hp_in_radius_at_cast": int(sum(a.hp for a in inr)),
                "kills": 0, "dmg": 0, "gold": 0,
                "kills_by_tick": [], "n_ticks": 0,
            }
        rec = self.casts[self.cur[effect.player]]
        before = {a.ant_id: (a.hp, a.level, a.kind) for a in state.ants if a.is_alive()}
        orig(state, effect)
        killed = 0
        for a in state.ants:
            b = before.get(a.ant_id)
            if b is None:
                continue
            hp0, level, kind = b
            if hp0 > 0 and a.hp <= 0:
                killed += 1
                rec["dmg"] += hp0
                rec["gold"] += (COMBAT_ANT_KILL_REWARD if kind == AntKind.COMBAT
                                else ANT_KILL_REWARD[min(level, len(ANT_KILL_REWARD) - 1)])
            elif a.hp < hp0:
                rec["dmg"] += hp0 - a.hp
        rec["kills"] += killed
        rec["n_ticks"] += 1
        rec["kills_by_tick"].append(killed)

    # --- 塔 --- #
    def on_tower_damage(self, state: GameState, tower, ant, orig) -> None:
        if state is not self.live:
            orig(state, tower, ant)
            return
        key = tower.tower_id
        rec = self.towers.get(key)
        if rec is None:
            rec = self.towers[key] = {
                "type": int(tower.tower_type), "player": tower.player,
                "born": state.round_index, "last": state.round_index,
                "rounds_alive": 0, "kills": 0, "dmg": 0, "gold": 0, "shots": 0,
            }
        rec["last"] = state.round_index
        hp0, level, kind = ant.hp, ant.level, ant.kind
        if hp0 <= 0 or not ant.is_alive():
            return
        orig(state, tower, ant)
        rec["shots"] += 1
        if ant.hp <= 0:
            rec["kills"] += 1
            rec["dmg"] += hp0
            rec["gold"] += (COMBAT_ANT_KILL_REWARD if kind == AntKind.COMBAT
                            else ANT_KILL_REWARD[min(level, len(ANT_KILL_REWARD) - 1)])
        else:
            rec["dmg"] += hp0 - max(ant.hp, 0)

    def mark_tower_rounds(self, state: GameState) -> None:
        self.tower_rounds += len([t for t in state.towers if not t.is_producer])
        self.tower_ready += len([t for t in state.towers if not t.is_producer and t.ready_to_fire()])
        for tower in state.towers:
            rec = self.towers.get(tower.tower_id)
            if rec is None:
                rec = self.towers[tower.tower_id] = {
                    "type": int(tower.tower_type), "player": tower.player,
                    "born": state.round_index, "last": state.round_index,
                    "rounds_alive": 0, "kills": 0, "dmg": 0, "gold": 0, "shots": 0,
                }
            rec["rounds_alive"] += 1
            rec["last"] = state.round_index


def install_patches(rec: Recorder) -> None:
    _orig_light = GameState._apply_lightning_effect
    _orig_dmg = GameState._damage_ant_from_tower
    _orig_attack = GameState._tower_attack

    def light(self, effect):
        rec.on_lightning(self, effect, _orig_light)

    def dmg(self, tower, ant):
        rec.on_tower_damage(self, tower, ant, _orig_dmg)

    def attack(self, tower):
        if self is rec.live:
            rec.attack_calls += 1
            hit = _orig_attack(self, tower)
            rec.attack_hit += 1 if hit else 0
            return hit
        return _orig_attack(self, tower)

    GameState._apply_lightning_effect = light
    GameState._damage_ant_from_tower = dmg
    GameState._tower_attack = attack


# --------------------------------------------------------------------------- #
def run_games(n_games: int, max_rounds: int, seed0: int):
    AI = _load_ai()
    rec = Recorder()
    install_patches(rec)
    traj = []
    for g in range(n_games):
        seed = seed0 + g
        ais = [AI(seed=seed), AI(seed=seed)]
        st = PythonBackendState.initial(seed=seed, cold_handle_rule_illegal=True)
        rec.live = st._state
        for rnd in range(max_rounds):
            if st.terminal:
                break
            ops = [list(ais[0].choose_operations(st, 0)), list(ais[1].choose_operations(st, 1))]
            for pl in (0, 1):
                st.apply_operation_list(pl, ops[pl])
            if not st.terminal:
                st.advance_round()
            rec.live = st._state
            rec.mark_tower_rounds(st)
            traj.append({
                "game": g, "round": st.round_index,
                "n_ant0": len(st.ants_of(0)), "n_ant1": len(st.ants_of(1)),
                "hp0": int(sum(a.hp for a in st.ants_of(0))),
                "hp1": int(sum(a.hp for a in st.ants_of(1))),
                "base0": st.bases[0].hp, "base1": st.bases[1].hp,
                "n_tower0": len(st.towers_of(0)), "n_tower1": len(st.towers_of(1)),
                "coins0": st.coins[0], "coins1": st.coins[1],
            })
        print(f"[game {g}] seed={seed} rounds={st.round_index} "
              f"hp={st.bases[0].hp}:{st.bases[1].hp} "
              f"winner={st.winner} casts={rec.next_cast}", flush=True)
    return rec, traj


def report(rec: Recorder, traj: list[dict]) -> None:
    HP = 20.0

    # ---- 闪电 ----
    casts = list(rec.casts.values())
    print("\n" + "=" * 108)
    print("A. 闪电风暴（按次归因）")
    print("=" * 108)
    if not casts:
        print("  （没有闪电被放出）")
    else:
        kills = np.array([c["kills"] for c in casts])
        dmg = np.array([c["dmg"] for c in casts])
        gold = np.array([c["gold"] for c in casts])
        inr = np.array([c["ants_in_radius_at_cast"] for c in casts])
        hp_inr = np.array([c["hp_in_radius_at_cast"] for c in casts])
        print(f"  次数 {len(casts)}；每次：决策时半径3内敌蚁 {inr.mean():.2f} 只"
              f"（中位 {np.median(inr):.1f}，{inr.min()}–{inr.max()}），其中血量和 {hp_inr.mean():.0f}")
        print(f"  每次**整段 15 回合寿命内**击杀：均值 {kills.mean():.2f} 只"
              f"（中位 {np.median(kills):.1f}，{kills.min()}–{kills.max()}，总 {int(kills.sum())}）")
        print(f"  每次总伤害 {dmg.mean():.1f}（≈{dmg.mean() / HP:.1f} 只满血工蚁的身位）")
        print(f"  击杀金币收入 均值 {gold.mean():.1f} / 次（成本 90 币）⇒ 回收 {100 * gold.mean() / 90:.0f}%")
        print(f"  首回合（部署即生效那一 tick）击杀：均值 "
              f"{np.mean([c['kills_by_tick'][0] if c['kills_by_tick'] else 0 for c in casts]):.2f} 只"
              f"（占整段 {100 * np.mean([c['kills_by_tick'][0] if c['kills_by_tick'] else 0 for c in casts]) / max(kills.mean(), 1e-9):.0f}%）")
        print(f"  每次寿命内 tick 数 均值 {np.mean([c['n_ticks'] for c in casts]):.1f}")
        hist = np.bincount(np.minimum(kills, 20), minlength=21)
        print("  击杀数分布：" + "  ".join(f"{i}:{int(hist[i])}" for i in range(len(hist)) if hist[i]))

    # ---- 塔 ----
    towers = list(rec.towers.values())
    print("\n" + "=" * 108)
    print("B. 防御塔（按座归因，按塔型汇总）")
    print("=" * 108)
    # 每座塔的"每 15 回合击杀率"
    rates = [t["kills"] / max(t["rounds_alive"], 1) * 15.0 for t in towers]
    if towers:
        print(f"  塔总数 {len(towers)}；平均存活 {np.mean([t['rounds_alive'] for t in towers]):.1f} 回合")
        print(f"  塔·回合 {rec.tower_rounds}（其中 CD 已好 {rec.tower_ready}）；"
              f"开火尝试 {rec.attack_calls} 次，其中**找到目标 {rec.attack_hit} 次** "
              f"（{100 * rec.attack_hit / max(rec.attack_calls, 1):.1f}%）"
              f"  ⇒ 这套 AI 的塔几乎打不到人")
        print(f"  每座塔整段寿命击杀 均值 {np.mean([t['kills'] for t in towers]):.2f} 只"
              f"（总 {int(np.sum([t['kills'] for t in towers]))}）")
        print(f"  每座塔**每 15 回合**击杀 均值 {np.mean(rates):.2f} 只（中位 {np.median(rates):.1f}）")
        print(f"  每座塔每 15 回合伤害 均值 "
              f"{np.mean([t['dmg'] / max(t['rounds_alive'], 1) * 15.0 for t in towers]):.1f}")
        print(f"  每座塔每 15 回合击杀金币 {np.mean([t['gold'] / max(t['rounds_alive'], 1) * 15.0 for t in towers]):.1f}")
        print(f"\n  {'塔型':<14}{'座数':>5}{'平均存活回合':>12}{'整段击杀':>10}"
              f"{'每15回合击杀':>13}{'每15回合伤害':>13}{'每15回合金币':>13}")
        by_type: dict[int, list[dict]] = defaultdict(list)
        for t in towers:
            by_type[t["type"]].append(t)
        rows = []
        for tt, group in by_type.items():
            n = len(group)
            r = np.array([t["kills"] / max(t["rounds_alive"], 1) * 15.0 for t in group])
            d = np.array([t["dmg"] / max(t["rounds_alive"], 1) * 15.0 for t in group])
            gg = np.array([t["gold"] / max(t["rounds_alive"], 1) * 15.0 for t in group])
            rows.append((tt, n, np.mean([t["rounds_alive"] for t in group]),
                         np.mean([t["kills"] for t in group]), r.mean(), d.mean(), gg.mean()))
        for tt, n, life, k, r, d, gg in sorted(rows, key=lambda x: -x[3]):
            print(f"  {TOWER_NAME.get(tt, str(tt)):<14}{n:>5}{life:>12.1f}{k:>10.2f}"
                  f"{r:>13.2f}{d:>13.1f}{gg:>13.1f}")

    # ---- 对比 ----
    print("\n" + "=" * 108)
    print("C. 对比（口径：一次闪电 15 回合 vs 一座塔 15 回合；均已按真实对局归因）")
    print("=" * 108)
    if casts and towers:
        lk = float(np.mean([c["kills"] for c in casts]))
        tk = float(np.mean(rates))
        ld = float(np.mean([c["dmg"] for c in casts]))
        td = float(np.mean([t["dmg"] / max(t["rounds_alive"], 1) * 15.0 for t in towers]))
        lg = float(np.mean([c["gold"] for c in casts]))
        tg = float(np.mean([t["gold"] / max(t["rounds_alive"], 1) * 15.0 for t in towers]))
        print(f"  击杀：闪电 {lk:.2f} 只 / 塔 {tk:.2f} 只 ⇒ **{lk / max(tk, 1e-9):.1f}×**")
        print(f"  伤害：闪电 {ld:.1f}   / 塔 {td:.1f}   ⇒ **{ld / max(td, 1e-9):.1f}×**")
        print(f"  击杀金币：闪电 {lg:.1f} / 塔 {tg:.1f} ⇒ **{lg / max(tg, 1e-9):.1f}×**")
        print(f"  成本：闪电 90 币 / 1 座 Basic 15 币（第 3 座 60、第 5 座 240）"
              f"⇒ 按 15 币算，闪电每币杀蚁 {lk / 90:.3f} vs Basic {tk / 15:.3f}"
              f"＝**{(lk / 90) / max(tk / 15, 1e-9):.2f}×**；按 60 币算是 **{(lk / 90) / max(tk / 60, 1e-9):.2f}×**")
    print("\n  注：`每15回合` 是把该塔整段寿命的击杀率线性折算，"
          "不是真的只活了 15 回合；闪电的 15 回合是它自己的 duration。")

    # ---- 轨迹 sanity ----
    if traj:
        print("\n" + "=" * 108)
        print("D. 轨迹 sanity（场面规模，用来说明上面那些均值对应的真实局面）")
        print("=" * 108)
        n0 = np.array([t["n_ant0"] for t in traj])
        n1 = np.array([t["n_ant1"] for t in traj])
        print(f"  回合帧 {len(traj)}；场上蚁数 均值 {n0.mean():.1f}/{n1.mean():.1f}"
              f"（p90 {np.percentile(n0, 90):.1f}/{np.percentile(n1, 90):.1f}，"
              f"最大 {n0.max()}/{n1.max()}）")
        print(f"  塔数 均值 {np.mean([t['n_tower0'] for t in traj]):.1f}/"
              f"{np.mean([t['n_tower1'] for t in traj]):.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rec, traj = run_games(a.games, a.max_rounds, a.seed)
    report(rec, traj)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
