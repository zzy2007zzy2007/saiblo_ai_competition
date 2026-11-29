# 工程纪律：训练产物的数据安全

> 2026-11-27 立。起因：`_fix_jsonl_nan.py --inplace` 在 `dst == src` 之后又 `dst.unlink()`
> ⇒ **把 E30 的 `train.jsonl` 删了**（10 iter，混杂臂 ⇒ 结论未受影响，但这是不该发生的事故）。

`training_history/` 虽然被 git 忽略，但**它是唯一真源**（jsonl / csv / ckpt 都在那儿）⇒ 下面三条是硬纪律。

## ① 后处理一律默认写 `.fixed` 副本，绝不 inplace

```python
# ✅ 默认：原文件一个字都不动
dst = src.with_suffix(src.suffix + ".fixed")
dst.write_text(...)
# ✅ 真要 inplace：先写 .tmp，再原子替换
tmp = src.with_suffix(src.suffix + ".tmp")
tmp.write_text(...)
tmp.replace(src)          # ← 原子；**绝不** unlink 源文件
```

反例（就是这次的事故）：

```python
dst = src if inplace else src.with_suffix(".fixed")   # ← dst 就是 src
dst.write_text(...)                                    # 写完
dst.unlink(missing_ok=True)                            # 💥 把源文件删了
```

**规则**：允许 inplace 的只有"`.tmp` + `os.replace`"这一种写法；任何 `unlink`/`remove` 之前必须能回答
"**这个路径真的是我想删的那个吗**"。

## ② 删除/覆盖训练产物前：打印绝对路径 + 存在性 + 规模

```powershell
$p = Resolve-Path <target>            # 绝对路径
Test-Path $p                          # 存在？
(Get-Content $p).Count                # 行数（jsonl）/ Get-ChildItem 数量（目录）
```

只有三项都对得上才动手；**批处理脚本里禁止无条件 `rm -rf`**（这次 `--inplace` 分支就是"无条件删"）。

## ③ 关键 run 定期备份到 `F:\2026智能体大赛_新2\backup\`（同相对路径）

`F:` 盘的用途就是"短期用不上的东西搬过去省 D 盘空间"，同时也**天然是第二份副本**。

```bash
P -u code/test_match/_backup_run.py training_history/ppo_v3_e25e_g995_k150 \
       training_history/ppo_v3_e28b_raw_clamp64 training_history/ppo_v3_e30b_count_noreward_100it
# → F:\2026智能体大赛_新2\backup\training_history\<run名>.tar.gz
```

* 备份粒度：**整目录**（jsonl + csv + ckpt + `explore_state.json`）；
* 脚本会打印每个 run 的**文件数/总字节/tar 大小**，并**校验 tar 能打开**（不是"生成完就算"）；
* **正在跑的 run 也可以备份**（快照语义：先复制 jsonl/csv 到临时目录再打包 ⇒ 读到的是某一时刻的切片；
  跑完请**再备一次**，把最后几个 iter 补上）。

## ④ 附：这次事故的实际损失（留档，不遮掩）

| 丢的 | 还在的 | 影响 |
|---|---|---|
| `ppo_v3_e30_count_100it/train.jsonl`（10 iter、200+ 键） | `goal_bias_games.csv`（逐局）、`goal_bias_classes.csv`、`explore_{counts,bonus}.csv`、`explore_state.json`、`iter0010.pt` | 逐 iter 的 `n_upg_avail`/`coins_p90`/β/`dose` 序列丢了；**已用 `_rebuild_iter_summary.py` 从逐局 csv 重建** 出 局数/有偏/none/`upg_l2`/`upg_sniper`/HOLD%/`p_eff`（`iter_summary_rebuilt.csv`）。E30 是**混杂臂**（奖励过剂量），结论未受影响。 |
