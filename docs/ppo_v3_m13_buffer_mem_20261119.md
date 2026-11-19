# PPO v3 · M13 —— RolloutBuffer **预分配**（零精度损失）+ 可选 board fp16 存储

状态：**代码 + 单测已落地（22/22 PASS，含新的 T21/T22）**；128 局冒烟**等当前长跑结束**再做（§8）。
目标：让 `--games-per-iter 128` 可用（现在 64 局稳定、128 局因内存换页被判死）。

## 0. 已实测的数字（任务书给的，本文不改写）

| 局数/iter | 决策 | buffer | `rss_after_rows` 峰值 | 结论 |
|---|---|---|---|---|
| 64 | ≈56k | 2.2 GB | 7.3–7.6 GB（稳） | 现在长跑用这个 |
| 128 | ≈68k | 4.3 GB | **8.7–13 GB** | free RAM→0、iter 85 s → >8 min（换页）⇒ 判"不可行" |

* 峰值 = buffer 的 **2–3 倍**，主因：`rows_to_buffer` 里 `np.stack([r["board"] …])` **又拷一份整表**；
  加上 `pickle` 回传本身是一份内存（worker → 管道 → 主进程反序列化）。
* board = 28×19×19 float32 = **40.4 KB/决策**，占 buffer **99%**；值域 [0,1] 但**不是整数**
  （55 个不同值，含 1.14e-5、3.84e-5）⇒ **uint8 不可用**，fp16 可用。

## 1. ① 预分配（**零精度损失**，默认开）

### 1.1 现在的三次拷贝

```
worker 的 rows（1×）  --pickle-->  主进程 rows（1×，反序列化新建）
                                   --np.stack 逐列-->  cols（+1×，board 最大）
                                   --RolloutBuffer.from_tensors（0×，只 torch.as_tensor）-->  buffer
```

⇒ 组装瞬间 **2× 常驻**，再加上 `pool.map` 把**所有 chunk 的结果**先收进一个 list 再 extend，
IPC 期间还有管道缓冲 ⇒ 实测 2–3×。

### 1.2 新的两阶段（worker 直接写进**共享内存里的预分配列**）

```
阶段 1（play）   worker 打局，rows 留在 **worker 内存**里；只回传 (每局 n_rows, stats, 指纹)
阶段 2（alloc）  主进程按 Σn_rows **一次性**建一块 SharedMemory，按列切好（board/stats/…）
                 ⇒ 每一列就是**最终 buffer 的那块内存**，不再有"组装"这一步
阶段 3（dump）   worker attach 同一个段，把**自己那几局的行 memcpy 进去**（逐行 = 1 次拷贝），
                 每写完一局就 pop 掉该局的 rows（内存立刻归还）⇒ **同时只有 1 份 board**
```

于是全流程 board 的**常驻份数**：worker rows（1×，随 dump 递减）→ 共享内存（1×，随 dump 递增），
**总和恒 ≈ 1×**（+ 一局的在飞数据）。主进程侧：`torch.from_numpy(np.ndarray(buffer=shm.buf))`
= **零拷贝**，buffer 直接就是那块共享内存。

Windows 实测（`_tmp_shm_probe.py`，已删）：`SharedMemory(create=True, size=2.5GB)` 的 RSS
**+0 MB**（页文件后备，只有被 touch 的页才占物理内存）；子进程写、父进程读**逐位正确**。

### 1.3 回退路径（`--prealloc-ipc stream`）

若共享内存在某台机器上不可用：阶段 3 改成"worker 分块回传 rows，主进程 `imap_unordered`
**回来一块立刻写进预分配数组并释放临时对象**"。峰值 = 1×（worker 侧）+ 1×（预分配）≈ 2×，
但仍比现在省一半（省掉 `np.stack` 那一份）；`--prealloc-ipc shm` 是默认。

### 1.4 旧路径保留为对照（`--buffer-mode copy`）

`--buffer-mode {copy,prealloc}`，默认 `prealloc`。`copy` = 现在的 `pool.collect()` +
`rows_to_buffer()`（`np.stack`）。两种模式产出的列必须**逐位相同**：
* **T21** 单测：同一批 rows 走 `copy` / `prealloc` ⇒ 所有列 `np.array_equal` 逐位相同；
* **冒烟**：`--save-buffer` 把两种模式的 buffer 落盘，用 `C.assert_buffers_equal` 比一遍
  （同 seed ⇒ rollout 逐位确定 ⇒ 两种模式必须逐位相同）；
* **运行期自校验**（`--prealloc-verify 1`，默认开）：worker 在阶段 1 给每局留一个**指纹**
  （board/stats/macro_id/logp_old/r_env 的 sha256 前 16 位），阶段 3 写完由主进程在**预分配切片**
  上重算并核对 ⇒ 抓的是预分配路径真正的风险（**偏移写错**），而不是"两份数据一样"。

## 2. ② 可选 `--board-dtype {fp32,fp16}`（默认 **fp32**）

P2 的教训：**量化必须发生在编码时**（worker 里、进 forward 之前），rollout 前向与 update 前向
吃的必须是**同一份**量化后的值；**禁止**"存 fp16、rollout 用 fp32 前向"。

```
board32 = encode_observation(...)                  # fp32 原样
board16 = board32.astype(np.float16)               # ① 量化（唯一一次）
board_in = board16.astype(np.float32)              # ② rollout 前向吃的就是它（值 == update 时读到的）
row["board"] = board16                             # ③ buffer 存 fp16
```
update 侧：`cols["board"]`（fp16）→ `Policy.forward` 里 `torch.as_tensor(board, dtype=torch.float32)`
⇒ 与 ② **逐位同值**。**计算全程 fp32，不用 autocast、不用 GradScaler。**
`policy_spec` / 每次 iter 的 JSONL 记 `board_dtype`；**ckpt 不存**（不影响权重）。

## 3. 代码落点

| 文件 | 改动 |
|---|---|
| `code/my_ai/az_intent/ppo_v3.py` | `BOARD_DTYPES`/`BOARD_TORCH_DTYPE`；`RolloutBuffer(board_dtype=…)`（实例 `dtypes`，不再吃类属性）；`from_tensors(..., board_dtype=…, resources=…)`；`close()` 释放 shared memory 句柄；`update()` 日志加 `board_dtype` |
| `code/my_ai/az_intent/ppo_v3_collect.py` | `quantize_board()`；`column_plan()` / `columns_from_buffer()`（列布局，主进程与 worker 共用同一份 plan）；`write_rows_into()`（逐行写进预分配列，**唯一**的写入实现）；`rows_to_buffer_prealloc()`；`ResidentPool.collect_prealloc()`（阶段 1/2/3 + shm + 指纹核对 + stream 回退）；`assert_buffers_equal()`；`collect_game_policy(board_dtype=…)` |
| `code/my_ai/az_intent/ppo_v3_train.py` | `--buffer-mode` / `--board-dtype` / `--prealloc-ipc` / `--prealloc-verify` / `--save-buffer`；主循环按模式取 buffer；JSONL 记 `buffer_mode`/`board_dtype`/`rss_mb_peak`/`mem_avail_mb_min`；`decompose_update_cost` 里 fp16 board 先 `.float()` |
| `code/test_match/test_ppo_v3.py` | **T21** 预分配等价、**T22** fp16 一致性（4 组断言，含 `ratio@epoch0 ≤ 1e-5`） |

不改：`Ant-Game` / 引擎 / pyd / 老管线 / `ppo_v3_pos.py`。

## 4. 单测判据

| # | 测什么 | 判据 |
|---|---|---|
| **T21** | 预分配等价 | 同一批 rows 用 `copy` 与 `prealloc` 建 buffer ⇒ **所有列逐位相同**（`np.array_equal`/`torch.equal`）；fp32 与 fp16 两种 board dtype 各测一遍 |
| **T22** | fp16 一致性 | (a) buffer 的 board dtype = `float16` 且 == `board32.astype(fp16)`（逐位）；(b) **前向一致性**：buffer 的 fp16 列 upcast 后的 logits 与 rollout 用的 `board16.astype(f32)` 的 logits **逐位相同（0.0）**；(c) 与 fp32 前向的 logits 差 **≤ 1e-3**（报实测值）；(d) 在该 buffer 上 `update(epochs=1, apply=False)` ⇒ **`ratio@epoch0 ≤ 1e-5`** |

## 5. 还剩几份副本（**结论先写在前面**）

board 是 buffer 的 **99%**（40.4 KB/行），下面只数 board。

| 阶段 | `copy`（M12） | `prealloc` + `shm`（默认） | `prealloc` + `stream` |
|---|---|---|---|
| worker 打局 | worker rows **1×** | worker rows **1×** | worker rows **1×** |
| 跨进程 | pickle：管道里 +1×（**每 chunk**） | **0**（`SharedMemory` 里已是同一块内存） | pickle：+1×（每 chunk） |
| 主进程 | 反序列化 **+1×** | 0 | 反序列化 **+1×**（收一块、写一块） |
| 组装 | `np.stack` **再 +1× 整表**（这是 2–3× 的元凶） | **0**（`torch.from_numpy(shm 列视图)`） | **0**（逐行写进预分配） |
| **峰值合计** | **2× + IPC 缓冲**（实测 2–3×） | **1× + 一局在飞** | **1× + 在飞 chunk（1/8 表）** |
| update | `.to(device)`：CPU 上 0×，GPU 上 +1× 显存 | 同左 | 同左 |

* **shm 为什么能到 1×**：worker 的行与共享内存里已写好的部分**此消彼长** —— 每写完一局就
  `pop` 掉该局 rows，所以任何时刻 `Σ(worker 未写的行) + Σ(已写进 shm 的行) = 全部行`。
* **shm 的 RSS 会"虚高"**：同一页既算 worker 的 RSS 也算主进程的（物理上只有一份）⇒ 判"会不会换页"
  要看 `mem_avail_min_mb`（`MemSampler` 0.25 s 轮询 `psutil.virtual_memory().available`），
  不要看 `rss_mb_total_peak`。
* **shm 的真正代价**是阶段 2 要等**所有局打完**才知道总行数（`np.empty` 得先知道 n）⇒ 128 局时
  worker 侧会同时驻留 1× 的 rows（8 个进程均摊，每个 ~340 MB）。这是"预分配"的固有代价，
  换来的是主进程侧**一份都不用存**。
* 估算：`buffer ≈ 行数 × 40.4 KB`（board）+ ~60 B/行（其余 10 列）。68k 行 ⇒ 2.8 GB(fp32)/1.4 GB(fp16)；
  106k 行 ⇒ 4.3 GB(fp32)/2.2 GB(fp16)（＝任务书里"128 局 buffer 4.3 GB"那一档）。
* 不随 buffer 变的固定开销：8 个 worker 的基线 RSS（解释器+torch+引擎+策略）实测 ~0.28 GB/worker
  ⇒ ~2.2 GB；主进程 ~0.6 GB。所以 128 局 fp32 的理论峰值 ≈ 2.8 + 2.8 ≈ **5.6 GB**（fp16 ≈ 4.2 GB）。

## 6. 单测实测（`python code/test_match/test_ppo_v3.py`，22/22 PASS）

```
[PASS] T21 预分配等价(copy==prealloc==shm): fp32: 28 行 × 11 列全部逐位相同（copy=prealloc=shm），
       布局 1.14 MB、指纹一致；fp16: 28 行 × 11 列全部逐位相同（copy=prealloc=shm），布局 0.57 MB、
       指纹一致；board dtype 未被升回 fp32
[PASS] T22 board fp16 一致性(ratio@epoch0): [真骨干] (a) board dtype **torch.float16**、
       == board32.astype(fp16) **逐位相同**（量化 |Δ| = 2.44e-04，非零 ⇒ 确实量化了）；
       (b) update 侧 vs rollout 侧 logits max|Δ| = **0.0**（逐位）；
       (c) fp16 vs fp32 logits max|Δ| = **2.13e-05**（≤1e-3）；
       (d) ratio@epoch0 = **1.19e-07**（≤1e-5）；反例（存 fp16 但 logp 用 fp32 前向算）= 6.68e-06
```

⚠️ **T22 反例的读数要读准**：把 P2 的错误做法（存 fp16、`logp_old` 用 fp32 前向算）在**真骨干**上
复现，`ratio@epoch0` 只有 **6.68e-06** —— **低于 1e-5 的闸门**。也就是说这道闸门对 P2 的**余量只有
~1.5×**，单靠它抓不住这种错。真正的保护是**结构性**的：`Policy.forward` 里
`as_tensor(board, dtype=float32)` 让 rollout 与 update 吃**同一份**量化值 ⇒ (b) 的逐位 0.0。
1e-5 闸门只是"别把别的东西改坏"的兜底（`epoch0_ratio_dev` 的 float32 ulp 噪声本身就有 ~1e-7）。

## 7. 端到端自检（**单进程** `workers=1`，2 局 × 40 回合；跑完已删脚本）

| 臂 | 结果 |
|---|---|
| `fp32/copy` | 160 行，board `torch.float32` |
| `fp32/prealloc+shm` | 160 行 **11 列逐位相同**、指纹核对 2 局 ✓、board `fp32` |
| `fp32/prealloc+stream` | 160 行 **11 列逐位相同**、指纹核对 2 局 ✓ |
| `fp16/copy` → `fp16/shm` / `fp16/stream` | 同上；board 列 `torch.float16`、逐位相同 |

⇒ 三条路径（旧 copy / 共享内存 / 流式）+ 两种 dtype 的 **buffer 完全等价**，且**行序**也一致
（`collect(sort_by_game=True)` 与 `collect_prealloc` 都按 `game_id` 升序、局内保持采集顺序）。

## 8. 冒烟（**等长跑结束后**再做）

```bash
python code/my_ai/az_intent/ppo_v3_train.py --resume <当前最优 ckpt> --iters 1 \
  --games-per-iter 128 --workers 8 --collect-only --buffer-mode {copy,prealloc} \
  --board-dtype {fp32,fp16} --save-buffer training_history/m13buf/<臂>.pt ...
```
四种组合各 1 iter，报 `buffer_mb` / `rss_mb_after_rows` / `rss_mb_end` / `worker_rss_mb` /
`rss_mb_peak` / `mem_avail_mb_min` / iter 墙钟。目标：**prealloc + fp32 峰值 ≤ 6 GB**。
`--save-buffer` 存下来的两份 buffer 用 `C.assert_buffers_equal(C.load_buffer(a), C.load_buffer(b))`
再逐位比一次（同 seed ⇒ rollout 确定 ⇒ 两种模式必须相同）。

## 9. ⚠️ **M14 期间发现并修掉的 bug：prealloc 的 dump 阶段假设了 `Pool.map` 的 task↔worker 亲和性**

**这条属于本文件（M13 的 prealloc 路径），不是 critic 的问题** —— 记在这里，因为它是 prealloc
路径上线后才可能踩到的。

* **现象**：M14 三臂第一次起跑，三条**全部** `exit=1`（各 ~22 s），traceback 都在
  `ppo_v3_collect.py::_collect_dump` 的 `rows = games.pop(int(gid))` ⇒ `KeyError: 0 / 4 / 6`
  （**数字是 `game_id`，不是参数索引**）。8 局 / 2 workers 的冒烟**通过**，64 局 / 8 workers **必现**。
* **根因**：阶段 1（`_collect_play`）把每局 rows 存进**执行它的那个 worker** 的 `_W["games"]`；
  阶段 3 原来的 `dump_jobs` 按 chunk 切 targets（"job *i* 只处理 chunk *i* 的 game_id"），
  **默认 job *i* 会落回同一个 worker**。但 `multiprocessing.Pool.map` 只保证"任务被某个空闲 worker
  取走、结果按顺序返回"，**没有任何亲和性保证** ⇒ dump job 拿到的 gid 可能不在它自己手上。
  8 局 / 2 workers 只是"恰好"对上了。
* **修法**（`code/my_ai/az_intent/ppo_v3_collect.py`，commit `e15f86e`）：每个 job 的含义改成
  **"把你自己手上的局写进去"** —— 偏移从全局 `offsets = {game_id: 行偏移}` 查（64 个整数，走 IPC 免费），
  与 task↔worker 的对应关系**完全无关**；job 数 = `workers`（没有局的 worker 写 0 行，无害）。
  `shm` 与 `stream` 两条路都改。附带：worker 手上出现不在 `offsets` 里的 gid ⇒ **直接 raise**
  （跨 iter 串了要炸，不要静默丢内存）。
* **验证**：64 局 / 8 workers / `--critic vsmall --gae-lam 0.95` 跑满 1 iter ⇒ `EXIT=0`、
  `指纹核对 64 局 ✓`（worker 算源 + 主进程算目标切片，逐局比对）、`写入行数 == 清单总数`（33,620）、
  iter0 wall **22.2 s**（rollout 12.8 s + update 7.0 s）。
* **教训（写给以后加阶段的自己）**：只要在 worker 里留了**跨阶段的状态**（`_W["games"]` 这类），
  就必须假设"下一次任务可能落到**别的** worker 上"，除非显式用 per-worker 的通信通道
  （`Pipe`/`Queue`）或自己实现带 id 的调度。`Pool.map` 不是"按 worker 分片"。


