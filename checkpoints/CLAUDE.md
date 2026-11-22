这里用来存关键的checkpoint，但训练中间的checkpoint存training_history里不要存在这里。
在 docs\checkpoints.md 记录这里存的checkpoints的相关信息

---

## 加 ckpt 的格式要求（2026-11-22 补，起因：4 个 PPO ckpt 入库了但总览表没更新 ⇒ 别人以为没入库）

**三步，缺一步等于没做：**

1. **拷文件 + 起名**：`<系列>_<配置>_iter<迭代号>.pt`（小写下划线，名字里要能看出关键配置，例如
   `ppo_e3_s1hp_mlp_iter0150.pt` = s1hp 位置 + MLP 头 + 第 150 迭代）。
2. **`docs/checkpoints.md` 改两处**：
   * **§1「已入库」总览表**加一行：`文件 | 来源路径 | 大小 | 是什么/为什么留（sha256 前 12 位…）`；
   * **文末加一个 `## <编号> <文件名>（<大小>）` 小节**：来源路径 / 是什么 / **训练配置** /
     **实测读数（对手+局数+胜率+Δhp）** / **sha256 全文**。
   ⇒ ⚠️ **只写小节不写总览表 = 别人找不到**（2026-11-22 就是这么漏的）。
3. **核对 sha256 + 提交**（用仓库已配置作者，不要覆盖 `user.name/email`）：
   ```
   python -c "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path('checkpoints/<名字>.pt').read_bytes()).hexdigest())"
   git add checkpoints/<名字>.pt docs/checkpoints.md
   git commit -m "feat(ckpt): 入库 <名字>（<一句话是什么>）"
   ```

**为什么较真**：所有实验臂都按**路径**引用 `training_history/...`（那目录在 `.gitignore` 里）
⇒ 清理一次，那批实验就永久不可复现。ckpt 很小（PPO 策略 ~230-256 KB），入库成本极低。