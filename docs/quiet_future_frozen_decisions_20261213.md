# 静默未来策略的固定局面诊断

## 计划

从 C055 对冠军的 8750940–8750947 八个种子、双座共 16 局抽样。只取 C055 的决策时点，每局按实际长度三等分，每段等距取 16 个区间的中点，总计 768 根。抽样不读取候选模型的判分或原动作。用原生引擎还原双方完整动作，核对终局、血量、回合数及胜方，验证评估前后根状态和 RNG 不变。

锁定相同的合法类集合，用 CPU 单线程比较 full16 与 small 的类概率，记录双向 KL（自然对数）、top-1 分歧和 HOLD、建塔、拆塔、闪电等类别的流入流出，分座位和阶段查看。另将 full16 的有效未来帧替换成当前帧，保留真实有效位和补零位置，作为分布外敏感性诊断。该替换仍暴露提前终局时长，不能据此归因 RNG 或推断胜率。只读取现成对局，无需重新开赛。

## 使用

从仓库根目录运行。输出 JSON 含模型文件 SHA256、分组统计和各根合法类对应的 logp。方向统一从 small 或 repeat 指向 full16。保留部署入口的当前帧编码口径，旧 small 用 FP32，full16 按 checkpoint 的 board_dtype，未来帧用 FP16。

```sh
python code/test_match/quiet_future_frozen_decisions.py --full16 training_history/ppo_quiet_future_full16_pilot_20261213/iter0012.pt --small training_history/ppo_quiet_future_control_pilot_20261213/iter0012.pt --out training_history/ppo_quiet_future_dev_20261213/frozen_iter12.json
```

## 短测验证

用 `ppo_quiet_future_smoke_20261213/iter0001.pt` 对 `ppo_v3_e3_long/iter0150.pt` 验证，输出 [frozen_smoke.json](../training_history/ppo_quiet_future_dev_20261213/frozen_smoke.json)。16 局终局全部复现，根指纹与座位的组合有 768 种，21 根在第 16 帧前结束。7 对换座局第 5 回合的引擎状态相同，观察座位不同。

| 对照 → 短测 full16 | 平均正向 KL | 平均反向 KL | top-1 变化 | HOLD 净增 | 建塔净增 | 拆塔净增 | 闪电净增 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 | 0.03777 | 0.03651 | 61/768（7.94%） | −30 | −20 | +50 | 0 |
| 短测 full16 重复当前帧 | 3.10e−8 | 3.10e−8 | 0/768 | 0 | 0 | 0 | 0 |

E3 到短测 full16 的变化中，先后手各 31、30 次，前中后段各 17、18、26 次。39 次从 HOLD 转拆塔，11 次从建塔转拆塔。短测只更新过一轮且 E3 未同步训练，不能把变化归因于静默未来输入。待两臂同配方训练完成后再用上方命令对照。
