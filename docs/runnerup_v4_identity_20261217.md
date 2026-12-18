# runnerup 对手版本核验

2026-12-17 核查 [SDK 对战入口](../code/test_match/match_via_sdk.py#L40) 指向的 `cpp_lure_v4/build/ai_cpp_lure_v4.exe`。建议对外称为“亚军作者公开 v4，paramtry4_aistorm64 参数”。尚无正式决赛激活记录或六个变体的完整强度比较。

## 可核实的对应关系

作者先在 [5 月 7 日的记录](https://github.com/omegafantasy/saiblo-30th-AI/commit/bfeeb53) 准备 v4 提交包，后于 [5 月 10 日定稿参数](https://github.com/omegafantasy/saiblo-30th-AI/commit/e58ec8d232bb7bf3ac797ba772b24b800afff0f8)，[同日归档](https://github.com/omegafantasy/saiblo-30th-AI/commit/6b004d6667915916f5ddb44984df9a6e0267a901) 保留六个不同的 v4 包。只有 `ai_cpp_lure_v4_paramtry4_aistorm64_20260510.zip` 的 `lure_strategy_v4_params.hpp` 与最终公开源码换行归一后相同。

本地普通 EXE 的 SHA-256 为 `7d9d8de417a432122ffc00f98f15e1cf0533a44c9d63a40bccf88c2fc6052e14`。用 MinGW `nm -C` 定位 `antgame::sdk::v4_lure_config_mutable()::tuning`，虚拟地址 0x1401cf080，映射 PE 的 .data 段至文件偏移 0x1cda80。按参数头声明顺序读取 77 个字段，bool、int、double 分别对齐到 1、4、8 字节。与六包逐项比对如下。

| 5 月 10 日包 | 默认值差异数 |
|---|---:|
| aggressive | 3 |
| aistorm32 | 7 |
| paramtry2_aistorm32 | 7 |
| paramtry3_aistorm64_dp16 | 3 |
| paramtry4_aistorm64 | 0 |
| test_cppzip_repack | 7 |

该检查只证明本地默认参数对应关系。平台选中版本、编译环境、限时下实际 rollout 次数仍需分别核对。

## 实力证据的边界

[作者实验记录](../其他版本ai/saiblo-30th-AI/Game1/antgame_ai_cpp/cpp_lure_v4/README.md#L79) 中 5 月 6 日 v4 对 v3 为 83 胜 45 负，对 heavy baseline 为 84 胜 44 负。那一批的普通动作时间参数为 3000/4000 ms，本地 EXE 为 4500/6000 ms，且后续改过策略参数。不能据此给 5 月 10 日各包排名。
