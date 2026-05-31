# DEG 闭环工作流 (workflow.md)

> 这是 `/init-loop` 的执行剧本，也是闭环 SOP 的唯一真相源。
> 所有数值计算一律走 `deg_loop.cli`（每条命令输出**单个 JSON**），不要手算、不要改 `runtime/`。

## 0. 运行约定
- 统一入口：`.venv/bin/python -m deg_loop.cli <subcommand> [args]`
- 解析 stdout 的 JSON，不要用正则抓文本。
- 领域目标：`target_DEG_pct`，规格 **1.30 ± 0.05 (%)**；工况主看进料流量 `feed_flow`。

## 1. CLI 速查
| 命令 | 作用 |
|---|---|
| `status` | 仿真游标 + 数据覆盖 |
| `peek-next` | 看下一条样本（不前进）|
| `tick` | 前进一条，跑完整闭环（识别→预测→偏差→入库→按需训练）|
| `run --ticks N` | 连续前进 N 条 |
| `identify --index i` | 只对第 i 条识别工况 |
| `train --phase P` | 训练/刷新工况 P 的模型 |
| `predict --phase P --index i` | 用 P 的模型预测第 i 条 |
| `sample-counts` / `phases` | 各工况样本量 / 包络定义 |
| `drift-report --phase P` | P 的滚动残差与历史误差 |
| `summary` | 全局闭环汇总 |
| `reset` / `reset-all` | 重置游标 / 清空全部状态 |

## 2. 单 tick SOP（主循环每一步）
1. **推进**：`cli tick`。解析关键字段：
   `routed_phase / prediction / actual_DEG_pct / residual / drift / train_result / opened_phase`。
2. **分支决策**（读 `drift.classification`）：

   | 分类 | 含义 | 动作 | 调用 skill |
   |---|---|---|---|
   | `normal` | 残差在 ±0.10 内 | 仅记录，继续下一条 | — |
   | `outlier` | 单条残差大、工况匹配且非持续 | 标记观察，**不动模型** | `deg-deviation-handle` |
   | `model_drift` | 连续多条超限 / 滚动中位残差 ≫ 历史 CV RMSE | **重训该工况** | `deg-deviation-handle` → `deg-model-train` |
   | `novel` | 残差大且工艺签名离群 | 复核后**开新工况** | `deg-phase-identify` → `deg-deviation-handle` |

3. **训练**：样本量跨档位、每 10 条、或 drift 要求时，`orchestrator` 已自动调 `trainer`；
   跨档位/被要求重训时用 `deg-model-train` 复核 family 与样本量是否匹配、CV 是否健康。
4. **汇总**：每约 20 条或循环结束时 `cli summary` 汇报。

## 3. 按样本量选模型（领域规则，核对用）
- `n < 8` → 基线（相位均值兜底）
- `8 ≤ n < 30` → 贝叶斯岭回归（线性强正则，给预测区间）
- `30 ≤ n < 80` → 浅层 XGBoost（depth ≤ 2）
- `n ≥ 80` → 完整小样本 XGBoost 网格
- 特征数始终 ≤ n/3（top-k by |Pearson|），K 折 CV 评估。

## 4. 红线
- 单条残差大 ≠ 立即重训：先确认连续性 / 统计显著（看 `drift-report`）。
- `novel` 必须先复核是不是落在两个已知工况之间的「过渡带」，确属离群才开新工况，避免碎片化。
- 样本不足时不要强行上复杂模型；不要绕过 CLI 直接改 `runtime/`。
