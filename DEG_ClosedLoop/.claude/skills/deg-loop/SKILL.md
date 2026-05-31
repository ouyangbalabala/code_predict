---
name: deg-loop
description: DEG 软测量闭环的统筹技能。当需要推进 ZCP14 闭环（取数→识别工况→预测→偏差诊断→入库→按需训练）、解读 deg_loop.cli 的 tick/summary JSON、或按 workflow.md 决定下一步时使用。是 /init-loop 的核心知识库。
allowed-tools: Bash(.venv/bin/python -m deg_loop.cli:*), Read, Glob
---

# DEG 闭环统筹

闭环的完整 SOP 见 `workflow.md`，本技能补充「怎么读 tick JSON、何时派哪个子技能」的操作细节。

## 推进一条
```bash
.venv/bin/python -m deg_loop.cli tick
```
返回 JSON 关键字段：
- `routed_phase`：该样本最终归入的工况。
- `prediction` / `actual_DEG_pct` / `residual`：有模型时才有 `prediction`。
- `drift.classification` ∈ {normal, outlier, model_drift, novel}，`drift.action` 是建议动作。
- `train_result`：本 tick 是否触发了训练及其结果。
- `opened_phase`：若本 tick 开了新工况，给出新工况名。
- `status`：`ok` / `skipped_no_process` / `skipped_no_phase`（后两者跳过即可）。

## 分流规则
| drift.classification | 下一步 |
|---|---|
| `normal` | 继续 `tick` |
| `outlier` | 用 **deg-deviation-handle** 技能：标记观察，不动模型 |
| `model_drift` | 用 **deg-deviation-handle** → **deg-model-train**：重训该工况 |
| `novel` | 用 **deg-phase-identify** 复核 → 确属新工况再 **deg-deviation-handle** |

## 汇总
```bash
.venv/bin/python -m deg_loop.cli summary
```
输出各工况 `n_samples / model_type / model_family / cv_rmse / cv_mape_pct`。

## 成本与红线
- 默认批量推进、按段汇报，不要逐条长篇解说（haiku 测试期尤其注意 token）。
- 只走 CLI，不手改 `runtime/`；不重写算子。
