---
name: deg-deviation-handle
description: 当 DEG 闭环某次 tick 的 drift.classification 是 outlier/model_drift/novel（预测与实际化验值偏差大）时，诊断根因并按三分支保守处置（标记观察/重训该工况/开新工况）。
allowed-tools: Bash(.venv/bin/python -m deg_loop.cli:*), Read
---

# 偏差处置

核心原则：**保守迭代**——默认不动模型，只有统计上确认问题才处置。

## 输入
一次 tick 的 JSON（含 `routed_phase / prediction / actual_DEG_pct / residual / drift / phase_*`）。

## 步骤
1. 拉该工况滚动误差：
   ```bash
   .venv/bin/python -m deg_loop.cli drift-report --phase <phase>
   ```
2. 按分类执行：

   | 分类 | 进一步确认 | 动作 |
   |---|---|---|
   | `outlier` | 残差大但工况匹配、非连续；疑似单点化验异常 | **不动模型**，记录观察，建议人工核对该化验值 |
   | `model_drift` | 滚动 MAE ≫ 历史 CV RMSE，或连续多条超限 | 用 **deg-model-train** 重训该工况；报告新旧 CV RMSE 对比 |
   | `novel` | `is_novel=true` 且工艺签名远离所有已知工况 | 先用 **deg-phase-identify** 复核确属新工况，再确认 orchestrator 已开的新工况标签；建议继续攒样本到阈值再训练 |

3. 处置后**复验**：再 `drift-report` 或 `summary`，确认 CV RMSE 没变差、滚动误差回落。

## 输出
最终分类、根因假设、已执行动作、动作后指标对比、给运行人员的一句话建议。

## 红线
- 不要因单条残差大就重训（先确认连续性/统计显著）。
- 不要把正常工况波动误判为新工况。
- 一切通过 CLI 执行，不手改 `runtime/`。
