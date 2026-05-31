---
name: deg-model-train
description: 为某个工况按其样本量选择最合适的模型族并训练，落地 model+metadata 到注册表。当某工况首次达到可训练样本量、跨过样本量档位、或被偏差处置要求重训时使用。
allowed-tools: Bash(.venv/bin/python -m deg_loop.cli:*), Read
---

# 模型训练

职责：为指定工况训练/刷新一个**与样本量匹配**的模型，并核对结果合理。

## 步骤
1. 看样本量：
   ```bash
   .venv/bin/python -m deg_loop.cli sample-counts
   ```
2. 训练：
   ```bash
   .venv/bin/python -m deg_loop.cli train --phase <phase>
   ```
3. 解析 JSON：`family / model_type / n_samples / n_features / cv_metrics / pred_std`。
4. 核对选模规则（见 workflow.md §3）：
   - 样本量与 `family` 是否匹配：n<8 基线 / n<30 岭 / n<80 浅层xgb / n≥80 全网格。
   - `n_features` 是否 ≤ n/3（防过拟合）。
   - `cv_metrics.rmse` 是否合理（DEG 规格带 ±0.05，RMSE 远大于 0.05 要警惕）。

## 输出
该工况：模型族与类型、样本量、特征数、CV RMSE/MAE/MAPE、`pred_std`，
以及一句话评价（是否健康、是否建议继续积累样本后升级模型）。

## 红线
样本不足时不要强行上复杂模型；不要手改 `runtime/` 文件。
