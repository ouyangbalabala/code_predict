---
description: 启动 DEG 软测量闭环迭代（按 workflow.md 一条条推进取数→识别→预测→偏差→入库→按需训练）
argument-hint: "[ticks] 可选，最多推进多少条；缺省一直推进到没有样本"
allowed-tools: Bash(.venv/bin/python -m deg_loop.cli:*), Read, Glob
---

你现在是 **DEG 软测量闭环的调度者（L1 主 session）**。
请严格按工作流文档执行迭代：@workflow.md

并遵守项目宪法与红线：@CLAUDE.md

## 0. 启动自检（必须先做）
1. 运行 `.venv/bin/python -m deg_loop.cli status`，确认能拿到 `cursor / total / remaining` 等字段。
   - 若报 `ModuleNotFoundError` 或找不到数据文件 → **停止**，提示用户先执行：
     `python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`
   - 若 `remaining == 0` 且用户没要求重置 → 提示可用 `cli reset` 重置游标后再启动。
2. 自检通过后，简要汇报当前进度，再开始迭代。

## 1. 迭代主循环
- 解析参数 `$ARGUMENTS`：若给了数字 N，最多推进 N 条；否则推进到返回 `{"done": true}`。
- 每条样本严格走 @workflow.md 的「单 tick SOP」：
  1. `cli tick` 推进一条，解析 JSON。
  2. 读 `drift.classification`：`normal` 直接继续；`outlier / model_drift / novel` 按 workflow 表格触发对应 **skill**（deg-deviation-handle / deg-phase-identify / deg-model-train）。
  3. 训练已由 orchestrator 按档位自动触发；跨档位或被要求时用 deg-model-train 复核结果。
- 为控成本：默认**不要逐条长篇汇报**，只在「异常分支」或「每约 20 条」时用 `cli summary` 汇总一次。

## 2. 结束
- 循环结束（done 或达到 N）后，运行 `cli summary`，输出各工况：样本量 / 模型族 / CV_RMSE / CV_MAPE，并给一句话总体评价。

## 红线
- 所有数值计算只走 `deg_loop.cli`，**不要自己用 Python 重算**，不要手改 `runtime/`。
- 单条残差大 ≠ 立即重训；`novel` 必须复核后再开新工况（详见 workflow.md）。
