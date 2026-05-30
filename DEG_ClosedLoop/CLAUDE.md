# DEG 软测量闭环 Agent — 项目宪法 (CLAUDE.md)

本项目用 **Claude Code 三层 Agent 框架** 实现聚酯装置 ZCP14 的二甘醇 (DEG) 软测量闭环：
自动识别工况 → 归入对应样本库 → 按样本量选模型训练 → 在线预测 → 偏差/漂移处理 → 必要时重训或开新工况。

> 你（Claude）是这个闭环的**调度者**。所有确定性计算都已封装成 `deg_loop` 的 CLI 子命令，
> 你的职责是按 SOP 编排它们、解读 JSON 结果、在异常时做判断并触发对应子任务。
> **不要自己用 Python 重写这些算子**，一律调用 CLI。

---

## 1. 三层架构

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 1  主 session (orchestrator)                            │
│   读取本文件; 按 tick 推进仿真; 汇总状态; 决定何时派发子任务      │
└───────────────┬─────────────────────────────────────────────┘
                │ spawn (Task / 次 session)
                ▼
┌─────────────────────────────────────────────────────────────┐
│ Layer 2  子 agent (.claude/agents/*.md)                       │
│   phase-identifier   — 识别工况 / 判定新工况                    │
│   model-trainer      — 按样本量选模型族并训练                    │
│   deviation-handler  — 预测偏差诊断与处置 (§5.3 三分支)          │
└───────────────┬─────────────────────────────────────────────┘
                │ 调用 CLI (deterministic)
                ▼
┌─────────────────────────────────────────────────────────────┐
│ Layer 0  deg_loop CLI (确定性算子)                             │
│   sim_clock / features / phase_rules / sample_store /         │
│   model_selector / trainer / predictor / drift / orchestrator │
└─────────────────────────────────────────────────────────────┘
                ▲
   Hooks (.claude/hooks/) — 确定性副作用: 记录预测日志 / tick 后漂移巡检
```

- **主 session**：只做调度与汇总，不做数值计算。
- **次 session / 子 agent**：每个聚焦一件事，通过 CLI 干活，返回结构化结论。
- **Hook**：确定性、无需推理的动作（写日志、跑巡检），由事件自动触发。

## 2. 运行环境

- Python venv: `.venv/`（已装 `requirements.txt`）。
- 所有命令在 `DEG_ClosedLoop/` 目录下执行，统一入口：

```bash
.venv/bin/python -m deg_loop.cli <subcommand> [args]
```

- 每个子命令向 stdout 打印**单个 JSON**，请解析 JSON 而不是正则抓文本。

## 3. CLI 速查

| 命令 | 作用 |
|---|---|
| `status` | 仿真游标 + 数据覆盖 |
| `peek-next` | 看下一条样本（不前进）|
| `tick` | 前进一条样本，跑完整闭环（识别→预测→偏差→入库→按需训练）|
| `run --ticks N` | 连续前进 N 条 |
| `identify --index i` | 只对第 i 条样本识别工况 |
| `train --phase P` | 训练/刷新工况 P 的模型 |
| `predict --phase P --index i` | 用 P 的模型预测第 i 条 |
| `sample-counts` | 各工况样本量 |
| `phases` | 各工况包络定义 |
| `drift-report --phase P` | P 的滚动残差与历史误差 |
| `summary` | 全局闭环汇总 |
| `reset` / `reset-all` | 重置游标 / 清空全部状态 |

## 4. 工况与建模规则 (领域知识)

- **目标**：`target_DEG_pct`，规格 **1.30 ± 0.05** (%)。
- **工况签名**：主看进料流量 `feed_flow`（kg/h）。经验区间：
  - `stable` 稳产 ~50000；`reduced_rate` 减产 ~44000；`low_rate` 低负荷 ~39000。
- **历史段并入**：未显式标注的历史数据按 `feed_flow` 自动归入上述工况，**等于免费扩样本**。
- **按样本量选模型** (核心策略，见 `model_selector.py`)：
  - `n < 8` → 基线（相位均值，仅兜底）
  - `8 ≤ n < 30` → 贝叶斯岭回归（线性强正则，**给预测区间**）
  - `30 ≤ n < 80` → 浅层 XGBoost（depth ≤ 2）
  - `n ≥ 80` → 完整小样本 XGBoost 网格
  - 特征数始终 **远小于样本数**（top-k by |Pearson|，k ≤ n/3），用 K 折 CV 评估。

## 5. 闭环 SOP (主 session 每步怎么走)

### 5.1 正常推进
1. `tick` 推进一条。读取返回 JSON 的 `routed_phase / prediction / actual / drift / train_result`。
2. 若 `drift.classification == "normal"` → 继续下一条，**无需派子 agent**。

### 5.2 偏差处置 (派 deviation-handler)
当 `tick` 返回的 `drift.classification` 为 `outlier / model_drift / novel`，
派 **deviation-handler** 子 agent，传入该 tick 的 JSON，让它按下表决策并执行：

| 分类 | 判定 | 动作 |
|---|---|---|
| `normal` | 残差在 ±0.10 内 | 仅记录 |
| `outlier` | 单条残差大，但工况匹配且非连续 | 标记观察，不动模型 |
| `model_drift` | 滚动误差 ≫ 历史 CV RMSE，或连续多条超限 | 触发**该工况**重训 (`train --phase`) |
| `novel` | 残差大且工艺签名离群（不属任何已知工况） | 开新工况标签 → 收集样本 → 达阈值训练 |

### 5.3 训练
- 样本量跨过档位边界、或每 10 条、或 drift 要求时，`orchestrator` 会自动调 `trainer`。
- 你也可手动 `train --phase P` 强制刷新。

### 5.4 汇总
- 阶段性用 `summary` 输出各工况样本量、模型族、CV 指标，向用户汇报。

## 6. 红线
- 不要绕过 CLI 直接改 `runtime/` 下的文件。
- 不要在样本不足时强行上复杂模型（违反 §4 选择规则）。
- `novel` 一定要人工/agent 确认后再开新工况，避免把正常波动误判成新工况而碎片化。
- 不提交 `runtime/`（已在 .gitignore）。
