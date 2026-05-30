# DEG_ClosedLoop — DEG 软测量闭环 Agent (Claude Code 三层框架)

聚酯装置 ZCP14 二甘醇(DEG)软测量的**闭环系统**：模拟按时间顺序取数 → 自动识别工况 →
归入对应样本库 → 按样本量选模型训练 → 在线预测 → 偏差/漂移诊断与处置 → 必要时重训或开新工况。

```
                       ┌───────────────────────────────────────────┐
   ZCP14 化验+DCS  ───▶ │  sim_clock  按时间顺序模拟取数(一条一条)      │
                       └───────────────┬───────────────────────────┘
                                       ▼
   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
   │ features     │──▶│ phase_rules  │──▶│ predict      │──▶│ drift        │
   │ 8h窗口构特征  │   │ 识别工况/新工况│   │ (若已有模型)  │   │ 偏差三分支决策 │
   └──────────────┘   └──────┬───────┘   └──────────────┘   └──────┬───────┘
                             ▼                                      ▼
                      ┌──────────────┐  按样本量选族   ┌──────────────────────────┐
                      │ sample_store │───────────────▶│ model_selector + trainer  │
                      │ 分工况样本库  │                 │ baseline/ridge/xgb 自动升级│
                      └──────────────┘                 └──────────────────────────┘
```

## 1. 三层 Agent 架构

| 层 | 角色 | 实体 |
|---|---|---|
| **L1 主 session** | 整体调度：推进 tick、汇总、决定派发 | `CLAUDE.md`(项目宪法) |
| **L2 子 agent** | 各司其职，通过 CLI 干活 | `.claude/agents/{phase-identifier, model-trainer, deviation-handler}.md` |
| **L0 确定性算子** | 所有数值计算 | `deg_loop/*.py` + 统一 `deg_loop.cli` |
| **Hooks** | 确定性副作用/安全闸 | `.cursor/hooks.json` + `.cursor/hooks/*.py` |

主 session 只调度不算数；子 agent 聚焦单一任务；Hook 做无需推理的确定性动作（审计日志、破坏性命令防护）。

## 2. 目录结构

```
DEG_ClosedLoop/
├── CLAUDE.md                  # L1 项目宪法 + 闭环 SOP
├── README.md
├── requirements.txt
├── run_simulation.py          # 纯 Python 跑通整个闭环(演示/回归)
├── demo_deviation.py          # 偏差三分支决策演示
├── .claude/agents/            # L2 子 agent 定义
│   ├── phase-identifier.md
│   ├── model-trainer.md
│   └── deviation-handler.md
├── .cursor/                   # Hooks (当 DEG_ClosedLoop 作为工作区根时生效)
│   ├── hooks.json
│   └── hooks/{guard_destructive.py, audit_cli.py}
├── deg_loop/                  # L0 确定性算子
│   ├── config.py              # 路径/特征签名/阈值
│   ├── dataio.py              # 数据加载 + parquet 缓存
│   ├── sim_clock.py           # 模拟取数(按时间顺序回放)
│   ├── features.py            # 单样本特征构造(离线→在线桥)
│   ├── phase_rules.py         # 规则识别工况 + 新工况判定 + 包络自学习
│   ├── sample_store.py        # 分工况样本库(csv)
│   ├── model_selector.py      # 按样本量选模型族
│   ├── trainer.py             # K折CV训练 + 落注册表
│   ├── predictor.py           # 加载推理 + 不确定性区间
│   ├── drift.py               # 偏差/漂移三分支决策
│   ├── orchestrator.py        # 单 tick 闭环编排
│   └── cli.py                 # 统一 CLI 入口
└── runtime/                   # 运行时状态(git 忽略)
    ├── process_cache.parquet  # DCS 数据缓存
    ├── sample_store/<phase>.csv
    ├── models/<phase>/{model.json|model.ubj, metadata.json, cv_predictions.csv}
    ├── logs/{predictions.jsonl, events.jsonl, cli_audit.log}
    ├── phase_definitions.json # 工况包络(自学习)
    └── state.json             # 仿真游标
```

## 3. 安装

```bash
cd DEG_ClosedLoop
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

数据来源复用同级 `../DEG_Prediction/` 下的 `ZCP14历史数据.xlsx` 与 `DEGResult.xlsx`。

## 4. 快速开始

```bash
# 纯 Python 跑通整个闭环 (推荐先跑这个看效果)
.venv/bin/python run_simulation.py --reset --ticks 10000

# 偏差三分支决策演示 (model_drift / outlier / novel 如何区分)
.venv/bin/python demo_deviation.py
```

`run_simulation.py` 会按时间顺序回放全部化验样本，逐条识别工况、预测、检查偏差、入库、按需训练，
最后打印各工况样本量/模型族/CV 指标与在线预测统计。

### 实测结果(全部 176 条样本)

| 工况 | 样本量 | 模型族 | CV_RMSE | CV_MAPE |
|---|---|---|---|---|
| stable | 134 | xgb_full | 0.0161 | 0.96% |
| reduced_rate | 34 | xgb_small | 0.0169 | 1.07% |
| low_rate | 1 | baseline | — | — |

模型随样本量自动升级：`baseline → bayesian_ridge(n≥8) → xgb_small(n≥30) → xgb_full(n≥80)`。
在线全局 MAE≈0.019，MAPE≈1%。

## 5. 作为 Claude Code Agent 驱动 (L1/L2)

把 `DEG_ClosedLoop/` 作为工作区根打开，Claude 读取 `CLAUDE.md` 后即可调度。
所有动作通过统一 CLI，每条命令输出**单个 JSON**：

```bash
.venv/bin/python -m deg_loop.cli status          # 仿真进度
.venv/bin/python -m deg_loop.cli tick            # 推进一条, 跑完整闭环
.venv/bin/python -m deg_loop.cli identify --index 0
.venv/bin/python -m deg_loop.cli train  --phase stable
.venv/bin/python -m deg_loop.cli predict --phase stable --index 12
.venv/bin/python -m deg_loop.cli drift-report --phase stable
.venv/bin/python -m deg_loop.cli summary
```

典型调度流程(主 session)：
1. `tick` 推进；读 `drift.classification`。
2. `normal` → 继续；否则派 **deviation-handler** 子 agent 处置。
3. 跨样本量档位 / drift 要求时派 **model-trainer**；对 `novel` 派 **phase-identifier** 复核。

## 6. 关键设计

### 6.1 同工况"DCS 多、DEG 标签少"如何充分建模
- **历史段免费扩样本**：未标注的历史 DCS 按 `feed_flow` 自动归入已知工况(本例把大段历史并入 stable，stable 从 ~29 涨到 134)。
- **按样本量选模型族**(`model_selector.py`)：样本越少模型越简单、越强正则；`n<30` 用能给**预测区间**的贝叶斯岭回归。
- **特征数 ≪ 样本数**：top-k by |Pearson|，k ≤ n/3，防过拟合。
- **K 折交叉验证**取代单次脆弱划分：`n<5` 折数自适应，指标更可信。
- 模型保存为纯 JSON / xgboost 原生格式(无 pickle)，`metadata.json` 与 `DEG_Prediction` 同构，注册表可互换。

### 6.2 预测与实际大偏差怎么处理 (`drift.py`, image1 §5.3)
保守迭代——默认不动模型，统计上确认才处置：

| 分类 | 判据(抗单点尖峰: 用滚动**中位**残差) | 动作 |
|---|---|---|
| `normal` | 残差在 ±0.10 内 | `log_only` 仅记录 |
| `outlier` | 单条偏差大、非持续 | `flag_watch` 标记观察(疑似单点化验异常)，不动模型 |
| `model_drift` | 连续多条超限，或滚动中位残差 ≫ 历史 CV RMSE | `retrain_phase` 重训该工况 |
| `novel` | 偏差大且工艺签名离群(不属任何已知工况) | `open_new_phase` 开新工况→收集样本→达阈值训练 |

`demo_deviation.py` 给出五个场景的判定演示。

## 7. Hooks (确定性操作)
- `guard_destructive.py` (`beforeShellExecution`, failClosed)：拦截 `reset-all` / `rm -rf runtime` 等破坏性命令，要求人工确认。
- `audit_cli.py` (`afterShellExecution`)：把每次 `deg_loop.cli` 调用追加到 `runtime/logs/cli_audit.log`，形成可追溯轨迹。

> 注：Cursor 项目 hooks 读取**工作区根**的 `.cursor/hooks.json`。本目录的 hooks 在
> 将 `DEG_ClosedLoop/` 作为工作区根打开时生效；若工作区根是 `code_predict/`，
> 可把 `.cursor/` 复制到 `code_predict/.cursor/`。

## 8. 后续可扩展
- 序列模型(TCN/LSTM + 自监督预训练)用满 97×16 的 8h 序列。
- 贝叶斯/GPR 预测区间接入 drift 判定(用不确定性而非固定阈值)。
- 重训灰度上线 + 版本号管理(`metadata.json` 加 `version`)。
- 真正的实时入口：用 `features.build_feature_row(sample_time, 8h_history)` 接 DCS 实时流。
