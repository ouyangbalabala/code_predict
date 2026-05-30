# AGENTS.md — code_predict 项目上下文与交接

> 本文件用于给任意 Cursor Agent（含 Remote-SSH 远程窗口）传递项目上下文。
> 远程窗口打开本仓库后，Agent 会自动读取本文件。最新研究方案见
> `DEG_SoftSensor/RESEARCH_PLAN.md`。

## 1. 项目总览

ZCP14 聚酯装置二甘醇(DEG)含量软测量。仓库为 monorepo，含 4 个子项目：

| 子项目 | 作用 | 状态 |
|---|---|---|
| `DEG_Prediction/` | 按工况(phase)训练 XGBoost/Ridge + 数据集构建脚本 | 可用 |
| `DEG_Agent/` | LangGraph Agent：按工艺快照路由到对应 phase 模型 (gemini-3-pro via zchat) | 可用 |
| `DEG_SoftSensor/` | **当前研究重点**：小样本/多工况软测量，目标发小论文 | 进行中 |
| `DEG_ClosedLoop/` | 闭环仿真/迭代脚手架 | 脚手架 |

## 2. 当前研究重点：DEG_SoftSensor

目标：小样本化验标签 + 海量无标注 DCS 数据 + 多工况下，做**有模型结构创新**的软测量，
配套消融实验、与已有方法对比、合适评价指标。方法工作名 **RA-SSS**（Regime-Aware
Self-Supervised Soft-sensor），详见 `DEG_SoftSensor/RESEARCH_PLAN.md`。

### 关键数据事实（建模动机）
- 176 条可用标注样本（169 条有完整 8h 序列）；DEG 范围 1.27–1.36，**std≈0.018（低方差）**
- 单点工艺量与 DEG 相关性弱（最大 |r|≈0.21）→ 信息在 8h 动态里
- 2 个主工况且极不均衡：high_stable 134 / reduced_rate 35
- 无标注 8h 窗口约 5.5 万段（≈310:1）→ 自监督金矿
- **重要早期结果**：朴素 Ridge(336 宽表特征) RMSE 0.0208、**R²=−0.28**，打不过"预测均值"
  (RMSE 0.0184)。这是论文 motivation 的核心证据。

### 已完成
- 工程骨架、`RESEARCH_PLAN.md`（创新点 C1/C2/C3、基线、消融、评价指标）
- `softsensor/data.py`：标注 wide+序列 / 无标注窗口 / 规则工况标签 + npz 缓存（已跑通）
- `softsensor/metrics.py`：RMSE/MAE/R²/MAPE/**RPD**/nRMSE + PICP/MPIW/NLL/CRPS（已跑通）
- `softsensor/splits.py`：重复分层 CV / 时间块 CV / 标签预算下采样
- `softsensor/baselines.py`：纯 numpy 的 mean/ridge/PLS/PCR/kNN + xgboost
- `softsensor/evaluate.py` + `scripts/run_baselines.py`：统一评估 + 结果表

### 待办（按优先级）
1. 跑通完整经典基线表（含 sklearn 的 RF/GPR、TabPFN）——**本机 Py3.9 BLAS 死锁，需在容器跑**
2. 监督时序基线：LSTM / GRU / TCN / Transformer
3. 自监督预训练 C1：掩码重构 + 工况对比
4. 条件 FiLM 回归头 C2 + 不确定性 C3
5. 消融矩阵 + 对比表/图 + Wilcoxon 显著性

## 3. 环境（重要）

- **本机 macOS 是 Python 3.9.6**，scipy/sklearn 的 BLAS 在新 macOS 上**死锁卡死**，
  sklearn/torch 系基线/模型跑不了；本机只用 numpy+xgboost 验证了框架。
- **容器（AutoDL, RTX 4090D, Ada Lovelace sm_89）用 CUDA 12.1–12.4 + PyTorch≥2.1 + Python 3.12**，
  这能彻底绕开本机 BLAS 问题，深度/SSL 模型应在容器训练。4090D 不是 Blackwell，无需 cu128；
  `pip install torch` 默认 cu121 轮子即可。
- 代码/venv/数据放数据盘 `/root/autodl-tmp`（系统盘仅 30G）。

### 容器初始化（建议）
```bash
cd /root/autodl-tmp && git clone https://github.com/ouyangbalabala/code_predict.git
cd code_predict/DEG_SoftSensor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -r requirements-dl.txt
python scripts/prepare_data.py      # 重建数据缓存(data/cache 已 gitignore)
python scripts/run_baselines.py     # 容器里 sklearn 不再死锁
```

## 4. 约定
- 评价主指标用 **RPD** 与 RMSE（低方差下 R² 不稳，需说明）。
- 工况标签按 1h 均值 feed_flow 规则（见 `softsensor/config.py:regime_of`），阈值可在消融里换聚类。
- 无标注窗口在数据构建期已做防泄漏（跳过与标注样本 8h 窗口重叠的锚点）。
- `.env`（含 API key）不入库；`data/cache`、`outputs`、`.venv` 均 gitignore。

## 5. 这段对话做到哪了（交接点）
- 刚把 monorepo 初始化并推到 `github.com/ouyangbalabala/code_predict`（分支 `code_predict`）。
- 用户已在 Cursor Remote-SSH 连上 AutoDL 容器（当前为无卡模式，先装环境）。
- **下一步**：在容器里按第 3 节初始化环境，跑通 `run_baselines.py`，然后推进待办第 1–2 项。
