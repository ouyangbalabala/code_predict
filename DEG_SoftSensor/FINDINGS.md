# FINDINGS — 实验结论与方向决策记录

> 本文件记录 DEG_SoftSensor 第一轮完整实验的结果与据此做出的方向判断，供后续
> Agent / 作者接手，避免在已被证伪的路径上重复投入。日期：2026-05。
> 数据/方法/脚本见 `RESEARCH_PLAN.md`、`softsensor/`、`scripts/`。

## 0. 一句话结论
原 RA-SSS 主张（"工况对比自监督 + 条件 FiLM 在 RMSE/RPD 上显著超越基线"）**在本数据上不成立**：
存在 **RMSE≈0.0157 / RPD≈1.17 的硬预测上限**，C1（SSL）与 C2（FiLM）在任何标签预算下都无可靠增益。
研究价值需从"刷点精度"转向"**基准刻画 + 不确定性 + 工况鲁棒性**"（详见第 5 节）。

## 1. 环境（容器，已跑通）
- AutoDL RTX 4090D 24GB / 15 vCPU / 80GB；镜像自带 PyTorch 2.5.1+cu124、Python 3.12。
- venv 在 `DEG_SoftSensor/.venv`，通过 `_conda_base_torch.pth` 复用 base 的 torch（零额外下载）。
- 轻量栈（numpy/pandas/scipy/sklearn 1.8/xgboost）已装；sklearn 在容器**不再死锁**。

## 2. 数据画像（含本轮新发现）
- 169 个完整 8h 序列标注（high_stable 134 / reduced_rate 35），DEG std≈0.0185。
- 无标注窗口：stride60 → 1863；**stride15 → 7456**（用于 SSL，缓存 `data/cache/dataset_stride15.npz`）。
- **【关键新发现】DEG 标签被量化到 0.01**：169 样本仅 **10 个不同取值**（1.27…1.36），
  最小步长 0.01。本质接近 **10 级序数/分类问题**，而非连续回归。
- **噪声地板估计**（同工况相邻化验差分 /√2）：间隔≤6h σ≈0.006，≤12h σ≈0.009，≤24h σ≈0.013。
- 若地板=0.0157，则隐含可解释信号 std≈0.0097、R² 上限≈+0.28，**与实测 R²≈0.26–0.27 吻合**。

## 3. 基准结果（5×5 重复分层 CV）
### 3.1 经典基线（`scripts/run_baselines.py --sklearn`，`outputs/baselines/`）
最强 SVR：RMSE 0.0157 / R² +0.273 / RPD 1.176；GPR/RF/XGB/kNN 紧随（0.0160–0.0162）。
`mean` 基线 RMSE 0.0186；`ridge_a10` R²=−0.278（复现 motivation）。
TabPFN 因 HuggingFace 门控模型需 token，**未跑**（`TabPFNWrap` 代码已就绪，拿到 HF token 加 `--tabpfn`）。

### 3.2 监督时序基线（`scripts/run_seq_baselines.py`，`outputs/seq_baselines/`）
LSTM/GRU/Transformer：RMSE≈0.0158 / RPD≈1.17，与最强经典持平；**macroRMSE（0.0154–0.0155）
反优于所有经典方法** → 时序模型对小工况(reduced_rate)更鲁棒。TCN 偏弱(0.0167)。MLP=0.0160。

### 3.3 RA-SSS 的 C1×C2 消融（point 模式，`scripts/run_rasss.py --compare --point`）
| 配置 | RMSE | R² | RPD | macroRMSE |
|---|---|---|---|---|
| scratch + no-film | **0.0158** | +0.266 | **1.170** | 0.0155 |
| scratch + film (C2) | 0.0159 | +0.259 | 1.165 | 0.0157 |
| ssl + no-film (C1) | 0.0160 | +0.243 | 1.153 | 0.0159 |
| RA-SSS (C1+C2) | 0.0162 | +0.226 | 1.140 | 0.0160 |
→ **C1、C2 均无增益，组合反而略差**。

### 3.4 线性探针（冻结编码器，只训回归头）——最决定性
| 冻结编码器 | RMSE | R² | RPD |
|---|---|---|---|
| SSL 预训练 | 0.0164 | +0.211 | 1.129 |
| **随机权重** | **0.0158** | +0.262 | **1.168** |
→ **随机编码器已达上限**；SSL 预训练反而略微有害（对比学习过度强化 feed_flow/工况方向）。

### 3.5 标签效率（消融 F，`scripts/run_label_efficiency.py`，`outputs/label_efficiency/`）
| budget | scratch | RA-SSS | gain |
|---|---|---|---|
| 20 | 0.0174 | 0.0171 | +1.85% |
| 40 | 0.0162 | 0.0167 | −3.13% |
| 80 | 0.0164 | 0.0161 | +1.52% |
| 135 | 0.0158 | 0.0161 | −1.59% |
→ 增益 ±1–3% 来回跳，**无单调趋势**，均在 CV 噪声内。SSL 在小标签下也救不回来。

### 3.6 C3 不确定性 / 校准（`scripts/run_uncertainty.py`，`outputs/uncertainty/`，名义 95%）
| 方法 | RMSE | PICP | MPIW | NLL | CRPS |
|---|---|---|---|---|---|
| mc_dropout（仅认知） | 0.0158 | 0.17 | 0.0064 | 49.5 | 0.0116 |
| hetero（异方差/数据） | 0.0159 | 0.86 | 0.0496 | −2.607 | 0.0090 |
| hetero+MC | 0.0159 | 0.87 | 0.0507 | −2.627 | 0.0090 |
| ensemble（集成5） | 0.0158 | 0.88 | 0.0518 | −2.636 | 0.0090 |
| **GPR（经典参照）** | — | **0.95** | 0.0615 | **−2.747** | **0.0089** |
| BayesianRidge | — | 0.92 | 0.0673 | −2.648 | 0.0096 |
要点：(i) **MC-Dropout 单用严重欠覆盖**(PICP 0.17)；(ii) **异方差头满训不损失点精度**(0.0159≈0.0158)
且校准大幅改善；(iii) 集成/认知项把 PICP 推到 0.88、NLL 最优(深度)；(iv) **经典 GPR 校准最好**
(PICP=0.95、CRPS 最优)，与"简单方法即够"的主线一致。→ C3 是路径 B 中可立的真实贡献。

### 3.7 分工况指标（分层 CV，`outputs/analysis/per_regime.csv`）
**时序模型在稀有工况 reduced_rate(35条) 上显著更好**：GRU/LSTM/Transformer RMSE 0.0148–0.0151 /
RPD 1.28–1.30，优于 SVR/GPR 的 0.0159–0.0162 / RPD 1.19–1.22。→ 路径 B 可立"时序表征对小工况更鲁棒"。

### 3.8 temporal-block CV（部署真实评估，`outputs/temporal_cv/`）——最重磅
按时间扩窗外推（而非随机分层）评估，**所有方法 R² 全部转负，预测均值反而最优**：
| 方法 | RMSE | R² | RPD |
|---|---|---|---|
| **mean** | **0.0195** | −0.120 | 0.948 |
| gpr | 0.0199 | −0.166 | 0.930 |
| rf | 0.0223 | −0.456 | 0.832 |
| svr | 0.0226 | −0.505 | 0.818 |
含义：分层随机 CV 的"技能"(R²≈0.26)**很大程度来自时间相邻样本的泄漏/插值**；一旦时间外推就消失。
这是软测量评估中被低估的陷阱，**在真实数据上严格证明它本身即是有分量的贡献**，也再次坐实信号有限。

### 3.9 显著性（Wilcoxon 配对 OOF |误差|，`outputs/analysis/significance.csv`）
最佳=seq_lstm(MAE 0.01239)。**svr/xgboost/gru/transformer/gpr/rf/knn 与最佳无显著差异(p>0.05)**，
统计上并列在上限；ridge/pls/pcr/mean 等显著更差(p<0.05)。

### 3.10 图表（`outputs/figures/`）
fig1 基线RMSE+CI+噪声地板带；fig2 标签效率；fig3 校准(PICP/MPIW)；fig4 标签量化(10级)+最佳模型散点。

## 4. 为什么会这样（机理判断）
1. **标签量化**到 0.01 是硬约束：无法从 0.01 精度的标签里学到更细结构，RMSE 难低于量化尺度。
2. **低信噪比**：单点 |r|≤0.21，8h 动态里的增量信号有限，简单模型已榨干。
3. SSL 的掩码重构学"动态/重构"、工况对比学"工况判别"，二者都**不直接对齐 DEG 的微弱方向**，
   甚至挤占有用方向 → 负迁移。

## 5. 方向建议（按价值/可行性排序）
**B（已选定）**：重构贡献为"**严格基准 + 评估陷阱 + 不确定性 + 工况鲁棒性**"，四个可立点：
   (i) **评估协议陷阱（最强卖点）**：随机分层 CV 高估软测量技能，时间外推下 R²<0、打不过均值（3.8）；
   (ii) 14 方法全面 benchmark + Wilcoxon 显著性，揭示并解释上限（量化 0.01 / 低 SNR / 不均衡）；
   (iii) C3 校准不确定性：异方差头满训不损点精度且校准好，MC-Dropout 单用欠覆盖，GPR 校准最佳；
   (iv) 时序模型对稀有工况 reduced_rate 显著更鲁棒（3.7）。
   目标偏过程控制类期刊（IEEE TII / Control Eng. Practice / J. Process Control）。所有实验证据已就绪。
**C（可并行确认）**：联系工艺方确认化验**重复性误差**；若≈0.015 则"软测量已达测量噪声极限"本身是结论。
**序数视角（轻量试）**：10 级标签可试有序回归/分类 + 校准，或许更贴合问题，但难破信息上限。
**不建议**：继续在满标签 RMSE 上堆 SSL/FiLM 变体——证据已充分，回报低。

## 6. 已交付的可复用资产
- 完整评估框架：`metrics.py`(RMSE/MAE/R²/RPD/nRMSE + PICP/MPIW/NLL/CRPS)、`splits.py`、`stats.py`(bootstrap CI / Wilcoxon)、`evaluate.py`。
- 基线：`baselines.py`(numpy: mean/ridge/PLS/PCR/kNN/xgb + sklearn: RF/GPR/BayesianRidge/SVR + TabPFN 包装)。
- 时序：`seq_models.py`(MLP/LSTM/GRU/TCN/Transformer，含 `forward_seq`)、`seq_trainer.py`。
- RA-SSS：`ssl.py`(掩码重构+SupCon 预训练)、`rasss.py`(Condition-FiLM + 异方差/MC-Dropout + 标签预算)、`regimes.py`(规则/KMeans 工况)。
- 脚本：`run_baselines.py` / `run_seq_baselines.py` / `pretrain_ssl.py` / `run_rasss.py` / `run_label_efficiency.py`。
- 结果：`outputs/{baselines,seq_baselines,rasss,label_efficiency,ssl}/`。
