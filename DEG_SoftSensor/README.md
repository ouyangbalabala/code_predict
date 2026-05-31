# DEG_SoftSensor

Research code for **small-sample, multi-regime industrial soft sensing** — predicting
DEG(%) for the ZCP14 polyester line from abundant DCS process data and scarce lab labels.

The proposed method (**RA-SSS**, Regime-Aware Self-Supervised Soft-sensor) and the full
experimental design (innovation, baselines, ablations, evaluation metrics) are described
in **[`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)** — read that first.

## Why this is hard (data facts)
- 176 usable lab labels; DEG range 1.27–1.36 (**std ≈ 0.018**, low variance).
- Single-point process readings correlate weakly with DEG (max |r| ≈ 0.21).
- 2 main operating regimes, highly imbalanced (high-stable 142 / reduced 34).
- **54k+ unlabeled 8h windows** available (≈310:1 vs labels) → self-supervision target.

## Layout
```
DEG_SoftSensor/
├── RESEARCH_PLAN.md          # method + experiment design (the important doc)
├── requirements.txt          # light stack: data prep, classical baselines, metrics
├── requirements-dl.txt       # torch / tabpfn (optional, for deep + SSL models)
├── softsensor/
│   ├── config.py             # paths, schema, regime thresholds
│   ├── data.py               # labeled wide+seq / unlabeled windows / regimes (+cache)
│   ├── metrics.py            # rmse/mae/r2/mape/rpd/nrmse + picp/mpiw/nll/crps
│   └── splits.py             # repeated-stratified CV / temporal-block CV / label budgets
├── scripts/
│   └── prepare_data.py       # build & cache dataset → data/cache/
└── data/cache/, outputs/     # generated artifacts (gitignored)
```

## Setup
```bash
cd DEG_SoftSensor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # light stack first
python scripts/prepare_data.py           # build + cache dataset, prints summary

# later, for the deep / self-supervised models:
pip install -r requirements-dl.txt
```

## Status
- [x] Data audit, project scaffold, research plan
- [x] Data preparation (labeled wide+seq, unlabeled windows, regime labels, caching)
- [x] Evaluation framework (metrics + CV splitters)
- [x] Classical baselines (PLS / Ridge / RF / XGBoost / GPR / SVR; TabPFN gated by HF token)
- [x] Supervised sequence models (LSTM / GRU / TCN / Transformer)
- [x] Self-supervised pretraining (masked reconstruction + regime-contrastive)
- [x] Condition-FiLM regression head + uncertainty (heteroscedastic / MC-Dropout / ensemble)
- [x] Ablations: C1xC2 matrix, label-efficiency curve, C3 calibration
- [!] **Key result: C1/C2 give no RMSE/RPD gain — hard ceiling ~RMSE 0.0157 / RPD 1.17.**
      See **[`FINDINGS.md`](FINDINGS.md)** for the full evidence and the recommended pivot
      (rigorous benchmark + uncertainty + regime robustness).
