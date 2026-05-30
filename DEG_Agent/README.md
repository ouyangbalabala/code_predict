# DEG_Agent

A LangGraph agent that routes a process snapshot to the right phase-specific
DEG predictor trained under `../DEG_Prediction`.

```
ZCP14 process snapshot ───┐
                          ▼
          ┌──────────────────────────────────┐
          │ 1. classify_phase  (LLM)         │  ◀──── gemini-3-pro via zchat
          │    pick phase ∈ {stable,         │
          │    reduced_rate, ...}            │
          └──────────────┬───────────────────┘
                         ▼
          ┌──────────────────────────────────┐
          │ 2. predict_deg                   │  ◀──── per-phase xgboost/ridge
          │    load model.json + metadata    │       from DEG_Prediction
          │    feed metadata.features.names  │
          └──────────────┬───────────────────┘
                         ▼
          ┌──────────────────────────────────┐
          │ 3. explain_result  (LLM)         │
          │    operator-facing 中文摘要      │
          └──────────────┬───────────────────┘
                         ▼
                    AgentState
```

The Agent **does not retrain anything**. It only:

1. Reads `DEG_Prediction/outputs/deg_xgboost_analysis/<phase>/metadata.json` to
   discover what phase models are available.
2. Uses an LLM (default `gemini-3-pro` via `https://api.zchat.tech/v1`) to pick
   the right phase from the current process snapshot.
3. Loads the model (XGBoost booster or closed-form ridge JSON), predicts DEG,
   and asks the LLM to write a short operator-facing note.

## Layout

```
DEG_Agent/
├── README.md
├── requirements.txt
├── .env.example         <-- copy to .env, fill OPENAI_API_KEY
├── .gitignore
├── config.py            paths + env-driven LLM settings
├── llm_client.py        ChatOpenAI client pinned to the configured endpoint
├── model_registry.py    discover_models() + PhaseModel wrapper
├── feature_lookup.py    helpers for loading example rows from Wide_Model_Data
├── agent.py             LangGraph state machine (classify → predict → explain)
└── run_demo.py          end-to-end CLI: predict on test samples
```

## Setup

```bash
# 1. clone keys
cp .env.example .env
# edit .env to fill in OPENAI_API_KEY

# 2. virtual env + deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. make sure the per-phase models exist
ls ../DEG_Prediction/outputs/deg_xgboost_analysis/*/metadata.json
# if missing, run:
#   cd ../DEG_Prediction && python scripts/run_deg_xgboost_analysis.py
```

## Quickstart

```bash
# Run one sample from each phase's test split (default).
python run_demo.py

# Three samples from a single phase
python run_demo.py --phase stable --n 3

# Inference on a specific sample_id from Wide_Model_Data
python run_demo.py --sample-id ZCP14_20260411_0045

# Skip the LLM (heuristic routing + templated explanation), useful when
# behind a corporate proxy or running in a network sandbox.
python run_demo.py --no-llm
```

Expected output (one block per sample):

```
sample_id     : ZCP14_20260225_0115
actual phase  : stable
actual DEG_pct: 1.3000
selected phase: stable  (match=✓)
phase reason  : 进料流量 49948 接近正常稳产水平，温度压力波动小
model type    : xgboost
predicted DEG : 1.2950   error vs actual = -0.0050
test metrics  : rmse=0.0163  mae=0.0134  mape%=1.0211
explanation   :
    使用 stable 工况的 xgboost 模型预测 DEG=1.295%，处于规格 1.30±0.05 内 …
```

## Programmatic use

```python
from agent import run_agent

feature_row = {
    "now_feed_flow": 48923.0,
    "now_ester1_temp": 260.6,
    "win_8h_ester1_temp_std": 0.08,
    # ... fill in any features listed in metadata.features.names
}
result = run_agent(
    user_query="装置当前工况下，DEG 大约是多少？",
    feature_row=feature_row,
)
print(result["selected_phase"], result["prediction"])
print(result["explanation"])
```

`run_agent()` returns a dict containing at least:

| Key | Meaning |
|---|---|
| `selected_phase` | The phase chosen by the LLM (or by `phase_hint`) |
| `phase_reasoning` | Short justification for the phase choice |
| `prediction` | DEG (%) predicted by the phase model |
| `model_type` | `"xgboost"` or `"ridge"` |
| `metrics_test` | Per-phase test-split metrics from `metadata.json` |
| `explanation` | LLM-written operator note |
| `trace` | Step log (useful for debugging) |

## Adding a new phase

The Agent picks up new phases automatically:

1. Re-train DEG models under `DEG_Prediction` with the new phase tagged in
   `build_deg_dataset.py:load_process_data()`.
2. `run_deg_xgboost_analysis.py` will create
   `outputs/deg_xgboost_analysis/<new_phase>/metadata.json`.
3. Update the **classification rule** in `agent.py:classify_phase` (system
   prompt) so the LLM knows what the new phase looks like operationally.

No code changes are needed in `model_registry`, `predict_deg` or `run_demo`.

## Troubleshooting

**`Connection error` / `RemoteProtocolError` from openai/httpx.**
Almost always a proxy issue. The LLM client follows `HTTPS_PROXY` / `ALL_PROXY`
by default; if you are behind a sandbox/system proxy that mangles upstream
traffic, set either:

```bash
# Option A: tell httpx to ignore the env proxies
echo 'DEG_AGENT_TRUST_ENV=0' >> .env

# Option B: clear the proxies for the agent process only
HTTPS_PROXY= HTTP_PROXY= ALL_PROXY= python run_demo.py

# Option C: skip the LLM entirely
python run_demo.py --no-llm
```

**`No trained phase models found`.**
Re-run the per-phase training inside DEG_Prediction:
```bash
cd ../DEG_Prediction && python scripts/run_deg_xgboost_analysis.py
```

**`sample_id ... not found`.**
Make sure `DEG_NN_Dataset.xlsx` is up to date:
```bash
cd ../DEG_Prediction && python scripts/build_deg_dataset.py
```

## Security note

`.env` contains a real API key and **must not be committed**. The supplied
`.gitignore` already excludes it.
