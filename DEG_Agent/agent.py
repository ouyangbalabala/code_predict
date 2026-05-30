"""LangGraph DEG prediction agent.

Workflow
--------
1. `classify_phase`   - decide which trained phase model applies. If the caller
                        already provided a `phase_hint`, we trust it; otherwise
                        we ask the LLM to pick from the available phases using
                        the current process readings.
2. `predict_deg`      - look up the chosen PhaseModel from the registry and run
                        a deterministic inference.
3. `explain_result`   - have the LLM write a short operator-facing note about
                        the prediction, the applicable phase model and any
                        spec-band concerns.

The state object is a plain TypedDict so the agent can be embedded easily
inside a larger LangGraph or called as a function (see `run_agent`).
"""

from __future__ import annotations

import json
import re
from typing import Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

import config
from feature_lookup import process_summary
from llm_client import get_llm
from model_registry import PhaseModel, discover_models, summarize_registry


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------


class AgentState(TypedDict, total=False):
    user_query: str                     # what the operator/system asked
    feature_row: dict                   # the wide-format feature row to predict on
    phase_hint: Optional[str]           # optional override from caller
    use_llm: bool                       # if False, fall back to heuristics (offline)

    available_phases: list[str]
    phase_summary: str
    selected_phase: Optional[str]
    phase_reasoning: Optional[str]

    prediction: Optional[float]
    model_type: Optional[str]
    metrics_test: Optional[dict]

    explanation: Optional[str]
    error: Optional[str]
    trace: list[str]                    # human-readable step log


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


_VALID_JSON_RE = re.compile(r"\{[\s\S]*\}")


def _registry() -> dict[str, PhaseModel]:
    return discover_models(config.MODELS_DIR)


def _log(state: AgentState, msg: str) -> None:
    state.setdefault("trace", []).append(msg)


def _heuristic_phase(snapshot: dict, registry: dict[str, PhaseModel]) -> tuple[str, str]:
    """Cheap deterministic phase router used when LLM is unavailable.

    Encodes the same rules we feed to the LLM, in case it can't be called.
    """
    feed = snapshot.get("feed_flow")
    available = set(registry.keys())
    if feed is not None and feed < 47000 and "reduced_rate" in available:
        return "reduced_rate", f"启发式: feed_flow={feed:.0f} < 47000 → reduced_rate"
    if "stable" in available:
        return "stable", f"启发式: feed_flow={feed if feed is None else f'{feed:.0f}'} ≥ 47000 → stable"
    # last-resort: just take the first available phase
    fallback = next(iter(available))
    return fallback, f"启发式: 默认选择第一个可用工况 '{fallback}'"


def classify_phase(state: AgentState) -> AgentState:
    """Decide which phase model to use."""
    registry = _registry()
    available = list(registry.keys())
    state["available_phases"] = available
    state["phase_summary"] = summarize_registry(registry)

    if not available:
        state["error"] = (
            "No trained phase models found under "
            f"{config.MODELS_DIR}. Train them first via DEG_Prediction."
        )
        return state

    # Trust an explicit caller hint (helps in unit tests / scripted flows).
    hint = state.get("phase_hint")
    if hint and hint in registry:
        state["selected_phase"] = hint
        state["phase_reasoning"] = f"Used caller-provided phase_hint='{hint}'."
        _log(state, f"[classify_phase] hint accepted: {hint}")
        return state

    snapshot = process_summary(state.get("feature_row", {}))

    # Offline mode: skip the LLM entirely (useful when network/proxy blocked).
    if not state.get("use_llm", True):
        phase, reason = _heuristic_phase(snapshot, registry)
        state["selected_phase"] = phase
        state["phase_reasoning"] = reason
        _log(state, f"[classify_phase] offline → {phase}: {reason}")
        return state

    sys_prompt = f"""你是一名 PET 聚酯装置的工艺工程师，正在为 ZCP14 装置的 DEG 软测量模型做路由。
你需要根据当前的工艺读数和用户描述，从下面的工况里选 **一个** 最合适的模型。

{state['phase_summary']}

工况判定经验规则：
- stable：装置在稳定生产，进料流量 (feed_flow) 通常 ≥ 48000 kg/h，温压液位波动小。
- reduced_rate：装置在减产工况，进料流量明显偏低，反应器停留时间被拉长。

请只输出 JSON，键固定为 phase 与 reason，例如：
{{"phase": "stable", "reason": "进料流量 49000 接近正常稳产水平，温度压力波动小"}}
"""
    user_prompt = json.dumps(
        {
            "user_query": state.get("user_query", ""),
            "process_snapshot": snapshot,
        },
        ensure_ascii=False,
        indent=2,
    )

    try:
        llm = get_llm(temperature=0.0)
        resp = llm.invoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
        )
    except Exception as exc:
        phase, reason = _heuristic_phase(snapshot, registry)
        state["selected_phase"] = phase
        state["phase_reasoning"] = f"LLM 不可用 ({exc}); {reason}"
        _log(state, f"[classify_phase] LLM error → heuristic: {exc}")
        return state

    content = (resp.content or "").strip()
    match = _VALID_JSON_RE.search(content)
    phase: Optional[str] = None
    reason = content
    if match:
        try:
            obj = json.loads(match.group(0))
            phase = str(obj.get("phase", "")).strip().lower()
            reason = obj.get("reason", reason)
        except json.JSONDecodeError:
            pass

    if phase not in registry:
        phase, reason_h = _heuristic_phase(snapshot, registry)
        reason = (
            f"LLM 输出无法解析为已知工况 (raw='{content[:80]}'); fallback {reason_h}"
        )

    state["selected_phase"] = phase
    state["phase_reasoning"] = reason
    _log(state, f"[classify_phase] phase={phase}  reason={reason}")
    return state


def predict_deg(state: AgentState) -> AgentState:
    if state.get("error"):
        return state

    registry = _registry()
    phase = state.get("selected_phase")
    if phase not in registry:
        state["error"] = f"No model registered for phase '{phase}'."
        _log(state, f"[predict_deg] {state['error']}")
        return state

    pm = registry[phase]
    feature_row = state.get("feature_row") or {}

    missing = [f for f in pm.feature_names if feature_row.get(f) is None]
    if missing:
        _log(state, f"[predict_deg] WARNING {len(missing)} features missing → filled as NaN")

    pred = pm.predict(feature_row)
    state["prediction"] = float(pred)
    state["model_type"] = pm.model_type
    state["metrics_test"] = pm.test_metrics
    _log(
        state,
        f"[predict_deg] phase={phase}  model={pm.model_type}  "
        f"pred_DEG_pct={pred:.4f}  (k={len(pm.feature_names)} features)",
    )
    return state


def _offline_explanation(pred: float, phase: str, model_type: str, metrics: dict) -> str:
    """Deterministic fallback when no LLM is available."""
    spec = 1.30
    tol = 0.05
    delta = pred - spec
    if abs(delta) <= tol:
        verdict = f"在规格 {spec:.2f}±{tol:.2f} 内"
    elif delta > 0:
        verdict = f"偏高，超出规格上限 {pred - spec - tol:+.3f}"
    else:
        verdict = f"偏低，低于规格下限 {pred - spec + tol:+.3f}"
    mape = metrics.get("mape_pct")
    mape_str = f"（模型测试 MAPE={mape:.2f}%）" if isinstance(mape, (int, float)) else ""
    return (
        f"使用 {phase} 工况的 {model_type} 模型预测 DEG={pred:.4f}%，{verdict}。"
        f"{mape_str} 若结果接近规格边界，请重点关注进料流量、酯化温度和真空压力的趋势。"
    )


def explain_result(state: AgentState) -> AgentState:
    if state.get("error"):
        return state

    pred = state.get("prediction")
    phase = state.get("selected_phase")
    metrics = state.get("metrics_test", {}) or {}
    feature_row = state.get("feature_row") or {}
    model_type = state.get("model_type", "?")

    registry = _registry()
    pm = registry.get(phase) if phase else None
    top_feats = pm.feature_names[:6] if pm else []
    top_vals = {f: feature_row.get(f) for f in top_feats}

    if not state.get("use_llm", True):
        state["explanation"] = _offline_explanation(pred, phase, model_type, metrics)
        _log(state, "[explain_result] offline explanation")
        return state

    sys_prompt = """你是 PET 聚酯装置的工艺技术员，负责把 DEG 软测量模型的预测结果讲给操作员听。
请用 3-4 句简洁中文回答，包含：
1. 预测的 DEG (%) 值，并说明与规格 1.30±0.05 的差距；
2. 当前使用的工况模型 (stable / reduced_rate) 是哪个，为什么选它；
3. 如果预测值接近或超出规格上下限，提示一句关注哪类工艺参数。
不要罗列模型参数细节。"""
    user_prompt = json.dumps(
        {
            "selected_phase": phase,
            "phase_reasoning": state.get("phase_reasoning"),
            "predicted_DEG_pct": pred,
            "spec_target": 1.30,
            "spec_tolerance": 0.05,
            "model_test_metrics": {
                k: metrics.get(k)
                for k in ["rmse", "mae", "mape_pct"]
                if k in metrics
            },
            "top_features_used": top_vals,
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )

    try:
        llm = get_llm(temperature=0.2)
        resp = llm.invoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
        )
        state["explanation"] = (resp.content or "").strip()
        _log(state, "[explain_result] LLM explanation generated")
    except Exception as exc:
        state["explanation"] = _offline_explanation(pred, phase, model_type, metrics) + \
            f"\n(LLM 解释失败: {exc})"
        _log(state, f"[explain_result] LLM error → offline: {exc}")
    return state


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("classify_phase", classify_phase)
    g.add_node("predict_deg", predict_deg)
    g.add_node("explain_result", explain_result)
    g.set_entry_point("classify_phase")
    g.add_edge("classify_phase", "predict_deg")
    g.add_edge("predict_deg", "explain_result")
    g.add_edge("explain_result", END)
    return g.compile()


def run_agent(
    user_query: str,
    feature_row: dict,
    *,
    phase_hint: Optional[str] = None,
    use_llm: bool = True,
) -> dict:
    """Convenience helper: builds the graph and runs it on a single sample.

    Set `use_llm=False` to run a fully offline pipeline using heuristic phase
    routing and a templated explanation; the prediction path is identical.
    """
    if use_llm:
        config.assert_ready()
    graph = build_graph()
    initial: AgentState = {
        "user_query": user_query,
        "feature_row": feature_row,
        "phase_hint": phase_hint,
        "use_llm": use_llm,
        "trace": [],
    }
    return graph.invoke(initial)
