"""Demonstrate the deviation / drift decision branches (image1 §5.3).

Real ZCP14 data is well-behaved (residuals stay within spec), so the closed
loop normally only reports `normal`. This script feeds *synthetic* scenarios to
`deg_loop.drift.assess` to show how each abnormal case is classified and which
action the deviation-handler would take.

    python demo_deviation.py
"""

from __future__ import annotations

from deg_loop import config, drift

HIST_RMSE = 0.016   # pretend the phase's historical CV RMSE is 0.016


def show(title, prediction, actual, identify, recent):
    res = drift.assess(
        "stable", prediction, actual, identify,
        recent_override=recent, hist_rmse_override=HIST_RMSE,
    )
    print(f"\n■ {title}")
    print(f"   预测={prediction:.3f} 实际={actual:.3f} 残差={actual-prediction:+.3f}")
    print(f"   近窗绝对残差={['%.3f' % r for r in recent]}")
    print(f"   → 分类={res['classification']}  动作={res['action']}")
    print(f"     理由: {res['reason']}")


def main():
    warn = config.DRIFT["abs_residual_warn"]
    print(f"告警阈值 |残差| > {warn:.3f};  历史 CV RMSE = {HIST_RMSE}")
    normal_id = {"is_novel": False, "reason": "feed_flow 落在 stable 区间"}
    novel_id = {"is_novel": True,
                "reason": "feed_flow=20000 距所有已知工况都很远, 疑似新工况"}

    # 1) normal: residual within band
    show("正常: 残差在带内", 1.305, 1.320, normal_id, recent=[0.01, 0.02, 0.015])

    # 2) outlier: one large residual, phase still fits, not consecutive
    show("离群点: 单条偏差大但工况匹配、非连续", 1.30, 1.45, normal_id,
         recent=[0.01, 0.02, 0.015])

    # 3) model_drift via rolling error >> historical
    show("模型漂移: 滚动误差远超历史", 1.30, 1.40, normal_id,
         recent=[0.08, 0.09, 0.11, 0.10])

    # 4) model_drift via consecutive large residuals
    show("模型漂移: 连续多条超限", 1.30, 1.42, normal_id,
         recent=[0.12, 0.13, 0.11])

    # 5) novel: large residual + signature outside all known envelopes
    show("新工况: 偏差大且工艺签名离群", 1.30, 1.55, novel_id,
         recent=[0.02, 0.03])

    print("\n动作映射:")
    print("  log_only        -> 仅记录, 继续")
    print("  flag_watch      -> 标记观察, 不动模型 (疑似单点化验异常)")
    print("  retrain_phase   -> 触发该工况重训, 版本+1, 灰度上线")
    print("  open_new_phase  -> 开新工况标签, 收集样本到阈值再训练")


if __name__ == "__main__":
    main()
