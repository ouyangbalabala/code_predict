---
name: deg-phase-identify
description: 识别一条 ZCP14 样本属于哪种工况(stable/reduced_rate/low_rate/...)并判定是否为新工况。当需要对某条样本单独确认工况、或对 tick 返回的 is_novel/novel 做复核时使用。
allowed-tools: Bash(.venv/bin/python -m deg_loop.cli:*), Read
---

# 工况识别

唯一职责：判断一条样本的运行工况，给出可执行结论。**不训练、不写样本库**。

## 步骤
1. 对样本 index 运行：
   ```bash
   .venv/bin/python -m deg_loop.cli identify --index <i>
   ```
2. 解析 JSON：`phase / confidence / is_novel / reason / signature / scores`。
3. 结合领域规则复核（主看 `signature.feed_flow`，经验区间：stable~50000、reduced_rate~44000、low_rate~39000）：
   - `is_novel=false` 且 confidence 合理 → 确认该 `phase`。
   - `is_novel=true` → **先别急着开新工况**：判断 feed_flow 是否只是落在两个已知工况之间的「过渡带」；
     若是过渡 → 归最近工况并标注「过渡」；若确实远离所有工况（如停车 feed≈0、开车爬升）→ 才建议开新工况。

## 输出
对每条样本：`index / phase(最终) / is_novel(最终) / confidence / 一句话理由`；
若建议开新工况，给出建议名（如 `startup` / `shutdown_prep`）和依据。
