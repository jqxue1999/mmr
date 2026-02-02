# Motivation Analysis: Multi-turn Model Routing (MMR)

## Experiment Setup

- **Dataset**: WildChat-1M 中筛选的 2000 个英文多轮对话，共 9130 个 user turn
- **Weak Model**: Qwen3-0.6B（参数量小、推理成本低）
- **Strong Model**: Qwen3-30B-A3B-Instruct-2507（参数量大、质量高）
- **Judge Model**: Qwen3-Next-80B-A3B-Instruct（更大的模型作为裁判）
- **评估方式**:
  - **Pairwise**：将 weak 和 strong 的 response 随机分配为 A/B，让 judge 同时比较并打分（1-10），输出 winner + 双方分数
  - **Individual**：分别独立评估 weak 和 strong 的 response 质量（1-10）
- **Difficulty Indicator** = strong_score − weak_score。正值越大说明该 turn 越"难"，weak model 无法胜任

---

## Figure 1: Per-Turn Difficulty Distribution

![fig1](fig1_difficulty_distribution.png)

**核心发现：不同 turn 的难度差异巨大，不是所有 turn 都需要 strong model。**

- **(a) Pairwise 模式**：score difference 分布在 -10 到 +10 之间，均值 4.78。大部分 turn 集中在 3-8 之间，说明 strong model 在大多数 turn 上确实更好，但**程度差异很大**。部分 turn 差距仅 1-2 分（weak 几乎够用），部分 turn 差距达 8-9 分（weak 完全不行）。
- **(b) Individual 模式**：趋势一致，均值 4.27。strong 平均得分 9.19，weak 平均得分 4.93。注意有约 12.3% 的 turn weak 得分 ≥ strong（score_diff ≤ 0），说明对于简单 query，0.6B 小模型的回答质量也可以接受。

**Implication**: 如果能预测哪些 turn 是"简单"的，就可以用 weak model 处理，仅在"困难" turn 上调用 strong model，从而降低推理成本。

---

## Figure 2: Within-Conversation Difficulty Variation

![fig2](fig2_within_conv_variation.png)

**核心发现：同一对话内部，不同 turn 的难度差异显著。**

- **(a) Difficulty Range 分布**：57.9% 的对话内部 difficulty range > 2 分，15.9% 的对话 range > 5 分，平均 range 为 3.56。这说明一个对话中既有简单的 turn 也有困难的 turn，**用同一个模型处理所有 turn 并不经济**。
- **(b) Turn 数量 vs Difficulty Range**：对话轮数越多，difficulty range 越大（trend slope = 0.36）。长对话中 difficulty 变化更剧烈，routing 带来的收益也越大。

**Implication**: Multi-turn conversation 天然存在难度波动。静态地为整个对话选择一个模型（要么全用 strong，要么全用 weak）是 suboptimal 的，per-turn routing 可以在质量和成本之间取得更好的平衡。

---

## Figure 3: Example Conversations

![fig3](fig3_example_conversations.png)

**核心发现：具体案例展示了同一对话中 difficulty 的剧烈波动。**

每个子图展示一个对话中各 turn 的 difficulty indicator（strong_score − weak_score）随 turn index 的变化：

- **绿色标注 "weak ok"**：difficulty ≤ 0，表示 weak model 的回答和 strong 差不多甚至更好，此时完全可以用便宜的 weak model
- **红色标注 "need strong"**：difficulty ≥ 4，表示 strong model 明显更好，此时必须调用 strong model

从这些具体对话可以看出：
- 有的 turn difficulty 从接近 0 突然跳到 7-8（用户突然问了个复杂问题）
- 有的 turn difficulty 从高位回落到 0 甚至负数（用户回到了简单问题）
- **同一个用户在同一个对话中，提问的复杂度是不稳定的**

**Implication**: 这种 turn-level 的 difficulty 变化进一步验证了 per-turn routing 的必要性。

---

## Figure 4: Routing Potential

![fig4](fig4_routing_potential.png)

- **(a) Pairwise Winner 统计**：strong model 在 96.4% 的 turn 上获胜。这一方面说明 30B 模型确实明显优于 0.6B，另一方面也意味着如果能找到一个比 0.6B 稍强但比 30B 便宜得多的中间模型，routing 的空间会更大。
- **(b) 各 turn 位置的平均 difficulty**：不同位置的 turn 平均 difficulty 接近（约 4.5-5.2），没有明显的 "对话越深难度越大" 或 "首轮最难" 的趋势。difficulty 的变化更多取决于具体 query 内容，而非 turn 位置——这进一步说明基于 turn position 的静态策略无效，需要动态 routing。

---

## Summary Statistics

| Metric | Pairwise | Individual |
|--------|----------|------------|
| 评估 turn 数 | 9,130 | 9,130 |
| Strong 平均分 | — | 9.19 ± 1.68 |
| Weak 平均分 | — | 4.93 ± 2.71 |
| 平均 score diff | 4.78 ± 2.39 | 4.27 ± 2.86 |
| Strong 胜率 | 96.4% | — |
| Weak 胜率 | 2.0% | — |
| 对话内 difficulty range > 2 | 57.9% | 65.9% |
| 对话内 difficulty range > 5 | 15.9% | 39.3% |

## Key Takeaways

1. **Difficulty 不是常数**：同一对话内不同 turn 的 difficulty 差异大（平均 range 3.56），57.9% 的对话 range 超过 2 分
2. **不是每个 turn 都需要 strong model**：虽然 strong 整体胜率高（96.4%），但 difficulty 分布很广（std=2.39），很多 turn 两者差距很小
3. **Turn position 无法预测 difficulty**：各位置平均 difficulty 接近，说明简单的基于位置的 routing 策略行不通，需要基于 query 内容的动态 routing
4. **长对话 routing 收益更大**：turn 数越多，difficulty 变化越大（slope=0.36），routing 节省成本的潜力越高
