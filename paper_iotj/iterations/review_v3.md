# 第 3 轮自审：v3 → v4（去 AI 味，第二遍）

v3 已经清掉了扫描器能抓到的句式。这一轮通读全文，找扫描器抓不到的问题，同时核对改写有没有改错事实。

## 扫描器抓不到的问题

| # | 问题 | 位置 | 处理 |
|---|---|---|---|
| 1 | 结论几乎逐句复述摘要（7 词以上的重复片段有十几处），这是生成稿的典型特征 | 08_conclusion | 重写结论：换一种说法概括方法，结果只保留和摘要不同角度的数字 |
| 2 | 同一句话在两节里原样出现："the mask can latch onto the fingers and shift the depth by 0.2–0.3 m"（方法和结果）、"they allocate bits according to perceptual quality over the whole frame"（引言和讨论）、"the logarithm of the number of patches that the object straddles"（方法和结果） | 04/06/07 | 后出现的地方改成回指前文（"as described in Section IV-D"），或者换一种说法 |
| 3 | 残留的"X，不是 Y"："The softmax is thus part of the localization itself and is not a saliency map computed afterward." | 04_method | 改成直接陈述：softmax 权重直接进入位置估计 |
| 4 | 段末加一句"点题"："…and the adaptive budget is designed to ensure this." | 06_results | 删掉 |
| 5 | 先下结论再给数字的主题句："Random selection fails even with a larger payload." | 06_results | 删掉主题句，直接给数字 |
| 6 | 口语化："there is no patch worth sending" | 01_introduction | 改为 "no patch needs to be sent" |

## 改写时引入的事实问题（已修正）

| # | 问题 | 处理 |
|---|---|---|
| 7 | v3 结论初稿写"one-patch budget 是唯一显著变差的配置（7.7 点）"。但 7.7 点是相对于本文方法的差距，相对于全图是 9.3 点（p = 0.003） | 结论改为"唯一显著差于全图传输的选择器配置（9.3 点）" |
| 8 | 结论初稿写"120 ms 时剩下的损失发生在盲区和接触段，预测无法消除"。但讨论部分明确说过：接触段的延迟附着可以在服务器端修好，而且数据只能说明位置误差集中在这两段，不能直接说明成功率损失也在这两段 | 改为只陈述有数据支持的部分：预测比同样延迟的真值多保留 18 点，剩余位置误差集中在释放后的盲区和接触段 |
| 9 | 摘要中"a fixed one-patch budget loses 7.7 points"紧跟在和全图的比较之后，容易被读成相对全图 | 改为"trails the proposed rule by 7.7 points" |
| 10 | 结论初稿说"阈值是覆盖率的下界"，漏了前提"在训练损失的最优点" | 补上前提 |
| 11 | v2 讨论里说服务器发送带时间戳的 3-D 估计可以"keep the robot independent of the downlink"，但这个方案本身就要用下行链路 | v3 已改为"两种做法可以减少对下行的依赖"：一种完全不需要下行，另一种能容忍下行延迟 |

## 核对结果

- 8 个表格、算法框完全没动。18 个公式里只有 `eq:target` 末尾的逗号改成了句号（因为句子在那里结束）。
- v2 正文里的数字在 v4 里都还在，只有一处有意删除："one patch is about 1.3 KB"，它出自已删除的"degrades gracefully"那句。
- 摘要 250 词；52 个标签、45 条引用全部对得上；`lint_tex.py` 通过。

## 扫描指标变化

| 指标 | v2 | v3 | v4 |
|---|---|---|---|
| 句式命中合计 | 60 | 5 | 5（均为技术用语） |
| 正文冒号 | 36 | 12 | 12 |
| 分号 | 61 | 11 | 11 |
| 平均句长（词） | 25.4 | 22.1 | 22.2 |
| 句长标准差 | 15.5 | 11.2 | 11.3 |
| 不超过 8 词的短句占比 | 13% | 8% | 8% |

剩下 5 处命中：significantly（3 处，都是统计显著性）、critical arrival rate、exactly the patches that contain object pixels。都是技术用语，保留。
