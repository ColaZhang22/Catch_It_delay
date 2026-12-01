# 第 2 轮自审：v2 → v3（去 AI 味）

目标：内容、数字、公式、表格一律不动，只改文字，让它读起来像 IoTJ 上人写的常规论文，而不是模型生成的稿子。

检查工具：`python3 style_check.py iterations/v2 --list`（只扫正文，已剔除公式、表格、引用和标签）。

## v2 的扫描结果

| 指标 | v2 |
|---|---|
| 斜体/粗体"结论式小标题"（`\emph{一句完整的结论.}`） | 13 |
| 设问句（章节标题和讨论里的问句） | 2 |
| "not X but Y" / "X, not Y" 对仗 | 2 |
| rather than | 6 |
| "is what" 强调句 | 4 |
| 强调词（exactly、precisely、essential…） | 7 |
| 评价性形容词（demanding、natural、gracefully…） | 8 |
| 拟人化（decides、lives on、takes over、suffices、belief…） | 9 |
| 口号式用词（does not fit、costs nothing、buy nothing、whatever…） | 9 |
| 正文冒号 | 36 |
| 分号 | 61 |

`exactly the object's pixel centroid`、`critical arrival rate` 这类是技术用语，不算问题。

## AI 味的具体表现

### 1. 用口号代替陈述
- 引言："The design follows one principle: *the robot decides how much to send from its own uncertainty, and everything that needs memory lives on the server, where memory costs no bandwidth.*"——整句斜体，像宣传语。
- "the camera does not fit"、"in a fast loop delay costs as much as error"、"compression costs nothing measurable"、"more bytes buy nothing"——都是短句收尾、制造节奏感，期刊论文不这么写。
- 结论最后一句把结论推广到"其他 IoT 控制回路"，是典型的空泛收尾。

### 2. 结论先行的斜体小标题
- 结果部分把发现写成 `\emph{A fixed one-patch budget is the only selector configuration that fails.}` 这样的小标题，后面再展开。延迟结果也是三个这样的小标题。
- 引言里"闭环与开环的三点不同"也用同样格式。
- IoTJ 论文的写法是正常段落，"As shown in Table X, …"，或者用 IEEE 的 `\subsubsection`（排出来是 "1) Input and Network:"）。

### 3. 设问和拟人
- 章节标题 "Is Downlink Feedback Needed?"、"Why an Entropy-Adaptive Budget Preserves Success"；讨论段以 "Why send pixels rather than a position?" 开头。
- "the absent class takes over"、"The absent class works as intended"、"The thumbnail alone suffices"、"the robot decides"、"the selector's belief"。

### 4. 对仗和强调句
- "what matters is not how many patches the object straddles but whether all of them arrive"
- "the loss is caused by information arriving late, not by perception"
- "the reduction is therefore not a saving on top of full-frame performance but the condition for approaching it at all"
- "which is precisely what the adaptive budget ensures"、"This shared meaning is what makes …"

### 5. 标点
- 冒号用来"揭晓答案"（"We study a demanding instance: …"），分号把三四个分句串成一句。人写的期刊论文多拆成短一点的完整句。

### 6. 不像期刊惯例的地方
- IEEE 期刊现在要求自称 "this article"，不是 "this paper"。
- 贡献列表每条前面加粗标题，读起来像幻灯片。IoTJ 常见写法是 "The main contributions of this article are summarized as follows." 然后每条以 "We propose / We prove / We evaluate" 开头。
- "we state this wherever it matters"、"a natural addition"、"a demanding benchmark" 这类自我评价的话删掉。

## v3 的改法

| 位置 | 改法 |
|---|---|
| 摘要 | 按 IoTJ 常规顺序重写：背景、问题、"In this article, we propose …"、方法、结果；去掉冒号揭晓和 "demanding" |
| 引言 | 删掉口号句和斜体原则；三点不同改成 First/Second/Third 段落；贡献列表去掉粗体标题；改用 "this article" |
| 相关工作 | 基本不动，只去掉 "natural"、"decides"，改两处长句 |
| 系统模型 | 去掉 "the regime this paper targets" 一类说法 |
| 方法 | `\emph{…}` 段首改成 `\subsubsection`；命题 2 的名字 "Entropy forces the budget" 改为 "Entropy lower bound"；删掉 "This shared meaning is what makes …" 和 "whatever the selector" |
| 实验设置 | 删 "we state this wherever it matters" |
| 结果 | 子节标题全部改成名词短语；斜体结论小标题全部改成正常段落；删掉 "costs nothing measurable"、"buy nothing"、"works as intended"、"takes over"、"suffices"、"precisely what" 等 |
| 讨论 | 设问段首改成 5 个 `\subsection`，标题为名词短语 |
| 结论 | 改成平实的总结，删掉"同样原理适用于其他 IoT 控制回路"的泛化句 |

## 不动的地方
- 所有数字、公式、表格、图、引用、标签。
- 命题和证明的数学内容。
- 第 1 轮列出的待补实验 A–F 仍然待定。
