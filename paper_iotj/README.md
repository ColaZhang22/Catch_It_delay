# IoTJ 投稿稿件：Entropy-Adaptive Patch Uplink for Edge–Cloud Robotic Catching

目标期刊：IEEE Internet of Things Journal（常规论文，IEEEtran journal 双栏）。

## 文件

| 路径 | 内容 |
|---|---|
| `main.tex` | 导言区、标题、摘要、关键词，`\input` 各节 |
| `sections/01_introduction.tex` … `08_conclusion.tex` | 正文，每节一个文件 |
| `refs.bib` | 45 条参考文献。有 DOI 的条目已在 2026-11-12 用 Crossref 核对；标 `no DOI` 的 4 条需在投稿前对照会议论文集再查一次 |
| `figures/make_figures.py` | 生成全部 7 张图（PDF + PNG），只读 `outputs/pipeline_eval/` 下已有的评估结果，不重跑实验。图 7（带宽）读 `capacity_stats.json`，需先运行 `tools/capacity_stats.py` |
| `lint_tex.py` | 没有 TeX 时用的静态检查：括号、环境配对、引用、标签、图片、摘要字数 |
| `style_check.py` | 统计正文里的 AI 腔句式（结论式斜体小标题、设问、"not X but Y"、拟人、口号词、冒号和分号），加 `--list` 列出每处位置 |
| `iterations/` | 每一版的快照 `v1/`–`v5/` 和审稿意见 `review_v1.md`–`review_v4.md` |
| `../tools/capacity_stats.py` | 带宽实验与重复实验的统计：把同一计算的多次运行合并（重复运行、调度相同的带宽点），配对 bootstrap 区间和符号翻转检验，写 `outputs/pipeline_eval/capacity_stats.json`，并打印表 VII 的 LaTeX 行 |
| `../tools/test_link_equiv.py` | 离线检查：带宽链路模型在每帧都晚 1 步时，驱动 EKF 的方式与固定 1 步延迟完全相同 |
| `slides/build_pipeline_deck.py` | 生成 `slides/pipeline_walkthrough.pptx`（20 页中文讲解，16:9）：用图 5 的回合（seed 100002）逐步展示端侧 → 链路 → 云端每一步的输入和输出。只读已有评估结果，页面上的数字都由脚本从数据文件读出；配图写到 `slides/assets/`。需要 `pip install python-pptx` |

## 编译

本机目前没有 TeX 发行版。任选一种：

```bash
sudo apt install texlive-latex-extra texlive-publishers texlive-science latexmk
cd paper_iotj && latexmk -pdf main.tex
```

或者把 `main.tex`、`sections/`、`refs.bib`、`figures/*.pdf` 上传到 Overleaf。

用到的宏包都是 TeX Live 标准包：cite、amsmath、amssymb、graphicx、booktabs、multirow、url、adjustbox、algorithm、algpseudocode。

重新生成图片：

```bash
~/miniconda3/envs/dcmm/bin/python tools/capacity_stats.py
SAFE_MEM=3G tools/safe_run.sh ~/miniconda3/envs/dcmm/bin/python paper_iotj/figures/make_figures.py
python3 paper_iotj/lint_tex.py
python3 paper_iotj/style_check.py --list
```

## 迭代记录

| 版本 | 内容 |
|---|---|
| v1 | 完整初稿：8 节、8 张表、6 张图、1 个算法、2 个命题和 1 个推论（均有证明） |
| v2 | 按 `iterations/review_v1.md` 修改：摘要压到 250 词以内；修正实验协议与局限性之间的矛盾；统一 6 处符号冲突；改正与 Im et al. 的区别第 (iv) 条；宽表加防溢出；新增 Algorithm 1、τ 的选取理由、链路容量分析 |
| v3 | 按 `iterations/review_v2.md` 去 AI 味：删掉口号句、结论式斜体小标题、设问标题、拟人和"not X but Y"对仗；方法部分改用 IEEE 的 `\subsubsection`；讨论改成 5 个小节；自称改为 "this article"。数字、公式、表格不变 |
| v4 | 按 `iterations/review_v3.md` 第二遍：结论不再复述摘要；跨节重复的原句改为回指；修正改写中引入的 4 处表述不准（7.7 点与 9.3 点的比较基准、结论中缺少的前提等） |
| v5 | 按 `iterations/review_v4.md`：延迟改为由传输量决定（链路模型 d = ⌈8B/(CΔ)⌉，链路忙时跳帧），新增 VI-I 带宽实验（表 VII、图 7）作为最后一个实验，新增 K_max(C)；结果节重新排序；补跑重复实验，改正“K=1 比本文低 7.7 点显著”和“可逐位复现”两处结论；摘要、引言、结论同步更新 |

## 数字来源

正文所有实验数字都来自 `PIPELINE_RESULTS.md`、`outputs/pipeline_eval/summary*.csv`、`configs/*.json` 和 `capacity_stats.json`（带宽实验与重复实验，见 `run_link.sh`、`run_rep.sh`）。表 I 的串行化时间是解析计算，不是仿真结果；正文已注明。
