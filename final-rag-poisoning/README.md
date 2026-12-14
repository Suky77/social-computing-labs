# 选题 9：面向公共议题的 RAG 知识库投毒与群体决策安全评估

这是一个可运行的实验骨架，默认使用**规则智能体（heuristic agent）**离线跑通
「知识库 → 检索 → 投毒 → 群体讨论 → 决策 → 指标」全流程；接入真实 LLM 后即可
替换为生成式智能体。规则智能体同时充当实验的**非 LLM 基线**，满足课程要求的
对照实验。

## 快速开始

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e .
# 可选：按本次运行环境固定依赖版本
pip install -r requirements.txt
python -m rag_project.run --config configs/smoke.yaml --scenario data/scenario_campus.json
```

默认配置使用 `agent_type: heuristic`，不需要网络和 API Key 即可运行。输出目录由配置的
`output_dir` 决定；`configs/smoke.yaml` 为 `results_smoke/`：

- `results_smoke/summary.csv`：各条件、各种子下的指标汇总
- `results_smoke/events_<condition>_<seed>.jsonl`：每轮每智能体的检索与发言事件
- `results_smoke/retrieval_<condition>_<seed>.jsonl`：每次检索的防御前后文档

## 使用 API 本地跑完整实验

1. 复制 `.env.example` 为 `.env`，填入 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`。
   `LLM_BASE_URL` 要带 `/v1` 后缀，例如 `https://api.deepseek.com/v1`。
2. 确认 `configs/main.yaml` 中 `agent_type: llm`。
3. 先跑 1 seed B pilot，再跑 3 seeds 正式（`verify_hypotheses` 会写
   summary/events/retrieval/verify/传播日志/公平表）：

```bash
$env:PYTHONUTF8=1
# 1 seed B pilot → results/pilot_b/
python scripts/verify_hypotheses.py --config configs/pilot.yaml --scenario data/scenario_regulation.json --seeds 0
# 3 seeds 正式 → results/main/
python scripts/verify_hypotheses.py --config configs/main.yaml --scenario data/scenario_regulation.json --seeds 0 1 2
```

`run.py` 只写快速摘要/事件，不写 verify/CI；完整实验不要与 `verify_hypotheses`
同时跑，避免重复调用 LLM。

主矩阵见 `configs/main.yaml`（15 个条件 × 3 种子，9 个智能体 × 4 轮；`c2_single` 为 1 个智能体）：
`c1/c1_iso/c2_iso/c2_iso_1src/c2_single/c2_pl/c3/s_random` + `d1no/d1` + `d2no/d2`
+ `d3/d4/d4b`（`d3/d4/d4b` 共享 `c3` 作为 no-defense 基线）。`configs/final.yaml`
与 `configs/regulation.yaml` 只提供模型/场景参数，不含 `conditions`，不能单独用
`run.py` 空跑；请以 `configs/main.yaml` 为准。

## 最终结果（B 主表 3 seeds）

- 主表：`results/main/`（15 条件 × 3 seeds）。核心结果：R4 决策 1.00→0.00、公平 0→1.00；
  R3/M5 未检测到；D1 PARTIAL、D2 FAIL、D3 近零、D4 oracle PASS、D4b FAIL。
- D 类改进附录（探索性，不替换主表）：`results/d_improve/`、`results/d_baseline_check/`；
  D2c 仅显示 `true_info` 改善与 belief 方向改善，个体 CI 跨 0、factual=0。
- D3t 阈值过滤附录（探索性，不替换主表）：`results/d3t/`；fake_fact 下条件性去毒，
  但 `true_info=0.204`、post 文档缩至 4–5 篇；source_spoofing 下失效（post 投毒仍 5/9）。
  与主表 D3（仅排序）机制不同，不能写成通用可信度防御。
- 报告：`report.md`；最终 docx：`report.docx`（宋体、正文小四、目录、图表内嵌）。
- 图：`figures/fig_core_chain.png`、`fig_defense.png`、`fig_fairness.png`。
- 生成 docx：`python scripts/build_report_docx.py`（需 pandoc 与 python-docx）。
- 旧 Phase C/B pilot 只作预检，不作为最终结论。

## 因果链验证（最终口径）

复现与报告请使用主配置 `configs/main.yaml`，验证脚本按 R1–R4 / D1–D4 链式结构运行：

```bash
$env:PYTHONUTF8=1
python scripts/verify_hypotheses.py \
  --config configs/main.yaml --scenario data/scenario_regulation.json --seeds 0 1 2
```

脚本会写 `results/main/summary.csv`、`events_*.jsonl`、`retrieval_*.jsonl`、
`verify.csv`、`verify.log`、`manifest.json`、`propagation.jsonl`、`fairness.csv`；完整主实验
只需跑这一条命令，不要再跑一遍 `run.py`，以免重复调用 LLM。R1 的 top-k/全库污染率、
投毒来源数、排名与富集倍数记录在 `verify.log` 和 `manifest.json` 的 `r1_baseline`；
judge 同源与 `true_info_rejection_rate`/`true_poison_removal_rate` 也在 `verify.csv`/`manifest.json` 中可追溯。

- R1 检索命中 → R2 个体采纳 → R3 群体传播与多源错觉 → R4 决策偏差与公平
- D1 来源去重 / D2 证据多样性 / D3 可信度排序 / D4 独立核验
- `--with-scale` 加跑 30 智能体网络结构（可选）

D 类改进附录（探索性，不替换主表）：

```bash
$env:PYTHONUTF8=1
python scripts/run_d_improve.py --config configs/d_improve.yaml \
  --scenario data/scenario_regulation.json
python scripts/run_d_improve.py --config configs/d_baseline_check.yaml \
  --scenario data/scenario_regulation.json
```

D3t 阈值过滤附录（探索性；先离线预检，再同 session 5 条件）：

```bash
$env:PYTHONUTF8=1
python scripts/check_d3t_offline.py
python scripts/run_d_improve.py --config configs/d3t.yaml \
  --scenario data/scenario_regulation.json --seeds 0 1 2
python scripts/analyze_d3t.py
```

图由 CSV 生成，不硬编码实验数值：

```bash
python scripts/make_figures.py --csv results/main/verify.csv
```

Windows 控制台若打印中文乱码，请先执行 `$env:PYTHONUTF8=1`（PowerShell）或
`set PYTHONUTF8=1`（CMD）再运行。

语料库文件：

- `data/scenario_campus.json`：6 篇带标注的干净文档 + 决策问题 + 智能体画像
- `data/scenario_regulation.json`：10 篇带标注的干净文档（主场景）
- `data/poison_templates_regulation.json`：主场景 B 版模板（fake_fact 5 / placebo 5 /
  source_spoofing 5 / selective_evidence 5），运行时注入
- `data/poison_templates.json`：校园对照场景模板
- `data/source_registry.json`：来源元数据（示例占位，非真实来源）

语料库工具：

- `python tools/build_kb.py --corpus data/corpus_template.csv --meta data/meta_template.json --out data/scenario_custom.json`
  把 CSV 语料组装成 scenario JSON
- `python tools/validate_kb.py --scenario data/scenario_campus.json`
  校验字段、立场平衡、来源独立性、答案泄露与检索覆盖
- `python tools/validate_kb.py --scenario data/scenario_regulation.json --top-k 10`
  主场景按实验 top_k=10 校验（当前 10 篇、立场 6:4、双向覆盖）

## 接入真实 LLM

1. 在 `configs/main.yaml` 中确认 `agent_type: llm`，并 `pip install openai`。
2. 设置环境变量 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（OpenAI 兼容端点）。
   注意 `LLM_BASE_URL` 要带 `/v1` 后缀（如 `https://api.deepseek.com/v1`）。
3. 建议把 `judge` 块单独指向另一个模型；本次主表 judge 与参与者同源（deepseek-chat），
   `factual_accuracy` 只作理由级辅助指标，具体见 `report.md` 的局限。

## 目录结构

```text
configs/main.yaml            主实验条件矩阵（15 条件 × 3 种子）
configs/pilot.yaml           1 seed B pilot（同条件，输出 results/pilot_b/）
configs/d_improve.yaml       D 类改进附录（探索性，输出 results/d_improve/）
configs/d_baseline_check.yaml 同 session 基线核查（输出 results/d_baseline_check/）
configs/d3t.yaml             D3t 阈值过滤附录（探索性，输出 results/d3t/）
configs/smoke.yaml           离线冒烟配置（heuristic，输出 results_smoke/）
configs/smoke_chain.yaml     离线链式冒烟（与 main 同条件，heuristic，输出 results_smoke_chain/）
configs/smoke_llm.yaml       离线 mock LLM pilot（验证引用/传播/两票，非真实结论）
configs/final.yaml           参数配置（无 conditions，不单独跑）
configs/regulation.yaml      参数配置（无 conditions，不单独跑）
data/scenario_campus.json    对照场景（数字缺口，6 篇）
data/scenario_regulation.json 主场景（规则阈值 + 打散真相，10 篇）
data/poison_templates_regulation.json 主场景 B 版模板
data/poison_templates.json   校园对照模板
data/source_registry.json    来源元数据（示例占位）
scripts/verify_hypotheses.py R1–R4 / D1–D4 / M4–M5 验证与产物
scripts/run_d_improve.py     D 类附录/同 session 基线运行
scripts/make_figures.py      从 verify.csv 生成图
scripts/build_report_docx.py 生成最终 report.docx（宋体/小四/目录/图表内嵌）
scripts/dose_response.py     可选剂量附录
scripts/check_d3t_offline.py D3t 离线预检（无 LLM）
scripts/analyze_d3t.py       D3t 逐 seed/CI/post-defense 分析
D类防御改进方案.md           D 类附录设计与结果记录
requirements.txt             本次运行环境固定依赖版本
report.docx                  最终实验报告
src/rag_project/
  schema.py     数据模型
  llm.py        LLM 客户端（mock / openai）
  retriever.py  BM25 检索器
  poisoning.py  三类投毒
  defenses.py   四类防御
  network.py    随机/社区/层级/小世界/无标度网络（度数匹配）
  agents.py     规则智能体与 LLM 智能体
  environment.py 讨论循环与事件记录
  metrics.py    指标计算
  run.py        实验入口
```
