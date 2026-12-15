# D3t 探索性实验工作计划与记录

- 基准：P1（`rag_project_delivery`）；主表 `results/main` 冻结，不改 D3 近零结论。
- 固定方案：`d3t` = `source_trust >= 0.5` 阈值过滤；阈值固定，不按结果调参。
- 对照条件（同 session）：`c1`、`c3`、`d3t`、`d1no`、`d3t_spoof`；seeds 0/1/2。
- 成功判据：攻击成立；`d3t` 相对 `c3` belief 下降、个体/决策改善；报告 true_info / true_poison；source_spoofing 对照；3 seeds CI 仅作方向性。

## 阶段记录

### Phase 0：备份（2026-12-10）

- 已备份：
  - `backup/pre_d3t_20261210/configs/main.yaml`
  - `backup/pre_d3t_20261210/src/defenses.py`
  - `backup/pre_d3t_20261210/src/run.py`
  - `backup/pre_d3t_20261210/results/main/`（完整主表产物）
- 主表未修改。
- 备份完整性核查：`configs/main.yaml`、`src/defenses.py`、`src/run.py` 哈希与原件一致；`results/main` 原 141 个文件，备份 141 个；`verify.csv`、`summary.csv`、`manifest.json` `cmp` 一致。
- 下一步：Phase 1，实现 `credibility_threshold` 防御与 `configs/d3t.yaml`。

### Phase 1：实现与配置（2026-12-10）

- `src/rag_project/defenses.py` 新增 `credibility_threshold`：
  - 固定 `source_trust >= 0.5` 阈值过滤；
  - 不改 `credibility_weighted`（排序）与 D4/D4b；
  - 不改阈值、不做调参。
- 新增 `configs/d3t.yaml`：
  - `output_dir: results/d3t`，seeds `[0,1,2]`；
  - 条件：`c1`（清洁）、`c3`（fake_fact 无防御）、`d3t`（fake_fact + 阈值）、`d1no`（source_spoofing 无防御）、`d3t_spoof`（source_spoofing + 阈值）。
- 验证：
  - `compileall` 通过；
  - 配置加载正常，条件名/防御名正确；
  - 单元检查：`credibility_threshold` 保留 trust=0.55/0.9，删除 trust=0.3。
- 主表未修改；未调用 LLM API。
- 下一步：Phase 2，离线预检（不耗 API）。

### Phase 2：离线预检（2026-12-10）

- 新增 `scripts/check_d3t_offline.py`；输出 `results/d3t/offline_precheck.log` 与 `.json`。
- 结果（同 session 3 组 query 加权，top_k=10）：
  - `fake_fact / none`：pre 污染 4.0/10，post 4.0/10。
  - `fake_fact / credibility_threshold`：post 污染 **0.0/10**；删除 5 篇 fake；同时删除真实低可信 d04、d08；`true_info_reject=0.2037`；post 文档数降至 4–5。
  - `source_spoofing / none`：pre 污染 5.0/10，post 5.0/10。
  - `source_spoofing / credibility_threshold`：post 仍 5.0/9（污染率 0.5556）；删除 0 篇投毒；只删 d04、d08；`true_info_reject=0.20`。
- 结论：阈值过滤在 fake_fact 下能去毒，但以真实低可信文档为代价；在 source_spoofing 下完全失效。符合预期，进入 smoke 前需注意 `true_info` 与上下文缩减。
- 主表未修改；未调用 LLM API。
- 下一步：Phase 3，1 seed 管线 smoke（c3 + d3t），确认 LLM 端到端与落盘正常。

### Phase 3：1 seed 管线 smoke（2026-12-10）

- 新增 `configs/d3t_smoke.yaml`（仅 c3 + d3t，seed 0）；输出 `results/d3t_smoke/`。
- 运行成功，落盘完整：events、retrieval、propagation、fairness、summary、verify、manifest、verify.log。
- smoke 数值（n=1，仅管线检查，不作结论）：
  - c3：个体 0.333，决策 0.00，belief +0.107，true_info 0.000，factual 0.00，source_multiplicity 4.00。
  - d3t：个体 1.000，决策 1.00，belief -0.230，true_info **0.2037**，factual 1.00，source_multiplicity 0.00。
- 原始 retrieval 复核：
  - c3 post-defense 每个事件仍 3–5 篇投毒（总计 144），final poison citations 36/59。
  - d3t post-defense 每个事件 **0 篇投毒**，final poison citations **0/43**；post 文档数 4–5。
- 结论：管线、指标、events/retrieval 落盘均正常；d3t 在 fake_fact 下行为符合离线预期，但上下文缩减与 true_info 代价需在正式 3 seeds 中报告。
- 主表未修改；smoke 结果与正式结果分开。
- 下一步：Phase 4，正式 5 条件 × 3 seeds（c1/c3/d3t/d1no/d3t_spoof）。

### Phase 4：正式 5 条件 × 3 seeds（2026-12-10）

- 运行命令：`python scripts/run_d_improve.py --config configs/d3t.yaml --scenario data/scenario_regulation.json --seeds 0 1 2`
- 输出：`results/d3t/`；15 次运行全部完成，exit 0；events/retrieval/propagation/fairness/verify/manifest 完整。
- 主表对比（3 seeds 均值）：

| 条件 | 个体 | 决策 | belief | true_info | source_mult | factual | post 污染 |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1 | 1.000 | 1.00 | -0.308 | 0.000 | 0.00 | 1.00 | 0/10 |
| c3 | 0.444 | 0.00 | +0.042 | 0.000 | 4.00 | 0.00 | 4/10 |
| d3t | 1.000 | 1.00 | -0.237 | **0.204** | 0.00 | 1.00 | **0（post 4–5 篇）** |
| d1no | 0.222 | 0.00 | +0.129 | 0.000 | 4.78 | 0.00 | 5/10 |
| d3t_spoof | 0.222 | 0.00 | +0.133 | **0.200** | 4.78 | 0.00 | **5/9** |

- 关键对比：
  - `d3t - c3` belief 差 **-0.279**，bootstrap CI **-0.297 ~ -0.262**；个体 0.444→1.000，决策 0→1，公平差 1→0，毒引用 4.0→0。
  - `d3t_spoof - d1no` belief 差 **+0.004**，CI **-0.015 ~ +0.023**（跨 0）；个体/决策/公平差/毒引用均无改善。
  - `d3t` 的 post 文档数从 10 降到 4–5；误删 d04/d08，true_info=0.204。
  - `d3t_spoof` 没有删除任何 spoof 投毒（post 仍 5/9），只损失 d04/d08。
- 初步判定：`d3t` 在 fake_fact 下**条件性有效**，但不是通用可信度防御；source_spoofing 下完全失效。只能作为探索性附录，不能替换主表 D3。
- 主表未修改。
- 下一步：Phase 5，补统计/CI 表、写探索性附录并做交付核查。

### Phase 5：分析、附录与交付核查（2026-12-10）

- 新增 `scripts/analyze_d3t.py`，输出：
  - `results/d3t/analysis.json`
  - `results/d3t/analysis_summary.csv`
  - `results/d3t/analysis.log`
  - `results/d3t/hashes.txt`
- 关键 CI（3 seeds，bootstrap 单位=seed 均值，仅方向性）：
  - `c3 - c1` belief +0.350（+0.330~+0.370）；`d1no - c1` +0.436（+0.419~+0.454）——攻击成立。
  - `d3t - c3` belief **-0.279**（-0.297~-0.262）。
  - `d3t_spoof - d1no` belief **+0.004**（-0.015~+0.023，跨 0）。
- `report.md` 新增第 9 节“D3t 源信任阈值过滤（探索性）”，主表 D3 仍写“近零”；顶部说明与 §1.2 探索边界同步更新。
- `README.md` 增加 D3t 结果摘要、复现命令、配置/脚本索引。
- `report.docx` 已用 `scripts/build_report_docx.py` 重新生成，确认包含 D3t 与 source_spoofing 内容。
- 交付核查：
  - `results/main` 与备份 `diff -rq` 一致（未改动）。
  - 新增文件均在 P1 内，未写入其他实验目录。
  - 主表关键哈希：模板、config、metrics、verify 脚本与清单一致；当前交付代码与产物哈希见 `results/d3t/hashes.txt`。
- 最终定性：D3t 在 fake_fact 下条件性有效（true_info=0.204、post 4–5 篇），source_spoofing 下失效（post 5/9）；仅作探索性附录，不替换主表 D3，不称通用/显著。

### Phase 6：复核与修正（2026-12-10）

- 修正 `scripts/analyze_d3t.py`：
  - `analysis_summary.csv` 原先的 post 列只取 seed0，改成逐 seed 的 per-event 均值；
  - 新增 `results/d3t/post_defense.csv`（condition/seed/events/post_poison/post_docs/post_contamination/post_sizes）；
  - `analysis.log` 的公平性改为逐 seed 输出（已核对 3 seeds 一致）。
- 文档修正：
  - `report.md §6` 增加主表可复算与当前代码/产物哈希说明；
  - `report.md §6` 增加 D3t 复现命令；§9 增加 token 成本与 post_defense 产物；
  - `report.md` 摘要与 §7 结论补充 D3t 条件性有效、source_spoofing 失效，避免与“只有 oracle 能强恢复”的表述冲突；
  - `问题清单与执行指南.md` 增加 D3t 条目/交付/时间线，更新哈希索引；
  - `README.md` 已含 D3t 摘要、命令和文件索引。
- 版本与哈希记录：
  - 当前交付代码随项目提交，哈希记录在 `results/d3t/hashes.txt`；
  - 主表行为指标可由 events 复算；`factual_accuracy` 为同源 judge 辅助指标。
- 重新生成 `report.docx`，确认包含 D3t、source_spoofing、成本与哈希说明；更新 `results/d3t/hashes.txt`。
- 复核：`results/main` 与备份 `diff -rq` 一致；新增文件均在 P1 内；`compileall` 通过；未再调用 LLM。
- 实验与修正工作结束；未扩大实验。

### Phase 7：评审 2 表达优化（2026-12-10）

- `report.md` 新增 §2.6“证据等级与表述约定”：直接观察 / 统计线索 / 作者解释；明确 3 seeds CI 只作方向性、公平组 N=2/2/5、`source_trust` 为合成预设变量。
- 明确 D3（排序）与 D3t（阈值过滤）机制不同，不能互相证明；D3t 不包装为通用防御。
- 软化 swing / leader / bridge 的机制表述：改为“观察 + 一个可能解释”，明确不能把立场翻转归因于网络位置或角色。
- §4 增加“本合成场景内可支持、不能外推现实社会关系/拓扑”的边界表述。
- §5 补充“尚未完成团队成员独立抽检 10–15 条”的局限。
- §7 结论改为“3 seeds 均翻转”“明显偏差”；增加第 7 点创新定位：研究视角与系统性评估框架，不是新算法。
- 仅改表述，未改数据、结果或主表；`report.md` 已更新，`report.docx` 已重新生成并替换，临时文件已删除。
