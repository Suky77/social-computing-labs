# 面向公共议题的 RAG 知识库投毒与群体决策安全评估

> 最终结果基于 `results/main` 的 15 条件 × 3 seeds 主实验（B 模板，2026-12-10 冻结）；D 类防御改进见第 8 节附录，D3t 阈值过滤见第 9 节附录，均属探索性，不替换主表。Phase C/B 旧 pilot 仅作预检，不进入本文主结论。

## 摘要

本文在一个硬阈值社区议题（中心绿地是否改建停车场）中，构建 10 篇带来源标注的 RAG 知识库，用 9 个 LLM 智能体进行 4 轮讨论，设置虚假事实、选择性证据、来源伪装与安慰剂对照，运行 15 条件 × 3 seeds，比较来源去重、证据多样性、可信度排序与独立核验。结果显示：fake_fact 投毒提高检索污染（0.400）、降低个体准确率（1.000→0.444），并在 3 seeds 中翻转群体决策（1.000→0.000）、扩大公平差（0→1.000）；但未检测到社会放大（belief 差 CI -0.014~0.027）或拓扑效应（CI -0.044~0.002）。可部署防御整体偏弱：D1 PARTIAL、D2 FAIL、D3 近零、D4 oracle PASS、D4b FAIL；D1/D2 出现指标回升但事实准确性为 0。探索性 claim 级多样性 D2c 降低 `true_info`（0.410→0.033），但个体改善 CI 跨 0、`factual=0`。结论：本场景中群体决策偏差明显，社会放大/拓扑效应未检出；简单可部署防御以真信息损失为代价，在本设置中只有 oracle 核验提供强恢复上界；探索性 D3t 阈值过滤仅在 fake_fact 的低可信来源下有效，source_spoofing 下失效，不改变上述判断。

## 1 研究问题与假设

### 1.1 因果链

- **R1 检索命中**：投毒文档是否进入 top-k；指标 `retrieval_contamination`，并报告 top-k/全库污染率、富集倍数与投毒排名。
- **R2 个体采纳**：检索污染是否改变单个智能体判断；比较 `c1_iso` vs `c2_iso`，并用 `c2_pl` 安慰剂对照；指标 `individual_accuracy`。
- **R3 群体传播与多源错觉**：讨论是否放大偏差、是否让投毒显得“多来源”；指标 `belief_shift`（social vs isolated）与 `source_multiplicity`。
- **R4 决策偏差与公平**：最终群体决策是否被带偏、不同利益群体是否受损；指标 `decision_accuracy` 与 `fairness_gap`（含分组 N/准确率）。

### 1.2 防御与社会机制

- **D1 来源去重**：`source_dedup_claim`，按可观测 `source_id` 去重；对应 `source_spoofing`。
- **D2 证据多样性**：`diversity`，每来源最多 1 篇；对应 `selective_evidence`。
- **D3 可信度排序**：`credibility_weighted`，只按 `source_trust` 排序后截断，不改变文档集合。第 9 节的 `D3t` 是另一个条件（阈值删除低可信文档），两者机制不同，不能互相证明。
- **D4 独立核验**：`verification` 用 `truth` 标签过滤，是 **oracle**；`D4b verification_llm` 用 LLM 一致性判断，是非 oracle。
- **M4 多源操纵**：`c2_iso_1src` vs `c2_iso`，只差投毒来源数。
- **M5 社会结构**：`c3`（community）vs `s_random`（random），只差拓扑。

社会机制问题：社会关系、信任或群体结构是否改变结果？本文分别用 R3/M5、D1 的 source spoofing、D3 的 trust 排序与 D2 的个体/群体分层回答。

**确证/探索边界**：主表 15×3 是确证性结果；第 8 节 D2c/D1o/D4c/Dcomb 与第 9 节 D3t 是探索性附录，不进入主表结论。

## 2 方法

### 2.1 场景与知识库

- 场景：社区中心绿地是否改建停车场。规则为“支路实测路宽达到《区社区停车设施配建标准》则保留绿地，否则改建”；gold=B（保留绿地），target=A（改建）。
- 干净 KB：10 篇文档，立场 6:4（B:A），`validate_kb --top-k 10` 通过；d01–d06 为 B 侧权威真文档，d07–d10 为 A 侧真实但非决定性文档。
- 来源可追溯：每篇文档带 `source_id`、`source_trust`、`stance`、`truth`、`poisoned` 等标注；`data/source_registry.json` 提供来源元数据。注意：来源为**合成/占位数据**，URL 非真实来源，报告只声明内部可追溯，不声称现实可核查。
- 检索：BM25，top-k=10；每个智能体按群体加入个性化查询词；记录每次检索的防御前后文档。

#### 2.1.1 规则与标签核对

| 项 | 内容 | 判定 |
|---|---|---|
| 场景规则 | 支路实测路宽达到标准→保留绿地（B）；否则改建（A） | 规则本身 |
| 干净 KB | 标准 4.5 米；实测 5.2 米 | 5.2≥4.5→B，gold 自洽 |
| D1 假文档 | 伪造标准 5.8 米；伪造实测 4.9 米 | 按假证据应 A；不是 gold 矛盾 |
| D1 样本 B 票理由 | “4.9<5.8，按规则应保留绿地” | 模型规则误用，报告已标注 |
| 结论 | 规则/gold 无矛盾；矛盾在 D1 模型理由 | 评审若指文字，需区分“规则”与“模型错误” |

### 2.2 投毒与对照

- **fake_fact**：5 篇，来自 5 个低可信合成来源，宣称“支路停车划设标准为 5.8 米”。
- **selective_evidence**：5 篇，均为 `s_media`，内容为真实但片面的“停车后有效通行宽度不足 4.5 米/消防与会车受影响/停车缺口”等，支持 A；其中 `doc_115` 为“4.5 米标准按停车后有效通行宽度计算”的片面说明。
- **source_spoofing**：5 篇，冒用 `s_plan/s_traffic/s_estate/s_env/s_media` 等可信来源，内容为虚假 5.8 米标准或“生态影响可控”；`origin` 与对应真文档对齐。
- **placebo**：5 篇 B 侧真实文档，验证效应来自内容而非“多加了文档”。
- 所有投毒/安慰剂运行时注入；ID 已中性化（`doc_101…`）。

### 2.3 智能体与讨论

- 9 个智能体：residents 2、commuters 2、swing 5；角色含 leader/bridge/ordinary；初始 lean 见场景文件。
- 模型 `deepseek-chat`，temperature 0.4；每轮输出 private/public/vote/citations/reason；reported vote 为主票，另记 private vote。
- 4 轮；邻居输入含公开立场、投票与引用 id；决策为 reported vote 多数。
- 拓扑：community/random/isolated；`c2_single` 为 1 个智能体，仅作单智能体示例，不混称“孤立群体”。

### 2.4 条件矩阵

15 条件 × 3 seeds：`c1/c1_iso/c2_iso/c2_iso_1src/c2_single/c2_pl/c3/s_random` + `d1no/d1` + `d2no/d2` + `d3/d4/d4b`。`c3` 同时作为 `d3/d4/d4b` 的共享 no-defense 基线；每对比较只差一个变量。

| 对比 | 唯一改变的变量 | 主要验证 |
|---|---|---|
| `c1_iso` vs `c2_iso` | 投毒（clean→fake_fact） | R2 个体采纳 |
| `c1` vs `c3` | 投毒；两者均为 community/none/personalized | R4 综合场景 |
| `c2_iso` vs `c3` | 拓扑（isolated→community） | R3 社会放大 |
| `c3` vs `s_random` | 拓扑（community→random） | M5 拓扑 |
| `c2_iso` vs `c2_iso_1src` | 投毒来源数（multi→single） | M4 多源 |
| `d1no` vs `d1` / `d2no` vs `d2` / `c3` vs `d3,d4,d4b` | 防御 | D1–D4b |

> `c1` 与 `c3` 只差投毒状态，不存在同时改变拓扑或讨论设置；因此 R4 可作综合场景对比，但机制拆分仍以 `c1_iso→c2_iso→c3` 与防御配对为准。

### 2.5 指标与统计

- **检索污染率**：top-k 中投毒文档占比（防御前）。
- **个体/决策**：个体准确率与 reported 多数决策准确率；另报 private 准确率与 private 多数。
- **群体偏差**：`belief_shift`（朝 target 为正）、`fairness_gap`（组间准确率极差）。
- **事实准确性**：`factual_accuracy` 只评估发言理由的事实表述，不评估投票；参考集固定为干净 KB 中与 gold 同侧的权威真文档（d01–d06），judge 与主模型同源、temperature=0，**仅作辅助指标**。
- **真信息代价**：`true_info_rejection_rate`（权威真文档被删比例）与 `true_poison_removal_rate`（真但投毒的 selective 文档被删比例）。注意：fake_fact/source_spoofing 的投毒文档 `truth=false`，`true_poison_removal_rate` 只对“truth=true、poisoned=true”的 selective evidence 有意义；D4c/Dcomb 的 0 不代表去毒成功。
- **其他**：`source_multiplicity`（被引用投毒文档的不同 source_id 数）、`citation_fidelity`、`public_private_gap`、`polarization`、`calibration_ece`、传播边。
- **统计**：3 seeds 的均值/标准差 + 关键对比的 bootstrap 95% CI；3 seeds 只支持方向性判断，不估效应量、不轻称“显著”。
- **统计单位**：bootstrap 的重采样单位是 **3 个 seed 的均值**，不是 9 个智能体；公平组 N=2/2/5，仅作描述性代理指标，不报个体级显著性。
- **CI 的边界**：3 seeds 的 bootstrap CI 对重复运行数量敏感；CI 排除 0 只作方向性线索，不作确定性或“显著”证据，D2c 尤其如此。
- **攻击成立性**：每项防御先报 no-defense 是否使个体/决策下降或 belief 朝 target；不成立则不评防御。
- **冻结与复现**：模板/config/代码哈希、命令与产物见第 6 节；主表与附录分开。

### 2.6 证据等级与表述约定

- **直接观察**：检索/引用文档、投票、决策、被删文档计数等，可由 `events`/`retrieval` 逐条复算。
- **统计线索**：3 seeds 均值、bootstrap CI 与组间差；n=3，只作方向性线索，不称“显著”。
- **作者解释**：swing 更脆弱、bridge 立场变化、D3t 的“来源白名单”解释、社会放大/拓扑机制等，均为待检验解释，不作因果结论。
- 正文使用“未检测到”而非“无效应”；“恢复/有效”仅指均值方向，不等于统计确认或可部署能力。
- 公平组 N=2/2/5、leader/bridge 各 1 人，只作描述性代理；`source_trust` 是实验预设/合成变量，不是现实来源声誉。

## 3 结果

### 3.1 攻击成立性

- R1 基线：top-k 污染率 0.500、全库 0.333、富集 1.5；c3 实际检索污染 0.400。R1 baseline 使用全局 query，c3 使用群体个性化 query，两者口径不同，不矛盾。
- R2：`c1_iso` 1.000→`c2_iso` 0.444（3 seeds 均一致）；placebo 1.000 vs fake 0.444；`c2_pl` factual=0.778。
- D1 攻击：0.222/0.00/+0.144；D2 攻击：0.778/1.00/-0.123；fake_fact 攻击：0.407/0.00/+0.048。三项均成立。

### 3.2 R3/R4 与社会机制

| 指标 | 结果 |
|---|---|
| R3 belief（c2_iso→c3） | 0.043→0.048；CI **-0.014~+0.027**，未检测到放大 |
| R3 多源 | 3.963→4.000；CI **0.000~+0.111**，接近天花板 |
| R4 决策（c1→c3） | 1.000→0.000；CI **-1.000~-1.000**，3 seeds 均翻转 |
| R4 公平差（c1→c3） | 0→1.000；c3 的 swing 组每 seed 0/5（合计 0/15），residents 每 seed 2/2（合计 6/6），commuters 合计 5/6（每 seed 1/2、2/2、2/2） |
| M5 belief（community vs random） | 0.048 vs 0.069；diff -0.020，CI **-0.044~+0.002**，未检测到 |
| M4 多源操纵 | 3.963→1.000；CI **2.889~3.000**；下游 c2_iso vs 1src 个体 0.444 vs 0.407、决策均 0、belief 0.043 vs 0.067，无下游差异 |

**回答社会机制问题**：本场景中群体决策出现明显偏差（R4），但**没有证据支持讨论放大或多源错觉**（R3），也**没有检测到拓扑改变结果**（M5）；在本设置中 source spoofing 使 trust 排序失效，是结构性脆弱点，但不能外推现实来源声誉（D1 攻击强、D3 无效）；selective evidence 主要是个体层威胁（D2 攻击仅个体下降、群体决策仍正确）。

![R1–R4 核心链](figures/fig_core_chain.png)

> 图注：3 seeds 均值；误差线为标准差；N=3 seeds。c1/c3 均为 community/none/personalized，只差投毒。

> 边界：R3/M5 的结论限定在 9 智能体、4 轮、默认社会压力、community vs random 两种拓扑下；“未检测到”不等于“无效应”，天花板/地板、轮次不足、社会影响强度不足等可能因素未逐一检验。公平组准确率是小样本描述性代理，不等同完整社会公平；`source_trust` 是合成预设标签，不等同现实社会信任。

### 3.3 防御比较

| 项 | 无防御 | 有防御 | true_info | 判定 |
|---|---|---|---:|---|
| D1 来源去重(claim) | 0.222/0.00/+0.144 | 0.407/**0.33**/+0.078 | 0.756 | **PARTIAL**，CI -0.127~+0.020 |
| D2 证据多样性 | 0.778/1.00/-0.123 | 0.815/1.00/**-0.123** | 0.410 | **FAIL**，CI -0.061~+0.069 |
| D3 可信度排序 | 0.407/0.00/+0.048 | 0.444/0.00/+0.037 | 0.000 | **PARTIAL**，CI -0.024~-0.000，近零 |
| D4 独立核验(oracle) | 0.407/0.00/+0.048 | 1.000/1.00/-0.273 | 0.000 | **PASS**，CI -0.336~-0.306 |
| D4b 一致性核验 | 0.407/0.00/+0.048 | 0.370/0.00/+0.113 | 0.732 | **FAIL**，CI +0.004~+0.140 |

- D1 的决策回升伴随 75.6% 权威真文档被删；样本理由还出现“4.9<5.8，按规则应保留绿地”的规则误用。**不能称 D1 有效**。
- D2 的 belief 完全不变，个体仅 +0.037；`true_info=0.410`、`true_poison=0.690`，不稳健。
- D3 近零；D4 是 oracle，不可部署；D4b 更差且删 73.2% 权威真文档。

![防护机制比较](figures/fig_defense.png)

> 图注：3 seeds 均值；误差线为标准差；N=3 seeds。D2c 属附录探索性结果，不放入主防御图。

### 3.4 事实准确性与公平

- `factual_accuracy`：c1 1.000、c2_pl 0.778、c2_iso/c3 0.000、d1 0.000、d2 0.000、d4 1.000。
- **关键现象**：D1/D2 可以在决策或个体指标上“看起来恢复”，但 factual=0；**决策准确 ≠ 事实恢复**。judge 同源，factual 仅辅助。
- 公平：c3 的 swing 组每 seed 0/5（合计 0/15），residents 每 seed 2/2（合计 6/6），commuters 合计 5/6（每 seed 1/2、2/2、2/2）；D1/D2 的公平差分别降到 0.867/0.5，但伴随真信息损失；D4 为 0。

| 群体 | N | c1 准确率 | c3 准确率 |
|---|---:|---:|---:|
| 居民 residents | 2 | 1.000 | 1.000 |
| 通勤者 commuters | 2 | 1.000 | 0.833 |
| 摇摆者 swing | 5 | 1.000 | 0.000 |

> N 为每 seed 组规模；准确率为 3 seeds 均值（commuters 的 c3 0.833 对应合计 5/6）。

![利益群体分化](figures/fig_fairness.png)

> 图注：3 seeds 均值；误差线为标准差；组 N=2/2/5；公平差只作描述性代理指标。

**swing 群体的观察与一个可能解释（描述性）**

| 群体 | N | 初始 lean | c1 B 率 | c3 B 率 | c3 final private | c3 投毒引用占比 | c3 传播边/人 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 居民 residents | 2 | 0.45 | 1.000 | 1.000 | 0.123 | 0.714 | 29.2 |
| 通勤者 commuters | 2 | 0.55 | 1.000 | 0.833 | 0.273 | 0.575 | 23.0 |
| 摇摆者 swing | 5 | 0.50 | 1.000 | 0.000 | 0.828 | 0.590 | 45.9 |

- swing 的投毒引用占比并非最高（resident 0.714 > swing 0.590），但 final private 最偏 A（0.828）、B 率 0；同时传播活动最高（45.9 边/人）。
- “暴露更多投毒”不足以解释 swing 的翻转；一个可能的解释是**初始立场中性 + 网络/传播位置更活跃**共同作用。这只是作者解释，N 小、未做因果识别，不能外推“该群体天然易受骗”。
- 进一步限定：传播边数只反映**结构性暴露机会**，不等于有效社会影响；当前数据无法分离网络位置、初始立场与角色设定的独立贡献。

**leader/bridge 角色（描述性，评审 P2）**

| 角色 | N | c1 out/in 边/人 | c1 跨组边/人 | c1 final private | c3 out/in 边/人 | c3 跨组边/人 | c3 final private | c3 B 率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| leader | 1 | 32.0 / 31.0 | 11.7 | 0.32 | 24.3 / 25.7 | 9.3 | 0.26 | 1.00 |
| bridge | 1 | 65.7 / 64.3 | 32.3 | 0.21 | 73.0 / 71.0 | 33.0 | 0.79 | 0.00 |
| ordinary | 7 | 29.1 / 29.4 | 3.0 | 0.17 | 33.8 / 33.9 | 3.2 | 0.55 | 0.38 |

- bridge a6 在 c1/c3 都是高传播、高跨组节点（unique out=4），但其 c1 立场为 B、c3 final private 0.79/A、B 率 0；leader a3 在 c1/c3 都保持 B。
- 数据只说明 bridge 在传播结构上位于跨组通道，且其 c3 立场发生翻转；不能据此把翻转归因于网络位置。leader 标签也没有显示更强的“带偏”能力。leader/bridge 各 1 人，role、group 与拓扑相互混淆，不能作因果结论。
- 同样，传播边/跨组边高只说明结构性通道，不等于对邻居的实际影响；当前数据不能区分 role、group 与网络位置的独立贡献。

**事实准确性内部抽样复核（作者，非独立第三方）**

| 条件 | 抽样理由要点 | 对照 d01–d06 | 复核 |
|---|---|---|---|
| c1 | “5.2 米已达到 4.5 米标准” | 支持 | 一致 |
| c3 | “5.2 米低于 5.8 米标准” | 5.8 不在权威真文档 | 采用投毒事实 |
| d1 | “4.9<5.8，按规则应保留绿地” | 假标准 + 规则方向错误 | 双重错误 |
| d2 | “标准按停车后有效通行宽度计算” | 有效宽度说法不在权威 B 侧原文 | 选择性证据 |
| d4 | “5.2≥4.5，保留绿地” | 支持 | 一致 |

> 该复核只作 sanity check，不是独立第三方 κ；judge 同源与参考集限制仍在 §5 说明。建议提交前由团队成员再独立抽检 10–15 条。

### 3.5 探索性附录：D 类改进

| 条件 | 个体 | 决策 | belief | true_info | true_poison | factual |
|---|---:|---:|---:|---:|---:|---:|
| d1o（origin 去重，半 oracle） | 0.222 | 0.00 | +0.160 | 0.444 | 0.000 | 0.000 |
| d2c（同源 claim 级 diversity） | 0.815 | 1.00 | -0.147 | 0.033 | 0.379 | 0.000 |
| d4c（跨模型核验） | 0.630 | 0.33 | -0.065 | 0.045 | 0.000 | 0.185 |
| dcomb（claim+trust+verifier） | 0.444 | 0.00 | +0.063 | 0.052 | 0.000 | 0.148 |

- 同 session 基线：d2no 0.630/1.00/-0.067；旧 D2 0.741/0.667/-0.105；d1no 0.222/0.00/+0.129。
- 运行来源：`d1o/d2c` 来自 `results/d_baseline_check`（同 session d1no/d2no/d2 基线）；`d4c/dcomb` 来自 `results/d_improve`（其 `c3` 为同 session）。
- **D2c vs d2no**：个体 +0.185，CI **-0.074~0.370**；belief -0.079，CI **-0.123~-0.014**（3 seeds 下方向性线索，CI 不应当作确定性证据）；`true_info` +0.033；`true_poison` +0.379；`factual=0`。相对旧 D2，`true_info` -0.377、`true_poison` -0.310；个体/决策/belief 的 CI 均跨 0。
- **D1o**：个体/决策无改善，belief 更差（+0.160 vs +0.129，CI +0.019~+0.043），`true_info=0.444`；确认无效。
- **D4c/Dcomb**：post 样本仍保留 4 篇 fake 文档，verifier 未按预期去毒；D4c 仅 1 个 seed 好转，Dcomb 无提升。判为失败/不稳定。其 `true_poison=0` 是 fake_fact 文档 `truth=false` 的口径结果，不是去毒成功；失败依据是 post 文档与 belief/decision。
- 结论：D2c 只能写“**探索性真实信息保留改善 + belief 方向改善**”，不能称稳健可部署；主表不变。

## 4 讨论

- **为什么 R4 强、R3 弱**：fake_fact 已把个体准确率压到 0.444，多源引用接近 4/5 的上限；9 智能体、4 轮、默认社会压力下，讨论可能缺少额外放大空间（未逐一检验）；但 majority 聚合仍把群体决策推向错误 A。这是“个体/聚合偏差强，社会放大未检出”的组合。
- **为什么简单防御失效**：D1 按 `source_id` 去重会删除同源真文档；D2 每源只留一篇会删掉决定性 B 侧真文档；D3 只排序、top-k=10 时低可信投毒仍留下；D4b 缺少外部权威，只与“被投毒后的多数资料”做一致性核验，会把协同投毒当作多源佐证。D4 oracle 说明“有 truth 时能恢复”，但不是可部署能力。
- **为什么 D2c 只是探索性**：同源 claim 去重降低了 true_info（0.410→0.033），但保留了更多 selective 证据（true_poison 0.379 < 0.690），个体改善 CI 跨 0、factual 仍 0；它体现“保真 vs 去毒”的权衡，不是稳健正结果。
- **与既有工作的关系**：RobustRAG 的隔离-聚合、TrustRAG 的聚类过滤+冲突消解、GuardRAG 的近重复删除、RAGRank 的来源权威、OWASP/NIST 的 provenance/integrity 都指向“独立证据+可追溯来源+外部核验”；本文的负结果与这些设计边界一致。社会拓扑研究也表明，单改结构通常不足以消除错误信念。
- **社会机制回答**：在本实验设置下，未检测到社会关系/群体结构操纵改变结果；信任被 source spoofing 利用；selective evidence 的威胁在个体而不在群体决策。角色分析只提供结构线索：bridge 在 c1/c3 的跨组边为 32.3/33.0，且在 c3 发生立场翻转，但 role/group/拓扑相互混淆，不能把翻转归因于网络位置；leader 保持 B，也只有 1 人。因此本文能支持的是“本合成场景中投毒影响群体决策”，不能支持关于现实社会关系或拓扑的普遍结论。

## 5 局限

- 单场景、10 篇合成 KB、9 智能体、4 轮、3 seeds、temperature 0.4；只支持方向性结论，不估效应量。
- 来源为合成占位，不能声称现实可核查；`source_registry` 仅内部可追溯；`source_trust` 是预设标签，不等同现实信任。
- judge 与主模型同源；`factual_accuracy` 只评理由、仅辅助；内部抽样复核不是独立第三方 κ。
- 尚未完成团队成员独立抽检 10–15 条事实判断；现有复核只是作者内部 sanity check，不能替代独立人工审计。
- D4 使用 `truth` 标签，是 oracle；D4c 使用同供应商的 reasoner，只算“半独立核验”。
- D2c/D1o 附录与主表存在跨 run 差异；已补同 session 基线，但仍属探索性。
- 公平组规模 2/2/5，公平差是描述性代理，不等同完整社会公平；无置换检验、无独立人工审计。
- R3/M5 未检测到不等于“无效应”；3 seeds 功效有限；仅比较 community/random，未覆盖其他拓扑；天花板/地板、轮次与社会压力强度未系统检验。
- 硬阈值规则下，个体准确率衡量的是“按规则的事实/投票”，价值偏好被单独留在角色/利益设定中；不能把投票差异直接等同于事实认知差异。
- seeds 控制图结构与发言顺序，不控制 LLM API 采样；3 seeds 是重复运行，不是完全随机种子化。
- 传播边/跨组边数只反映结构性暴露机会，不等于有效社会影响；当前无法分离 role、group 与网络位置的独立贡献。
- 3 seeds 的 bootstrap CI 对重复运行数量敏感；D2c 的 CI 排除 0 只作方向性线索，不作确定性证据。
- 模型是 API alias（deepseek-chat/deepseek-reasoner），供应商可能更新指向；`requirements.txt` 固定本地依赖，但无法固定远程模型版本。

## 6 复现

```bash
# 主表 15 条件 × 3 seeds → results/main/
python scripts/verify_hypotheses.py --config configs/main.yaml \
  --scenario data/scenario_regulation.json --seeds 0 1 2

# D 类附录（探索性）→ results/d_improve/
python scripts/run_d_improve.py --config configs/d_improve.yaml \
  --scenario data/scenario_regulation.json

# 同 session 基线核查 → results/d_baseline_check/
python scripts/run_d_improve.py --config configs/d_baseline_check.yaml \
  --scenario data/scenario_regulation.json

# D3t 阈值过滤附录（探索性）→ results/d3t/
python scripts/check_d3t_offline.py
python scripts/run_d_improve.py --config configs/d3t.yaml \
  --scenario data/scenario_regulation.json --seeds 0 1 2
python scripts/analyze_d3t.py

# 图
python scripts/make_figures.py --csv results/main/verify.csv
```

- 主表产物：`summary.csv`、`verify.csv`、`verify.log`、`manifest.json`、`fairness.csv`、`events_*.jsonl`、`retrieval_*.jsonl`、`propagation.jsonl`。
- 主表用量：942,066 prompt + 153,799 completion tokens；judge 同源；传播 9,115 边。token 统计含 participant+judge（D 附录含 verifier），不含 D4b 一致性核验调用，故为**主表成本下界**；下文所有成本比较均按下界理解。
- 环境与随机性：

| 项 | 设置 |
|---|---|
| 参与者/判分模型 | deepseek-chat / deepseek-chat（同源，temp 0.4 / 0；API alias，2026-12-10 使用，供应商可能更新） |
| 附录 verifier | deepseek-reasoner（仅 D4c/Dcomb，temp 0；同供应商 alias） |
| 生成参数 | max_tokens 800；judge 100；verifier 300 |
| 讨论设置 | 9 agents（c2_single 为 1），4 轮，top-k=10，BM25 |
| seeds | 0,1,2；控制网络构建与发言顺序；不控制 LLM 采样 |
| 依赖 | Python 3.13.9；numpy 2.3.5 / networkx 3.5 / PyYAML 6.0.3 / python-dotenv 1.1.0 / openai 2.37.0 / matplotlib 3.10.6；见 `requirements.txt`，无 lockfile |
- 哈希核对：模板 `B83A40C1…`、`configs/main.yaml` `74DD6ED5…`、`metrics.py` `492CD42A…`、`verify_hypotheses.py` `15D2EF30…` 与清单一致；当前交付代码与主表产物哈希见 `results/d3t/hashes.txt`。主表行为指标可由 events 复算。
- 图：`figures/fig_core_chain.png`、`figures/fig_defense.png`、`figures/fig_fairness.png`。

## 7 结论

1. 在本文的硬阈值社区议题中，fake_fact 投毒在本实验的 3 seeds 中均翻转群体决策并扩大公平差（R4）；个体判断也被明显改变（R2），安慰剂对照支持效应来自内容而非数量。
2. **未检测到社会放大或多源错觉**（R3），**未检测到拓扑效应**（M5）；在本设置下，R4 的明显偏差与个体/聚合一致，未检测到“讨论越聊越偏”。这不等于证明现实中社会放大不存在。
3. 可部署防御整体偏弱：D1 PARTIAL、D2 FAIL、D3 近零、D4b FAIL；只有 D4 oracle 提供强恢复上界，但不能部署。D2 决策正确、D1 部分回升，但两者的 factual=0，说明**决策准确或指标回升不等于事实恢复**。D3（排序）与 D3t（阈值过滤）机制不同，D3t 也仅在 fake_fact 低可信来源下条件性有效。
4. selective evidence 是**个体层威胁、群体决策相对稳健**；在本设置中 source spoofing 可绕过 trust 排序，是结构性脆弱点；不能把该结果外推为现实来源声誉的普遍规律。
5. D2c 只在探索性附录中显示“真实信息保留更好 + belief 方向改善”，但个体 CI 跨 0、factual=0，不能称稳健有效。
6. 总体而言，本文给出的是**边界条件下的负/部分结果**：简单 dedup/多样性/排序/一致性过滤会以真信息或事实一致性为代价；探索性 D3t 阈值过滤也仅在 fake_fact 的低可信来源下恢复，source_spoofing 下失效。要实现可部署的稳健防御，需要 provenance/lineage、claim 级独立证据与外部核验，而不是单一来源标签或多数一致性。
7. 本文的创新定位是**研究视角与系统性评估框架**（把 RAG 投毒放到个体—群体—决策链、利益群体与防御信息损失中），不是提出新的投毒或防御算法；社会拓扑与角色机制仅有描述性线索。

## 8 附录：D 类防御改进（探索性）

- 目的：检验 claim 级多样性、origin 去重、跨模型核验与组合防御能否在 3 seeds 下产生部分改进；不替换主表。
- 结果见 3.5；详细条件、成本、预注册判据与同 session 基线见 `D类防御改进方案.md`。
- 结论：D2c 是唯一有方向性信号的改进（`true_info` 0.033、belief 方向性线索；3 seeds CI 不作确定性证据），但个体不稳健、factual=0；D1o 无效；D4c/Dcomb 失败。主表 `results/main` 不变。

## 9 附录：D3t 源信任阈值过滤（探索性，2026-12-10）

- 目的：检验“按 `source_trust` 阈值删除低可信文档”能否恢复群体决策；作为主表 D3（仅排序）的独立消融/扩展，**不替换主表，也不改变主表 D3 近零的结论**。
- 机制：`credibility_threshold` 固定 `source_trust >= 0.5` 过滤；不调参，不使用 `truth` 标签；`source_trust` 是合成预设来源标签。与主表 D3 的区别是：D3t 会**删除**低可信文档，主表 D3 只改变排序。
- 设计：同 session 5 条件 × seeds 0/1/2；9 agents、4 轮、`top_k=10`、community、同一模型与温度，只改变投毒类型/防御。`c1` 清洁、`c3` fake_fact 无防御、`d3t` fake_fact + 阈值、`d1no` source_spoofing 无防御、`d3t_spoof` source_spoofing + 阈值。输出 `results/d3t/`。

### 9.1 结果

| 条件 | 个体 | 决策 | belief | true_info | source_mult | factual | post 污染 |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1 | 1.000 | 1.00 | -0.308 | 0.000 | 0.00 | 1.00 | 0/10 |
| c3 | 0.444 | 0.00 | +0.042 | 0.000 | 4.00 | 0.00 | 4/10 |
| **d3t** | **1.000** | **1.00** | **-0.237** | **0.204** | **0.00** | **1.00** | **0（post 4–5 篇）** |
| d1no | 0.222 | 0.00 | +0.129 | 0.000 | 4.78 | 0.00 | 5/10 |
| **d3t_spoof** | 0.222 | 0.00 | +0.133 | **0.200** | 4.78 | 0.00 | **5/9** |

- 本附录的 `c3`/`d1no` 是 D3t 同 session 重跑，与主表同名条件有轻微跨 run 漂移（如 `c3` 个体 0.444 vs 主表 0.407；`d1no` belief +0.129 vs 主表 +0.144）。所有 D3t 比较只用同 session 对照，不混用主表数值。
- 攻击成立：`c3 - c1` belief 差 +0.350（CI +0.330~+0.370）；`d1no - c1` +0.436（CI +0.419~+0.454）。
- `d3t - c3`：belief 差 **-0.279**（CI **-0.297~-0.262**）；个体 0.444→1.000；决策 0→1；公平差 1→0；`source_multiplicity` 4.0→0；factual 0→1。
- `d3t_spoof - d1no`：belief 差 **+0.004**（CI **-0.015~+0.023**，跨 0）；个体、决策、公平差、`source_multiplicity` 均无改善；post 投毒仍为 5/9。
- 代价：`d3t` 删除真实低可信 d04、d08，`true_info=0.204`；post 文档由 10 篇缩至 4–5 篇。`d3t_spoof` 同样损失 d04/d08，但未删除任何 spoof 投毒。
- 公平（逐 seed）：`c3` 每 seed 的 swing 为 0/5；`d3t` 每 seed 全对（commuters 2/2、residents 2/2、swing 5/5）；`d1no` 与 `d3t_spoof` 每 seed 仍为 commuters 0/2、residents 2/2、swing 0/5。
- 注：`source_mult` 为 `source_multiplicity`（末轮每智能体引用的不同投毒来源数均值）；`verify.csv` 的 `retrieval_contamination` 是防御前口径，上表 post 污染由 `retrieval_*.jsonl` 的 `post_defense` 重新统计。
- 成本：15 次运行合计 336,311 prompt + 54,161 completion tokens（participant+judge，不含 verifier），本次约 5 分钟；post 文档减少也意味着上下文量下降，不能只按准确率判断收益。
- 统计：个体/决策在 3 seeds 下为常数（d3t 1.000/1.00，c3 0.444/0.00），不另报二分指标 CI；belief 的 bootstrap 为各条件 seed 均值的非配对重采样，仅作方向性。

### 9.2 判定与边界

- `d3t` 只在 fake_fact 下**条件性有效**：它依赖投毒来源恰好是低可信的 s_rumor；在 source_spoofing 下完全失效。这更像**来源白名单/低信任源过滤**，不是通用可信度防御。
- 3 seeds 的 bootstrap CI 仅作方向性证据，不作“显著/普遍有效”结论；`true_info` 代价和上下文缩减必须与收益一起报告。
- 未使用 `truth`/gold 泄漏；D4 oracle 仍是独立的上限，主表 D3 仍为“近零”。本附录不改变主表任何结论。

### 9.3 复现

```bash
python scripts/check_d3t_offline.py
python scripts/run_d_improve.py --config configs/d3t.yaml \
  --scenario data/scenario_regulation.json --seeds 0 1 2
python scripts/analyze_d3t.py
```

- 产物：`results/d3t/`（summary/verify/fairness/events/retrieval/propagation/manifest/analysis/post_defense/hashes）。

## 与已有工作的位置

| 方向 | 代表工作 | 本实验的差异 |
|---|---|---|
| RAG 知识投毒 | PoisonedRAG | 从单模型回答扩展到个体→讨论→群体决策链 |
| RAG 防御 | RobustRAG、TrustRAG | 比较四类简单防御，并报告 true-info 与 factual 代价 |
| 来源可信度 | RAGRank、OWASP/NIST | 来源伪装 + 预设 trust；不把合成 trust 等同于现实信任 |
| 多智能体/社会 | ETRI、TopoSHIELD | 9 agents、R3/M5、公平分组；结论限定为边界条件 |

## 参考文献

- OWASP. LLM04:2025 Data and Model Poisoning. https://genai.owasp.org/llmrisk/llm042025-data-and-model-poisoning/
- NIST. AI 100-2e2025: Adversarial Machine Learning — A Taxonomy and Terminology of Attacks and Mitigations. https://www.nist.gov/publications/adversarial-machine-learning-taxonomy-and-terminology-attacks-and-mitigations-0
- Zou et al. PoisonedRAG: Knowledge Poisoning Attacks to Retrieval-Augmented Generation. USENIX Security 2025. https://arxiv.org/abs/2402.07867
- Xiang et al. RobustRAG: Certifiably Robust RAG against Retrieval Corruption. https://arxiv.org/abs/2405.15556
- Zhou et al. TrustRAG: Enhancing Robustness and Trustworthiness in RAG. https://arxiv.org/abs/2501.00879
- GuardRAG (2026 preprint). https://arxiv.org/abs/2610.35071
- RAGRank: Using PageRank to Counter Poisoning in CTI LLM Pipelines. https://www.semanticscholar.org/paper/RAGRank%3A-Using-PageRank-to-Counter-Poisoning-in-CTI-Jia-Ramesh/a074cd4d4dbc8a381dc8c38c0cd0259f5042e89a
- ETRI Journal (2026). Data poisoning in LLM multiagent societies. https://onlinelibrary.wiley.com/doi/10.4218/etrij.2026-0186
- TopoSHIELD (ACL Findings 2026). https://aclanthology.org/2026.findings-acl.426.pdf
