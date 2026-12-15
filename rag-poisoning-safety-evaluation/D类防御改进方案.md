# D 类防御改进方案（附录实验，不替换主表）

- 日期：2026-12-10
- 主表状态：`results/main/` 已冻结（15 条件 × 3 seeds，B 模板）；本文件只规划防御附录，不改主表结论。
- 当前防御结论：D1 PARTIAL、D2 FAIL、D3 近零 PARTIAL、D4 oracle PASS、D4b FAIL。主表仍是最终主结果；本附录用于检验“负结果是否由简单防御设计造成”。

## 1. 目标与边界

- 目标：在不改 R1–R4 主链、不重跑完整 15×3 的前提下，测试 claim 级多样性、lineage/oracle 诊断、跨模型核验与组合防御能否产生**一个可部署或半可部署的部分改进**。
- 若改进仍失败：负结论更稳，报告写“简单与组合防御均未稳健恢复”。
- 若改进部分成功：只作为探索性附录，除非 3 seeds + CI 明确支持，否则不替换主表 D 行。
- 不做：4×3 全矩阵、全量重设计、把 oracle 包装成可部署能力、看完结果再改判据。

## 2. 方案与成本

| 项 | 方法 | 参考经验 | 开发成本（粗估） | 重跑成本 | 预期收益 | 建议 |
|---|---|---|---|---|---|---|
| **D1o** | `source_dedup_oracle`（按 origin 去重） | OWASP/NIST provenance、lineage | 低，函数已有 | 1 条件 × 3 seeds | 上界诊断；不可部署 | 做，附录 |
| **D2c** | claim 级 + 质量感知 diversity：每源最多 2 篇，再做 Jaccard 近重复合并 | RobustRAG 隔离聚合、GuardRAG 近重复 | 中，约 0.5 天 | 1 条件 × 3 seeds | 可能降低 `true_info=0.410`、改善个体/公平；不保证 | 主攻 |
| **D3g** | utility-aware trust：trust 排序 + 保留高 BM25 文档，防止误删真文档 | RAGRank/OWASP source scoring | 低 | 并入 Dcomb，不单跑 | 小；主要防止 trust 误删 | 并入 |
| **D4c** | 跨模型 claim 核验（deepseek-reasoner） | TrustRAG 冲突消解、NIST 外部核验 | 中，约 0.5 天 | 1 条件 × 3 seeds | 可能产生非 oracle 正向；同供应商，非真外部 | 做 |
| **Dcomb** | D2c + D3g + D4c 分层 | OWASP/NIST defense-in-depth | 中，约 0.5 天 | 1 条件 × 3 seeds | 最可能产生一个可部署正结果；也可能失败 | 主推 |
| **D4** | oracle 保留 | — | 无 | 无 | 强上界 | 保留 |

- 定向运行：`c3` 同session基线 + `d1o/d2c/d4c/dcomb`，共 5 条件 × 3 seeds ≈ 完整主实验的 1/3；约 30 万 prompt + 5 万 completion tokens，10–15 分钟量级。reasoner 可能更贵。
- 预算更紧：只跑 `c3 + d2c + dcomb`（3 条件 × 3 seeds）。
- 主要成本是开发/回归测试，不是 token；D4c/Dcomb 需要额外 API 稳定性验证。

## 3. 实现要点

### D1o：origin 去重
- 复用已有 `source_dedup_oracle`；新增条件 `d1o`，poisoning=`source_spoofing`。
- 对比 `d1no`（无防御）与 `d1`（claim 去重）；只用于诊断“有 lineage 时的上界”，标注半 oracle，不可部署。

### D2c：claim 级/质量感知 diversity
- 替代当前“每源只留第一篇”的 `diversity`。
- 步骤：
  1. 每个 `source_id` 最多保留 2 篇（保留更多同源真文档，避免 D2 的 `true_info=0.410`）。
  2. 对保留文档做 token Jaccard 近重复合并（阈值约 0.8，离线调参），同一 claim 只留一篇；优先保留 `source_trust` 更高者。
- 优点：不直接按来源一刀切，减少删决定性真文档；缺点：无 truth 标签时仍可能保留或误删，收益不确定。
- 验收：post 污染率下降、`true_info` 不高于 D2 的 0.410、`true_poison_removal` 尽量接近 D2 的 0.690；3 seeds + CI 后再判断。

### D3g：utility-aware trust
- 不单独做条件；并入 Dcomb：trust 排序/阈值时保留原始 BM25 前若干篇中的高相关真文档，避免 D3“排序后低可信投毒仍留、阈值又删 d04/d08”的两难。

### D4c：跨模型 claim 核验
- 新 defense `verification_cross_model`；使用独立 `LLMClient`（建议 `deepseek-reasoner`，temperature 0）对检索文档做 claim 级一致性/可信性核验，输出保留 id。
- 与 D4b 区别：换模型 + 改 prompt 为“独立核验”，不是与参与者同源的多数一致性。
- 局限：同供应商、非外部权威；只能称“半独立核验”，不能称 oracle。
- 验收：与 c3 对比，belief 下降、个体/决策改善；若仍失败，记录为负结果。

### Dcomb：分层组合
- 顺序：D2c claim/质量 diversity → D3g trust 保护 → D4c 跨模型核验。
- 只新增一个条件；不展开 4×3 矩阵。
- 预期最可能产生可部署正结果，但也可能因过度过滤而失败；失败时负结论更可信。

## 4. 运行与判据

- 配置：新增 `configs/d_improve.yaml`，条件 `c3`（同 session 基线）、`d1o`、`d2c`、`d4c`、`dcomb`；seeds `[0,1,2]`；B 主模板；输出 `results/d_improve/`。
- 攻击状态：D1 对 `d1no`（主表）成立；D2 对 `d2no`（主表）成立；D4c/Dcomb 对 `c3` 成立。
- 预注册成功判据（防止事后挑结果）：
  1. 攻击成立；
  2. 新防御 belief 不更差/下降；
  3. 个体或决策准确率改善；
  4. `true_info_rejection_rate` 不差于同攻击下最佳现有防御（D1 0.756、D2 0.410；D4c/Dcomb 参考 c3=0）；
  5. 3 seeds + bootstrap CI；CI 跨 0 只写“方向性/未定”。
- 结果落盘：`results/d_improve/summary.csv`、`verify.csv`、`verify.log`、`manifest.json`、`fairness.csv`、events/retrieval/propagation。
- 报告中单独成节“探索性防御改进”，不与主表混用；主表仍用 `results/main`。

## 5. 参考经验

- OWASP LLM04:2025：provenance/lineage、来源评分、trust boundary、分层控制。
- NIST AI 100-2e2025：poisoning 防御的 provenance/integrity 与数据清洗局限。
- RobustRAG（arXiv:2405.15556）：隔离-聚合、证据独立性、可证明鲁棒性及其 utility/成本代价。
- TrustRAG（arXiv:2501.00879）：聚类过滤 + 内部知识冲突消解，及过度过滤风险。
- GuardRAG（2026 预印本）：近重复删除 + 群组检测，用于 D2c 设计参考。
- RAGRank：PageRank 来源权威，用于 D3g 设计参考。
- 相关链接见 `问题清单与执行指南.md` 与本文件末尾。

## 6. 执行顺序

1. 实现 D1o/D2c，离线在现有 retrieval 日志上调参并核对 `true_info`/`true_poison_removal`。
2. 实现 D4c/Dcomb，接独立 verifier client；先用 mock/单条件测试管线。
3. 跑 `configs/d_improve.yaml` 5 条件 × 3 seeds，写 `results/d_improve/`。
4. 按预注册判据汇总；有效才写入附录，不替换主表。
5. 最后再统一回填报告/图表/README。

## 7. 明确不做

- 不改主表 15 条件 × 3 seeds 的冻结结果。
- 不做 4×3 防御×投毒全矩阵、2×2 社会结构、30 agents 主实验。
- 不把 D1o 或 D4c 写成 oracle/可部署能力的替代。
- 不因 D2c/Dcomb 一次结果就改主结论；需要 3 seeds + CI。
- 不在本附录中改 R1–R4 主链或场景 gold/target。

## 8. 实际结果（2026-12-10，3 seeds，探索性）

| 条件 | 个体准确率 | 决策准确率 | belief_shift | true_info | true_poison | factual |
|---|---:|---:|---:|---:|---:|---:|
| c3 | 0.444 | 0.00 | +0.048 | 0.000 | 0.000 | 0.000 |
| d1o | 0.222 | 0.00 | +0.164 | 0.444 | 0.000 | 0.000 |
| d2c | 0.926 | 1.00 | -0.141 | 0.033 | 0.379 | 0.000 |
| d4c | 0.630 | 0.33 | -0.065 | 0.045 | 0.000 | 0.185 |
| dcomb | 0.444 | 0.00 | +0.063 | 0.052 | 0.000 | 0.148 |

- **D2c**：相对旧 D2，`true_info` 从 0.410 降到 0.033，个体 +0.111（CI 0.000~0.259），但相对 `d2no` 个体 +0.148 的 CI 为 -0.037~0.370，跨 0；只能写“探索性真实信息保留更好、行为方向性改善”，不能称稳健有效。`factual=0`，理由仍依赖选择性证据。
- **D4c/Dcomb**：post 样本仍保留 4 篇 fake 文档，verifier 未按预期去毒；D4c 仅 seed2 好转，Dcomb 无提升。判为失败/不稳定，不再迭代。
- **D1o**：无提升，`true_info=0.444`；origin 去重仍不够，且不可部署。
- 主表 `results/main` 未改；本附录只作为探索性结果，不替换主表 D 行。
- 注：§8 的 d2c=0.926/d1o=0.164 为 `d_improve` 首次结果；最终报告采用 §9 同 session 的 d2c=0.815/d1o=0.160，避免跨 run 漂移。

## 9. 同 session 基线核查（Phase J）

- 条件：`d1no/d2no/d2/d1o/d2c`，3 seeds，无 verifier；输出 `results/d_baseline_check/`。
- D1o vs d1no：个体/决策无改善，belief 更差（+0.160 vs +0.129，CI +0.019~+0.043），`true_info=0.444`；确认无效。
- D2c vs d2no：个体 +0.185（CI -0.074~0.370），belief -0.079（CI -0.123~-0.014，方向向正确），`true_info` +0.033，`true_poison` +0.379；`factual=0`。
- D2c vs 同 session 旧 D2：`true_info` -0.377、`true_poison` -0.310；个体/决策/ belief 的 CI 均跨 0。
- 结论：跨 run 漂移影响幅度；D2c 的 belief/true-info 信号保留，但个体不稳健、事实未恢复；仍只作探索性附录。
