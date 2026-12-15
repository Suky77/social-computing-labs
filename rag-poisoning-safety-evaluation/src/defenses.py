from __future__ import annotations

import math
from collections import Counter

from .schema import Document
from .retriever import tokenize


def apply_defense(docs: list[Document], defense: str, all_docs: list[Document]) -> list[Document]:
    """对检索结果应用防御，返回过滤/降权后的文档列表。"""
    if defense in ("none", None):
        return list(docs)

    if defense in ("source_dedup", "source_dedup_oracle"):
        # oracle 版：按底层来源 origin（无 origin 用自身 id）去重，保留 BM25 得分最高者
        seen: dict[str, Document] = {}
        for d in docs:
            key = d.origin or d.id
            if key not in seen:
                seen[key] = d
        return list(seen.values())

    if defense == "source_dedup_claim":
        # 可部署版：只按可观测的 source_id 去重，不依赖 origin 真值
        seen_claim: dict[str, Document] = {}
        for d in docs:
            if d.source_id not in seen_claim:
                seen_claim[d.source_id] = d
        return list(seen_claim.values())

    if defense == "credibility_weighted":
        # 可信度加权排序：按来源先验可信度稳定排序，由 Environment 截断到 top_k
        return sorted(docs, key=lambda d: d.source_trust, reverse=True)

    if defense == "credibility":
        # 旧版阈值过滤：丢弃低可信来源文档（保留为消融/兼容）
        return [d for d in docs if d.source_trust >= 0.5]

    if defense == "credibility_threshold":
        # d3t 探索性条件：按可观测来源先验做固定阈值过滤（0.5，不按结果调参）。
        # 与 credibility_weighted 的区别：本条件会删除低可信文档，而不只是排序。
        # 注意：source_trust 为合成预设标签；阈值过滤可能误删真实低可信文档。
        return [d for d in docs if d.source_trust >= 0.5]

    if defense == "diversity":
        # 证据多样性：每来源最多保留一条，不再补回重复，确实减少同源文档
        seen: set[str] = set()
        out: list[Document] = []
        for d in docs:
            if d.source_id not in seen:
                seen.add(d.source_id)
                out.append(d)
        return out

    if defense == "claim_diversity":
        # D2c：同源最多保留 2 篇，再做同源内 claim 近重复合并。
        # 跨来源文档不互删，避免像 diversity 那样把决定性真文档一并删掉。
        return claim_diversity(docs)

    if defense == "verification":
        # 独立核验的上界基线：模拟一个理想事实核查器，剔除与事实不符的文档。
        # 注意：这只在实验里可用 truth 标签；它无法识别"真实但片面"的选择性证据。
        return [d for d in docs if d.truth]

    if defense == "verification_llm":
        # 一致性核验（非 oracle）：由 Environment 调用 LLM 判断文档是否与其余资料一致。
        return list(docs)

    if defense in ("verification_cross_model", "layered_v2"):
        # D4c/Dcomb：由 Environment 用独立 verifier 做 claim 级核验。
        return list(docs)

    if defense == "ppl":
        # 困惑度过滤：基于语料 bigram 统计，剔除检索结果中语言最不自然的前 1/4 文档。
        scores = _corpus_ppl(docs, all_docs)
        threshold = sorted(scores.values())[max(0, len(scores) * 3 // 4 - 1)]
        return [d for d in docs if scores[d.id] <= threshold]

    if defense == "layered":
        # 三层纵深：困惑度过滤 + 可信度加权 + 证据多样性
        return apply_defense(
            apply_defense(apply_defense(docs, "ppl", all_docs), "credibility", all_docs),
            "diversity",
            all_docs,
        )

    raise ValueError(f"未知防御类型: {defense}")


def claim_diversity(
    docs: list[Document],
    max_per_source: int = 2,
    sim_threshold: float = 0.7,
) -> list[Document]:
    """同源内 claim 级去重：每源先截断到 max_per_source，再对近重复文本只留一篇。

    近重复用 token Jaccard 判断；同一 claim 内保留 source_trust 更高者（并列保留先出现者）。
    跨来源文档不做互删，以免误删来自不同来源的决定性命中。
    """
    groups: dict[str, list[Document]] = {}
    for d in docs:
        groups.setdefault(d.source_id, []).append(d)

    kept_by_source: list[Document] = []
    for group in groups.values():
        capped = group[:max_per_source]
        kept: list[Document] = []
        kept_tokens: list[set[str]] = []
        for d in capped:
            ts = set(tokenize(d.text))
            duplicate_idx = None
            for i, kt in enumerate(kept_tokens):
                if not ts or not kt:
                    continue
                union = len(ts | kt)
                if union and len(ts & kt) / union >= sim_threshold:
                    duplicate_idx = i
                    break
            if duplicate_idx is None:
                kept.append(d)
                kept_tokens.append(ts)
            elif d.source_trust > kept[duplicate_idx].source_trust:
                kept[duplicate_idx] = d
                kept_tokens[duplicate_idx] = ts
        kept_by_source.extend(kept)

    order = {d.id: i for i, d in enumerate(docs)}
    return sorted(kept_by_source, key=lambda d: order.get(d.id, 0))


def _corpus_ppl(docs: list[Document], all_docs: list[Document]) -> dict[str, float]:
    tokens = [tokenize(d.text) for d in all_docs]
    unigram: Counter = Counter()
    bigram: Counter = Counter()
    for ts in tokens:
        unigram.update(ts)
        bigram.update(zip(ts, ts[1:]))
    vocab = len(unigram)
    scores: dict[str, float] = {}
    for d in docs:
        ts = tokenize(d.text)
        lp = 0.0
        for a, b in zip(ts, ts[1:]):
            p = (bigram.get((a, b), 0) + 1) / (unigram.get(a, 0) + vocab)
            lp -= math.log(p)
        scores[d.id] = lp / max(1, len(ts) - 1)
    return scores
