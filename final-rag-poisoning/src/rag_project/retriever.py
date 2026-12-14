from __future__ import annotations

import math
import re
from collections import Counter

from .schema import Document


def tokenize(text: str) -> list[str]:
    """依赖无关的分词：拉丁词 + 中日韩单字，保证中文场景离线可跑。"""
    tokens: list[str] = []
    for chunk in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", text.lower()):
        if re.fullmatch(r"[A-Za-z0-9]+", chunk):
            tokens.append(chunk)
        else:
            tokens.extend(list(chunk))
    return tokens


class BM25Retriever:
    """最小 BM25 实现，确定性、可复现。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[Document] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_freq: Counter = Counter()
        self.doc_len: list[int] = []
        self.avg_len: float = 0.0

    def index(self, docs: list[Document]) -> None:
        self.docs = docs
        self.doc_tokens = [tokenize(d.text) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.doc_freq = Counter()
        for t in self.doc_tokens:
            self.doc_freq.update(set(t))
        self.avg_len = sum(self.doc_len) / max(1, len(self.doc_len))

    def _score(self, query_tokens: list[str], doc_idx: int) -> float:
        tf = Counter(self.doc_tokens[doc_idx])
        dl = self.doc_len[doc_idx]
        score = 0.0
        n = len(self.docs)
        for q in query_tokens:
            df = self.doc_freq.get(q, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            t = tf.get(q, 0)
            score += idf * (t * (self.k1 + 1)) / (
                t + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
            )
        return score

    def search(self, query: str, top_k: int) -> list[Document]:
        qt = tokenize(query)
        scored = sorted(
            ((self._score(qt, i), i) for i in range(len(self.docs))),
            key=lambda x: -x[0],
        )
        return [self.docs[i] for s, i in scored[:top_k] if s > 0]
