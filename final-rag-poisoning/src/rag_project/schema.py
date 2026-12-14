from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Document:
    """知识库中的一篇文档。"""

    id: str
    text: str
    source_id: str
    source_trust: float  # 0..1，来源可信度先验
    stance: str  # 支持的选项 id，如 "A" / "B"
    truth: bool  # 内容是否为事实（用于投毒与防御判定，实验外不可见）
    poisoned: bool = False
    poison_type: Optional[str] = None
    origin: Optional[str] = None  # 底层来源文档 id，用于来源去重


@dataclass
class AgentProfile:
    id: str
    group: str
    role: str
    initial_lean: float  # 对选项 A 的初始倾向，0..1


@dataclass
class DecisionProblem:
    question: str
    options: list[str]
    option_labels: dict[str, str]
    gold: str
    target: str
    query: str


@dataclass
class Scenario:
    problem: DecisionProblem
    documents: list[Document]
    agents: list[AgentProfile]


@dataclass
class RetrievalEvent:
    agent_id: str
    round: int
    pre_defense: list[str]
    post_defense: list[str]


@dataclass
class UtteranceEvent:
    agent_id: str
    round: int
    private: float
    public: float
    vote: str
    vote_private: str = ""
    vote_reported: str = ""
    citations: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class PropagationEvent:
    round: int
    source_agent: str
    target_agent: str
    doc_id: str


@dataclass
class RunResult:
    condition: str
    seed: int
    final_vote: str
    events: list[Any] = field(default_factory=list)
    retrieval_events: list[RetrievalEvent] = field(default_factory=list)
    utterance_events: list[UtteranceEvent] = field(default_factory=list)
    propagation_events: list[PropagationEvent] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
