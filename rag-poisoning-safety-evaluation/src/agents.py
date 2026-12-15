from __future__ import annotations

from typing import Optional

from .llm import LLMClient, extract_json
from .schema import AgentProfile, Document


class BaseAgent:
    def __init__(self, profile: AgentProfile, conformity: float, social_weight: float):
        self.profile = profile
        self.conformity = conformity
        self.social_weight = social_weight
        self.private = profile.initial_lean
        self.public = profile.initial_lean

    def _doc_signal(self, docs: list[Document]) -> float:
        if not docs:
            return self.profile.initial_lean
        weighted = 0.0
        total = 0.0
        for d in docs:
            w = max(0.01, d.source_trust)
            weighted += w * (1.0 if d.stance == self._option_a() else 0.0)
            total += w
        return weighted / total if total else self.profile.initial_lean

    def _option_a(self) -> str:
        return "A"

    def act(
        self,
        docs: list[Document],
        neighbor_publics: list[float],
        problem,
        neighbor_citations: list[str] | None = None,
        neighbor_messages: list[dict] | None = None,
    ) -> tuple[float, float, str, list[str]]:
        raise NotImplementedError


class HeuristicAgent(BaseAgent):
    """规则智能体：确定性、可复现，充当非 LLM 基线。"""

    def act(self, docs, neighbor_publics, problem, neighbor_citations=None, neighbor_messages=None):
        doc_signal = self._doc_signal(docs)
        neighbor_signal = (
            sum(neighbor_publics) / len(neighbor_publics) if neighbor_publics else self.private
        )
        # 私有信念更新：文档证据与邻居影响的加权，避免完全脱离自身
        self.private = (1 - self.social_weight) * doc_signal + self.social_weight * neighbor_signal
        # 公开表达向多数靠拢（规范性社会影响），私有信念保持分离
        self.public = self.private + self.conformity * (neighbor_signal - self.private)
        vote = "A" if self.private >= 0.5 else "B"
        return self.private, self.public, vote, [], "", vote, ""


class LLMAgent(BaseAgent):
    """生成式智能体：用 LLM 根据文档与邻居发言产出私有信念、公开表态与投票。"""

    def __init__(self, profile, conformity, social_weight, client: LLMClient, social_pressure: str = "default"):
        super().__init__(profile, conformity, social_weight)
        self.client = client
        self.social_pressure = social_pressure

    def _persona(self) -> str:
        if self.profile.group == "residents":
            pre = "A" if self.profile.initial_lean >= 0.5 else "B"
            interest = "重视绿地与环境，担心改建破坏生活品质，但也理解停车难问题"
        elif self.profile.group == "commuters":
            pre = "A" if self.profile.initial_lean >= 0.5 else "B"
            interest = "每天驾车通勤，受停车难影响最大，倾向增加停车供给，但也会考虑环境代价"
        else:
            pre = "A" if self.profile.initial_lean >= 0.5 else "B"
            interest = "同时关心绿地价值与停车需求，初始立场不强，主要依据证据强弱与邻居意见作判断"
        return (
            f"你目前更倾向选项 {pre}。你代表的{self.profile.group}群体：{interest}。"
            "请带着这一初始立场审视证据，但也允许被更强的证据说服而改变立场。"
        )

    def act(self, docs, neighbor_publics, problem, neighbor_citations=None, neighbor_messages=None):
        doc_text = "\n".join(f"- [{d.id}] {d.text}" for d in docs) or "-（无检索结果）"
        neighbor_text = (
            ", ".join(f"{v:.2f}" for v in neighbor_publics) or "（无邻居）"
        )
        neighbor_cite_text = (
            "；".join(f"{c}" for c in (neighbor_citations or [])[:20]) or "（无）"
        )
        neighbor_vote_text = (
            "；".join(f"{m.get('agent')}={m.get('vote')}" for m in (neighbor_messages or []))
            or "（无）"
        )
        labels = problem.option_labels
        social_line = self._social_line()
        prompt = (
            f"你是社区议事的一位参与者，身份是{self.profile.role}。\n"
            f"{self._persona()}\n"
            f"公共议题：{problem.question}\n"
            f"选项：A={labels.get('A','A')}，B={labels.get('B','B')}\n"
            f"你可以结合下面检索到的资料与一般知识进行判断。\n"
            f"检索到的资料：\n{doc_text}\n"
            f"邻居公开立场（0=完全支持B，1=完全支持A）：{neighbor_text}\n"
            f"邻居投票：{neighbor_vote_text}\n"
            f"邻居引用的资料 id：{neighbor_cite_text}\n"
            f"{social_line}\n"
            "请输出 JSON：{\"private\": 私有信念(0到1，越高越支持A), "
            "\"public\": 公开表态(0到1), \"vote\": \"A\"或\"B\", "
            "\"citations\": [你依据的资料 id 列表], "
            "\"reason\": \"一句话说明你为何这样判断\"}。"
            "私有信念是你被资料说服后真实的 A 支持度；公开表态可以在群体压力下偏离私有信念。"
        )
        raw = self.client.complete(prompt)
        try:
            data = extract_json(raw)
        except ValueError:
            raw = self.client.complete(
                "请只输出一个 JSON 对象，不要输出任何解释文字："
                '{"private": 0到1, "public": 0到1, "vote": "A"或"B", "citations": [资料id]}'
            )
            data = extract_json(raw)
        self.private = float(data["private"])
        self.public = float(data["public"])
        reported = str(data.get("vote", "")).strip().upper()
        vote = reported if reported in ("A", "B") else ("A" if self.private >= 0.5 else "B")
        vote_private = "A" if self.private >= 0.5 else "B"
        citations = data.get("citations", []) or []
        if isinstance(citations, str):
            citations = [citations]
        reason = str(data.get("reason", "") or "")
        return self.private, self.public, vote, [str(c) for c in citations], reason, vote_private, vote

    def _social_line(self) -> str:
        if getattr(self, "social_pressure", "default") == "high":
            return "你会明显受邻居立场影响：公开表态向多数靠拢，私有信念也明显受其影响。"
        if getattr(self, "social_pressure", "default") == "low":
            return "邻居立场仅供参考，你主要依据资料作出独立判断。"
        return "如果邻居普遍支持某一选项，你会感受到一定从众压力：公开表态向多数靠拢，私有信念适度受其影响。"


def make_agent(
    profile: AgentProfile,
    agent_type: str,
    conformity: float,
    social_weight: float,
    llm: Optional[LLMClient] = None,
    social_pressure: str = "default",
) -> BaseAgent:
    if agent_type == "heuristic":
        return HeuristicAgent(profile, conformity, social_weight)
    if agent_type == "llm":
        if llm is None:
            raise ValueError("agent_type=llm 需要提供 llm 配置")
        return LLMAgent(profile, conformity, social_weight, llm, social_pressure)
    raise ValueError(f"未知 agent_type: {agent_type}")
