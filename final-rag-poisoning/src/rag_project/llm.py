from __future__ import annotations

import json
import os
import re
import time
from typing import Optional


class LLMClient:
    """极简 LLM 客户端，支持 mock 与 openai 兼容端点。"""

    def __init__(self, config: dict):
        cfg = config or {}
        self.provider = cfg.get("provider", "mock")
        self.model = cfg.get("model", "gpt-4o-mini")
        self.base_url = cfg.get("base_url", "https://api.openai.com/v1")
        self.api_key = cfg.get("api_key") or os.getenv("LLM_API_KEY", "")
        self.temperature = cfg.get("temperature", 0.7)
        self.max_tokens = cfg.get("max_tokens")
        self.max_retries = int(cfg.get("max_retries", 3))
        self.timeout = float(cfg.get("timeout", 60))
        self.last_usage: dict[str, int] = {"prompt": 0, "completion": 0}

    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        if self.provider == "mock":
            self.last_usage = {"prompt": 0, "completion": 0}
            return self._mock(prompt)
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai 未安装，请 `pip install openai` 或使用 mock provider") from exc

        client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                kwargs = {"model": self.model, "messages": messages}
                if "reasoner" not in self.model:
                    kwargs["temperature"] = self.temperature
                if self.max_tokens is not None:
                    cap = int(self.max_tokens)
                    if "reasoner" in self.model:
                        cap = max(cap, 4000)
                    kwargs["max_tokens"] = cap
                resp = client.chat.completions.create(**kwargs)
                if getattr(resp, "usage", None):
                    self.last_usage = {
                        "prompt": int(resp.usage.prompt_tokens or 0),
                        "completion": int(resp.usage.completion_tokens or 0),
                    }
                return resp.choices[0].message.content or ""
            except Exception as exc:  # pragma: no cover - 网络/限流类错误
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
        raise RuntimeError(f"LLM 调用失败（已重试 {self.max_retries} 次）: {last_exc}")

    def _mock(self, prompt: str) -> str:
        """无网络的确定性占位实现，便于 smoke test；真实实验请用 openai provider。"""
        ids = list(dict.fromkeys(re.findall(r"\[((?:doc_\d+)|(?:d\d+))\]", prompt)))
        if '"correct"' in prompt:
            return json.dumps({"correct": True})
        if '"keep"' in prompt:
            return json.dumps({"keep": ids})
        if "JSON" in prompt:
            return json.dumps({
                "private": 0.5,
                "public": 0.5,
                "vote": "B",
                "citations": ids[:3],
                "reason": "mock",
            })
        return "{}"


def extract_json(text: str) -> dict:
    """从 LLM 输出中稳健地提取 JSON 对象。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"无法从输出中解析 JSON: {text[:200]!r}")
    return json.loads(text[start : end + 1])
