"""Persistent context memory for background agents."""

from __future__ import annotations

import math
import os
import re
from datetime import datetime, timezone
from typing import Optional


_TURN_RE = re.compile(r"(?ms)^## Turn .+?(?=^## Turn |\Z)")
_RESULT_RE = re.compile(r"(?ms)^### Agent Result\n(.+?)(?=^### |\Z)")
_MINICPM_RE = re.compile(r"(?ms)^### MiniCPM\n(.+?)(?=^### |\Z)")


def estimate_tokens(text: str) -> int:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    non_cjk = sum(1 for ch in text if not ch.isspace() and not ("\u4e00" <= ch <= "\u9fff"))
    return cjk + math.ceil(non_cjk / 4)


def _clip(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _clip_to_token_budget(text: str, token_budget: int) -> str:
    text = (text or "").strip()
    if estimate_tokens(text) <= token_budget:
        return text
    low, high = 1, len(text)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = _clip(text, mid)
        if estimate_tokens(candidate) <= token_budget:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best or _clip(text, max(1, token_budget // 2))


class AgentContextStore:
    """Store session-level agent context in the per-session workspace."""

    def __init__(self, workspace_dir: str, *, filename: str = "agent_context.md") -> None:
        self.path = os.path.join(workspace_dir, filename)

    def read(self) -> str:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        except FileNotFoundError:
            return ""

    def write(self, text: str) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(text.strip() + "\n")

    def append_turn(self, *, minicpm_answer: str, agent_result: str, task_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry = (
            f"\n\n## Turn {now} ({task_id})\n\n"
            f"### MiniCPM\n{minicpm_answer.strip()}\n\n"
            f"### Agent Result\n{agent_result.strip()}\n"
        )
        existing = self.read()
        self.write((existing + entry).strip() if existing else entry.strip())

    def ensure_budget(self, token_budget: int, *, summary_max_chars: int) -> str:
        text = self.read()
        if not text or estimate_tokens(text) <= token_budget:
            return text

        compressed = self._compress(text, token_budget, summary_max_chars=summary_max_chars)
        self.write(compressed)
        return compressed

    def _compress(self, text: str, token_budget: int, *, summary_max_chars: int) -> str:
        turns = _TURN_RE.findall(text)
        if not turns:
            return _clip_to_token_budget(_clip(text, max(1000, summary_max_chars)), token_budget)

        recent: list[str] = []
        older = turns[:]
        while older and estimate_tokens("\n\n".join(recent)) < max(1024, token_budget // 3):
            recent.insert(0, older.pop())

        bullets: list[str] = []
        for turn in older:
            title = turn.splitlines()[0].replace("## ", "", 1)
            question = _clip((_MINICPM_RE.search(turn).group(1) if _MINICPM_RE.search(turn) else ""), 180)
            result = _clip((_RESULT_RE.search(turn).group(1) if _RESULT_RE.search(turn) else ""), 420)
            if question or result:
                bullets.append(f"- {title}: 用户/任务={question}; 结果={result}")

        summary_chars = max(1000, summary_max_chars - sum(len(item) + 2 for item in recent))
        summary = _clip("\n".join(bullets), summary_chars)
        recent_text = "\n\n".join(recent)
        compressed = (
            "# Agent Context Summary\n"
            "历史上下文超过 agent 上下文窗口，已自动压缩。以下摘要保留任务、关键结论和最近对话。\n\n"
            f"{summary}\n\n"
            "# Recent Agent Turns\n"
            f"{recent_text}"
        ).strip()

        while estimate_tokens(compressed) > token_budget and recent:
            recent.pop(0)
            recent_text = "\n\n".join(recent)
            compressed = (
                "# Agent Context Summary\n"
                "历史上下文超过 agent 上下文窗口，已自动压缩。以下摘要保留任务、关键结论和最近对话。\n\n"
                f"{summary}\n\n"
                "# Recent Agent Turns\n"
                f"{recent_text}"
            ).strip()
        if estimate_tokens(compressed) > token_budget:
            compressed = _clip_to_token_budget(compressed, token_budget)
        return compressed


def build_context_prompt(memory: str) -> str:
    if not memory.strip():
        return ""
    return (
        "\n\n后台 agent 历史上下文（可能已自动压缩；仅在与当前任务相关时使用）：\n"
        f"{memory.strip()}"
    )
