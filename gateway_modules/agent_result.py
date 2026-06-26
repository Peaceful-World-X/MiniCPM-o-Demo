"""Helpers for presenting background agent results."""

from __future__ import annotations

import re


_META_RESULT_PATTERNS = (
    re.compile(r"^(?:我会|我将|我来|我需要|先|接下来)[^。！？\n]*(?:MiniCPM|真实意图|调用|查询|核验|工具|接口|可用结果|转述|处理)[^。！？\n]*[。！？]\s*"),
    re.compile(r"^(?:正在|开始|准备|优先)[^。！？\n]*(?:查询|核验|调用|使用|接口|实时|数据|处理)[^。！？\n]*[。！？]\s*"),
    re.compile(r"^内置[^。！？\n]*(?:没有返回有效结果|不可用)[^。！？\n]*[。！？]\s*"),
    re.compile(r"^我改用[^。！？\n]*[。！？]\s*"),
)


def clean_agent_result(text: str) -> str:
    original = (text or "").strip()
    cleaned = original
    for _ in range(6):
        before = cleaned
        for pattern in _META_RESULT_PATTERNS:
            cleaned = pattern.sub("", cleaned, count=1).lstrip()
        if cleaned == before:
            break
    return cleaned or original
