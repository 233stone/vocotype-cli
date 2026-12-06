"""文本标点后处理工具。"""

from __future__ import annotations

import re

# 保护代码块与 URL，避免转换代码字面量或链接内的标点
_PROTECTED_SPAN_RE = re.compile(
    r"```[\s\S]*?```"
    r"|~~~[\s\S]*?~~~"
    r"|`[^`\r\n]+`"
    r"|(?:https?://|www\.)[^\s<>\"'\u3000-\u303f\uff00-\uffef\u2018-\u201d\u2026\u2014]+"
)

_CN_TO_EN_TABLE = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "？": "?",
        "！": "!",
        "、": ",",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "［": "[",
        "］": "]",
        "｛": "{",
        "｝": "}",
        "〈": "<",
        "〉": ">",
        "《": "<",
        "》": ">",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "「": '"',
        "」": '"',
        "『": "'",
        "』": "'",
        "＂": '"',
        "＇": "'",
        "．": ".",
        "－": "-",
        "／": "/",
        "～": "~",
        "…": "...",
        "—": "-",
    }
)


def _convert_plain_segment(segment: str) -> str:
    converted = segment.replace("……", "...").replace("——", "--")
    return converted.translate(_CN_TO_EN_TABLE)


def to_english_punctuation(text: str) -> str:
    """将中文全角标点转换为英文半角标点，同时保留代码块与 URL 原文。"""
    if not text:
        return text

    parts: list[str] = []
    last_idx = 0
    for match in _PROTECTED_SPAN_RE.finditer(text):
        start, end = match.span()
        if start > last_idx:
            parts.append(_convert_plain_segment(text[last_idx:start]))
        parts.append(match.group(0))
        last_idx = end

    if last_idx < len(text):
        parts.append(_convert_plain_segment(text[last_idx:]))

    return "".join(parts)


__all__ = ["to_english_punctuation"]
