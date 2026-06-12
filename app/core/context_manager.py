"""上下文窗口管理 — Token 计数 + 自动摘要压缩 + 滑动窗口裁剪"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, AIMessage

logger = logging.getLogger(__name__)

# 默认上限设为 qwen3.6-plus 上下文窗口 (128k) 的 75%
DEFAULT_MAX_TOKENS = 96_000

# 保留最近 N 轮完整对话
KEEP_RECENT_ROUNDS = 3

# 摘要压缩触发阈值（token 使用率）
SUMMARIZE_THRESHOLD = 0.75


class ContextWindowManager:
    """管理对话上下文窗口，防止超出 LLM token 限制

    策略：
    1. 滑动窗口 — 保留最近 KEEP_RECENT_ROUNDS 轮完整对话
    2. 摘要压缩 — 对更早的消息用 LLM 压缩为摘要
    3. 兜底裁剪 — 压缩后仍超限时，仅保留最近消息
    """

    def __init__(self, max_tokens: int = DEFAULT_MAX_TOKENS, llm=None):
        self.max_tokens = max_tokens
        self.llm = llm

    def fit(
        self,
        messages: list[dict],
        new_question: str,
        context: str = "",
    ) -> tuple[list[dict], str]:
        """确保消息列表 + 新问题 + 上下文不超 max_tokens

        Returns:
            (trimmed_messages, compression_summary)
        """
        if not messages:
            return [], ""

        total_tokens = self._count_tokens(messages) + self._count_text(new_question) + self._count_text(context)

        if total_tokens <= self.max_tokens * SUMMARIZE_THRESHOLD:
            return messages, ""

        logger.info(
            "context window exceeded: %d tokens > %.0f%% of %d, compressing...",
            total_tokens, SUMMARIZE_THRESHOLD * 100, self.max_tokens,
        )

        # 策略1: 滑动窗口
        trimmed = self._sliding_window(messages)

        # 策略2: 摘要压缩
        if self.llm:
            older = messages[:-KEEP_RECENT_ROUNDS * 2]  # 每轮 = 2 条消息
            if older:
                summary = self._summarize(older)
                trimmed = self._sliding_window(messages)
                if summary:
                    # 插入摘要到系统消息
                    trimmed.insert(0, {
                        "role": "system",
                        "content": f"[对话历史摘要] {summary}",
                    })

        # 策略3: 兜底裁剪
        while self._count_tokens(trimmed) + self._count_text(new_question) > self.max_tokens * 0.9:
            if len(trimmed) <= 2:
                break
            trimmed = trimmed[2:]  # 去掉最旧一轮

        return trimmed, ""

    def _sliding_window(self, messages: list[dict]) -> list[dict]:
        """滑动窗口：保留最近 N 轮"""
        keep_count = KEEP_RECENT_ROUNDS * 2  # 每轮 = user + assistant
        if len(messages) <= keep_count:
            return list(messages)
        return list(messages[-keep_count:])

    def _summarize(self, messages: list[dict]) -> str:
        """用 LLM 压缩历史消息为摘要"""
        if not self.llm:
            return ""

        history_text = ""
        for msg in messages:
            role = "用户" if msg.get("role") == "user" else "助手"
            content = str(msg.get("content", ""))[:500]
            history_text += f"{role}: {content}\n"

        prompt = (
            "请用 2-5 句话总结以下对话历史的核心内容和关键信息：\n\n"
            f"{history_text}\n\n"
            "总结："
        )

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            summary = response.content if hasattr(response, "content") else str(response)
            logger.info("context compressed: %d messages → summary (%d chars)", len(messages), len(summary))
            return summary.strip()
        except Exception as exc:
            logger.warning("context summarization failed: %s", exc)
            return ""

    @staticmethod
    def _count_tokens(messages: list[dict]) -> int:
        """估算 token 数（4 字符 ≈ 1 token，中文粗略估算）"""
        total = 0
        for msg in messages:
            content = str(msg.get("content", ""))
            total += len(content) // 3  # 中文约 3 字符/token
        return total

    @staticmethod
    def _count_text(text: str) -> int:
        return len(text) // 3
