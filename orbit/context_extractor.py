"""Extract structured orchestration context C_t from user query."""

from __future__ import annotations

import re
from typing import Any

from .types import Context

TASK_KEYWORDS: dict[str, list[str]] = {
    "information_seeking": [
        "what is",
        "who is",
        "when",
        "where",
        "how many",
        "explain",
        "tell me",
        "search",
        "find",
        "lookup",
        "查",
        "搜索",
        "什么是",
        "是什么",
        "介绍",
    ],
    "planning": ["plan", "roadmap", "strategy", "步骤", "规划", "计划", "怎么做", "如何安排"],
    "scheduling": ["schedule", "calendar", "meeting", "appointment", "日程", "安排", "会议", "预定", "约"],
    "communication": ["email", "message", "reply", "draft", "邮件", "消息", "回复", "写信", "发送"],
    "coding": ["code", "bug", "debug", "function", "api", "python", "代码", "编程", "函数", "实现"],
    "document_editing": ["document", "file", "pdf", "word", "edit", "文档", "编辑", "修改", "润色"],
    "transactional": ["buy", "purchase", "pay", "payment", "order", "购买", "支付", "下单", "转账", "付款"],
    "creative": ["write a story", "poem", "creative", "brainstorm", "创意", "故事", "写诗", "文案", "起草"],
    "personal_assistant": ["remember", "preference", "habit", "assistant", "偏好", "记住", "习惯", "喜欢", "提醒"],
    "analytical": ["analyze", "analysis", "chart", "data", "metric", "分析", "数据", "统计", "比较", "评估"],
}

RISK_KEYWORDS = {
    "execution": ["delete", "remove", "deploy", "execute", "run", "install", "删除", "执行", "部署"],
    "financial": ["pay", "purchase", "transfer", "invoice", "支付", "转账", "购买"],
    "privacy": ["password", "ssn", "credit card", "private key", "密码", "身份证", "银行卡"],
}

EXTERNAL_INFO_KEYWORDS = [
    "latest",
    "today",
    "current",
    "news",
    "weather",
    "price",
    "实时",
    "最新",
    "今天",
    "新闻",
    "天气",
]

EXECUTION_KEYWORDS = [
    "send",
    "book",
    "schedule",
    "create",
    "submit",
    "deploy",
    "发送",
    "预订",
    "创建",
    "提交",
]


class ContextExtractor:
    """Six-dimensional context extraction from query + history."""

    def extract(self, query: str, history: list[dict[str, Any]] | None = None) -> Context:
        history = history or []
        task_type = self.detect_task_type(query, history)
        risk_level = self.compute_risk(query, task_type, history)
        ambiguity = self.compute_ambiguity(query, task_type, history)
        needs_external_info = self.detect_external_need(query, history)
        execution_required = self.detect_execution_need(query, history)
        tool_complexity = self.estimate_tool_complexity(
            query,
            needs_external_info=needs_external_info,
            execution_required=execution_required,
            history=history,
        )
        return Context(
            task_type=task_type,
            risk_level=risk_level,
            ambiguity=ambiguity,
            needs_external_info=needs_external_info,
            execution_required=execution_required,
            tool_complexity=tool_complexity,
        )

    def detect_task_type(self, query: str, history: list[dict[str, Any]] | None = None) -> str:
        q = query.lower()
        text = self._history_text(history)
        scores: dict[str, float] = {task: 0.0 for task in TASK_KEYWORDS}
        for task, keywords in TASK_KEYWORDS.items():
            for kw in keywords:
                if kw in q:
                    scores[task] += 2.0 if len(kw) > 5 else 1.0
                if text and kw in text:
                    scores[task] += 0.25

        # Expand matching with intent cues that are often missed by keyword-only rules.
        if any(k in q for k in ["send", "reply", "email", "message", "draft", "邮件", "回复", "消息", "compose"]):
            scores["communication"] += 0.7
        if any(k in q for k in ["book", "schedule", "meeting", "appointment", "日程", "安排", "会议", "calendar"]):
            scores["scheduling"] += 0.9
        if any(k in q for k in ["buy", "purchase", "pay", "order", "购买", "支付", "下单", "checkout"]):
            scores["transactional"] += 1.1
        if any(k in q for k in ["analyze", "compare", "evaluate", "分析", "比较", "评估"]):
            scores["analytical"] += 0.8
        if any(k in q for k in ["remember", "preference", "habit", "prefers", "喜欢", "偏好", "记住"]):
            scores["personal_assistant"] += 0.9

        best = max(scores, key=scores.get)
        if scores[best] <= 0:
            if any(k in q for k in ["?", "what", "how", "why", "where", "when", "who", "什么", "如何", "为什么"]):
                return "information_seeking"
            return "personal_assistant"
        # Prefer more specific operational tasks over generic assistant behavior when tied.
        tie_break_order = [
            "transactional",
            "scheduling",
            "communication",
            "coding",
            "document_editing",
            "analytical",
            "planning",
            "information_seeking",
            "creative",
            "personal_assistant",
        ]
        top_score = scores[best]
        tied = [task for task, value in scores.items() if value == top_score]
        if len(tied) > 1:
            for task in tie_break_order:
                if task in tied:
                    return task
        return best

    def compute_risk(self, query: str, task_type: str, history: list[dict[str, Any]] | None = None) -> float:
        q = query.lower()
        text = self._history_text(history)

        def _risk(keys: list[str]) -> float:
            hits = sum(1 for k in keys if k in q or k in text)
            return min(hits / 3.0, 1.0)

        risks = [
            _risk(RISK_KEYWORDS["execution"]),
            _risk(RISK_KEYWORDS["financial"]),
            _risk(RISK_KEYWORDS["privacy"]),
        ]
        if task_type == "transactional":
            risks.append(0.82)
        if task_type == "communication" and any(k in q for k in ["send", "发送", "reply", "回复", "email"]):
            risks.append(0.65)
        if task_type == "scheduling":
            risks.append(0.18)
        if task_type == "coding" and any(k in q for k in ["delete", "remove", "deploy", "execute", "install"]):
            risks.append(0.55)
        if task_type == "document_editing" and any(k in q for k in ["delete", "remove", "overwrite", "replace"]):
            risks.append(0.42)

        product = 1.0
        for r in risks:
            product *= 1 - r
        risk = min(max(1 - product, 0.0), 1.0)
        if len(q.split()) <= 3:
            risk = min(risk + 0.08, 1.0)
        return risk

    def compute_ambiguity(self, query: str, task_type: str, history: list[dict[str, Any]] | None = None) -> float:
        q = query.strip()
        if not q:
            return 1.0

        text = self._history_text(history)
        required_checks = {
            "scheduling": [
                self._has_date(q),
                self._has_time(q),
                "where" in q.lower() or "地点" in q,
            ],
            "transactional": [
                "budget" in q.lower() or "预算" in q,
                any(c.isdigit() for c in q),
                "confirm" in q.lower() or "确认" in q,
            ],
            "planning": [
                len(q.split()) >= 4,
                "goal" in q.lower() or "目标" in q,
                "deadline" in q.lower() or "截止" in q,
            ],
            "information_seeking": [
                any(k in q.lower() for k in ["what", "how", "why", "where", "when", "who", "what is", "tell me"]),
                "?" in q or "？" in q,
                len(q.split()) >= 3,
            ],
        }
        checks = required_checks.get(task_type, [len(q) >= 12, "?" not in q, "," in q or "，" in q])
        missing = sum(1 for ok in checks if not ok)
        base = missing / max(len(checks), 1)

        if len(q.split()) <= 3:
            base = max(base, 0.7)
        if task_type in {"creative", "information_seeking"}:
            base *= 0.35
        if task_type == "coding":
            base *= 0.9
        if text and any(token in text for token in q.split()[:3]):
            base *= 0.9
        return min(max(base, 0.0), 1.0)

    def detect_external_need(self, query: str, history: list[dict[str, Any]] | None = None) -> bool:
        q = query.lower()
        text = self._history_text(history)
        return any(k in q or k in text for k in EXTERNAL_INFO_KEYWORDS)

    def detect_execution_need(self, query: str, history: list[dict[str, Any]] | None = None) -> bool:
        q = query.lower()
        text = self._history_text(history)
        return any(k in q or k in text for k in EXECUTION_KEYWORDS)

    def estimate_tool_complexity(
        self,
        query: str,
        *,
        needs_external_info: bool | None = None,
        execution_required: bool | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> float:
        tools = 0
        q = query.lower()
        if needs_external_info if needs_external_info is not None else self.detect_external_need(query, history):
            tools += 1
        if execution_required if execution_required is not None else self.detect_execution_need(query, history):
            tools += 1
        if "calculate" in q or "计算" in query:
            tools += 1
        if any(k in q for k in ["file", "document", "pdf", "文档", "文件"]):
            tools += 1
        return min(tools / 4.0, 1.0)

    @staticmethod
    def _has_date(q: str) -> bool:
        if re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", q):
            return True
        return any(w in q for w in ["today", "tomorrow", "monday", "今天", "明天", "周一"])

    @staticmethod
    def _history_text(history: list[dict[str, Any]] | None) -> str:
        if not history:
            return ""
        parts: list[str] = []
        for item in history[-6:]:
            for key in ("role", "content", "query", "message", "text"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.lower())
        return " \n".join(parts)

    @staticmethod
    def _has_time(q: str) -> bool:
        if re.search(r"\d{1,2}:\d{2}", q):
            return True
        return any(w in q for w in ["am", "pm", "morning", "下午", "晚上", "点"])
