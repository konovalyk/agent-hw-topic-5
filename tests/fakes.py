"""Підставна модель: Plan, ReplanDecision і виклики інструментів без мережі."""

from __future__ import annotations

from langchain_core.messages import AIMessage


class ScriptedLLM:
    """Віддає готові структури і виклики інструментів у порядку черги."""

    def __init__(self, plans: list, decisions: list, messages: list):
        self.plans = list(plans)
        self.decisions = list(decisions)
        self.messages = list(messages)
        self.prompts: list = []
        self.structured: list[tuple[str, object]] = []

    def with_structured_output(self, schema, **kwargs):
        parent = self

        class Bound:
            def invoke(self, messages):
                parent.prompts.append(messages)
                parent.structured.append((schema.__name__, messages))
                if schema.__name__ == "Plan":
                    return parent.plans.pop(0)
                if schema.__name__ == "ReplanDecision":
                    return parent.decisions.pop(0)
                raise AssertionError(f"Неочікувана схема {schema}")

        return Bound()

    def bind_tools(self, tools):
        parent = self

        class Bound:
            def invoke(self, prompt):
                parent.prompts.append(prompt)
                return parent.messages.pop(0)

        return Bound()


def tool_message(name: str, args: dict, call_id: str = "call-1", thought: str = "") -> AIMessage:
    return AIMessage(
        content=thought,
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def final_message(text: str) -> AIMessage:
    return AIMessage(content=text)
