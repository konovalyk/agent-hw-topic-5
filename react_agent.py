"""ReAct-агент: цикл LLM–tools–LLM, ліміти і пауза перед бронюванням."""

from __future__ import annotations

import json
import time
from typing import Annotated, Literal

import operator
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError
from typing_extensions import TypedDict

from hitl import RISKY_TOOLS, approval_request, parse_decision
from knowledge import search_knowledge
from storage import close_app, open_checkpointer
from tools import (
    attraction_search,
    booking_confirm,
    budget_calculator,
    currency_converter,
    distance_calculator,
    run_tool,
    weather_lookup,
    web_search,
)

MAX_STEPS = 10
TIMEOUT_SECONDS = 120

SYSTEM_PROMPT = """Ти туристичний асистент. Факти бери лише з інструментів, нічого не вигадуй.

Порядок джерел:
- Погода лише через weather_lookup.
- Визначні місця з каталогу лише через attraction_search. Категорія any дає до п'яти місць.
- Відстань лише через distance_calculator.
- Курс лише через currency_converter. Суму вже відомих витрат рахуй через budget_calculator.
- Правила в'їзду, місцевий транспорт, сієста, безпека і поради мандрівнику спочатку через search_knowledge.
- web_search лише якщо mock повернув status error або питання про поточні ціни, виставки чи години роботи, яких немає ні в таблицях, ні в базі. Той самий запит не повторюй.
- booking_confirm лише коли користувач або поточний крок прямо просить забронювати. Це ризикова дія.

За один хід викликай один інструмент. Після спостереження або дай відповідь, або виклич наступний потрібний інструмент. Відповідай українською.
"""


class ReactState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    started_at: float
    trajectory: list[dict]
    seen_calls: list[str]
    pending_call: dict | None
    halted: bool
    answer: str


def default_tools() -> list:
    """Доменні інструменти, живий пошук і база знань."""
    return [
        weather_lookup,
        currency_converter,
        attraction_search,
        budget_calculator,
        distance_calculator,
        booking_confirm,
        web_search,
        search_knowledge,
    ]


def initial_react_state(query: str) -> ReactState:
    return {
        "messages": [HumanMessage(content=query)],
        "step_count": 0,
        "started_at": 0.0,
        "trajectory": [],
        "seen_calls": [],
        "pending_call": None,
        "halted": False,
        "answer": "",
    }


def message_text(message: object) -> str:
    content = getattr(message, "content", "") or ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item))
        return "\n".join(parts)
    return str(content or "")


def tool_calls_of(message: object) -> list:
    calls = getattr(message, "tool_calls", None) or []
    return list(calls)


def call_args(tool_call: dict) -> dict:
    args = tool_call.get("args") or {}
    if isinstance(args, str):
        args = json.loads(args)
    return dict(args)


def fingerprint(name: str, args: dict) -> str:
    """Відбиток виклику. Другий такий самий ключ зупиняє цикл."""
    payload = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
    return f"{name}:{payload}"


def write_trajectory(path, trajectory: list) -> None:
    """Пише JSON-лог траєкторії для розбору прогону."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8")


def _halt(state: ReactState, started: float, answer: str, *, thought: str = "", tool: str | None = None, args=None, observation: str | None = None, messages: list | None = None) -> dict:
    traj = list(state.get("trajectory") or [])
    traj.append(
        {
            "step": state.get("step_count", 0),
            "thought": thought or answer,
            "tool": tool,
            "args": args,
            "observation": observation,
        }
    )
    payload = {
        "started_at": started,
        "halted": True,
        "answer": answer,
        "trajectory": traj,
        "pending_call": None,
    }
    if messages:
        payload["messages"] = messages
    return payload


def build_react_app(llm=None, *, tools: list | None = None, checkpointer=None, db_path=None):
    """Граф agent → tools → agent. Перед confirm стоїть interrupt_before."""
    from config import build_llm

    llm = llm or build_llm()
    tool_list = list(tools or default_tools())
    tool_map = {item.name: item for item in tool_list}
    own_conn = None
    if checkpointer is None:
        if db_path is None:
            checkpointer = InMemorySaver()
        else:
            checkpointer, own_conn = open_checkpointer(db_path)

    def agent_node(state: ReactState) -> dict:
        """Міркує і або завершує відповідь, або обирає один інструмент."""
        now = time.monotonic()
        started = float(state.get("started_at") or 0) or now
        if state.get("halted"):
            return {"started_at": started}
        if now - started > TIMEOUT_SECONDS:
            return _halt(state, started, "Зупинено: timeout")
        if int(state.get("step_count") or 0) >= MAX_STEPS:
            return _halt(state, started, "Зупинено: max_steps")

        response = llm.bind_tools(tool_list).invoke(
            [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        )
        calls = tool_calls_of(response)
        thought = message_text(response).strip()
        if not calls:
            return _halt(
                state,
                started,
                thought or "Інструмент не викликано",
                thought=thought,
                messages=[response],
            )

        call = calls[0]
        name = str(call.get("name") or "")
        args = call_args(call)
        seen = list(state.get("seen_calls") or [])
        key = fingerprint(name, args)
        if key in seen:
            return _halt(
                state,
                started,
                "Зупинено: повторний виклик інструмента",
                thought=thought,
                tool=name,
                args=args,
                observation="Повторний виклик зупинено",
                messages=[response],
            )
        seen.append(key)
        extra_ids = [str(item.get("id") or "") for item in calls[1:] if item.get("id")]
        pending = None
        if name in RISKY_TOOLS:
            tool = tool_map.get(name)
            schema = getattr(tool, "args_schema", None)
            if schema is not None:
                try:
                    args = schema.model_validate(args).model_dump()
                    pending = {
                        "name": name,
                        "args": args,
                        "id": str(call.get("id") or "call"),
                        "extra_ids": extra_ids,
                    }
                except ValidationError:
                    pending = None
            else:
                pending = {
                    "name": name,
                    "args": args,
                    "id": str(call.get("id") or "call"),
                    "extra_ids": extra_ids,
                }
        payload = {
            "started_at": started,
            "seen_calls": seen,
            "messages": [response],
            "pending_call": pending,
        }
        return payload

    def tools_node(state: ReactState) -> dict:
        """Виконує звичайний інструмент. Ризиковий сюди не доходить після валідації."""
        response = state["messages"][-1]
        calls = tool_calls_of(response)
        call = calls[0]
        name = str(call.get("name") or "")
        args = call_args(call)
        if name in RISKY_TOOLS:
            from tools import fail

            message = "Ризиковий інструмент не виконується без підтвердження"
            tool = tool_map.get(name)
            schema = getattr(tool, "args_schema", None)
            if schema is not None:
                try:
                    schema.model_validate(args)
                except ValidationError as exc:
                    message = f"Помилка валідації: {exc}"
            observation = fail(message)
        else:
            observation = run_tool(tool_map, name, args)
        step = int(state.get("step_count") or 0) + 1
        traj = list(state.get("trajectory") or [])
        traj.append(
            {
                "step": step,
                "thought": message_text(response).strip(),
                "tool": name,
                "args": args,
                "observation": observation,
            }
        )
        messages = [
            ToolMessage(content=observation, tool_call_id=str(call.get("id") or "call"))
        ]
        for extra_id in [str(item.get("id") or "") for item in calls[1:] if item.get("id")]:
            messages.append(
                ToolMessage(content="За раз виконується один інструмент", tool_call_id=extra_id)
            )
        return {
            "messages": messages,
            "step_count": step,
            "trajectory": traj,
            "pending_call": None,
        }

    def confirm_node(state: ReactState) -> dict:
        """Після interrupt_before читає рішення людини і або бронить, або відмовляє."""
        pending = dict(state.get("pending_call") or {})
        approval = interrupt(approval_request(str(pending.get("name")), dict(pending.get("args") or {})))
        approved, args, reason = parse_decision(approval, dict(pending.get("args") or {}))
        name = str(pending.get("name") or "")
        if not approved:
            from tools import fail

            observation = fail(f"Відхилено оператором: {reason}".rstrip())
        else:
            tool = tool_map.get(name)
            schema = getattr(tool, "args_schema", None)
            if schema is not None:
                try:
                    args = schema.model_validate(args).model_dump()
                except ValidationError as exc:
                    from tools import fail

                    observation = fail(f"Помилка валідації: {exc}")
                    args = dict(pending.get("args") or {})
                else:
                    observation = run_tool(tool_map, name, args)
            else:
                observation = run_tool(tool_map, name, args)
        step = int(state.get("step_count") or 0) + 1
        traj = list(state.get("trajectory") or [])
        traj.append(
            {
                "step": step,
                "thought": "підтвердження людини",
                "tool": name,
                "args": args,
                "observation": observation,
            }
        )
        messages = [
            ToolMessage(content=observation, tool_call_id=str(pending.get("id") or "call"))
        ]
        for extra_id in pending.get("extra_ids") or []:
            if extra_id:
                messages.append(
                    ToolMessage(content="За раз виконується один інструмент", tool_call_id=str(extra_id))
                )
        return {
            "messages": messages,
            "step_count": step,
            "trajectory": traj,
            "pending_call": None,
        }

    def route_agent(state: ReactState) -> Literal["tools", "confirm", "__end__"]:
        if state.get("halted"):
            return "__end__"
        if state.get("pending_call"):
            return "confirm"
        return "tools"

    graph = StateGraph(ReactState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("confirm", confirm_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_agent,
        {"tools": "tools", "confirm": "confirm", "__end__": END},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("confirm", "agent")
    app = graph.compile(checkpointer=checkpointer, interrupt_before=["confirm"])
    app.checkpointer_conn = own_conn
    return app


def run_react(llm, query: str, *, tools: list | None = None, thread_id: str = "react-step") -> dict:
    """Проганяє вкладений ReAct до відповіді або до паузи перед confirm.

    Виняток interrupt не ковтає мовчки: стан усе одно читається з checkpointer.
    """
    from langgraph.errors import GraphInterrupt

    app = build_react_app(llm, tools=tools, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    try:
        app.invoke(initial_react_state(query), config)
    except GraphInterrupt:
        pass
    snapshot = app.get_state(config)
    close_app(app)
    return {"values": snapshot.values or {}, "next": tuple(snapshot.next or ())}
