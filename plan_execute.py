"""Граф Plan-and-Execute: planner, ReAct-виконавець і replanner."""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError
from typing_extensions import TypedDict

from config import build_llm, invoke_structured
from hitl import RISKY_TOOLS, approval_request, parse_decision
from react_agent import default_tools, message_text, run_react
from storage import close_app, open_checkpointer
from tools import fail, run_tool

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "agent_state.db"
MAX_PLAN_STEPS = 12
MAX_REPLANS = 2

PLANNER_PROMPT = """Склади план для задачі користувача.
Кожен крок, крім останнього маршруту, викликає рівно один інструмент:
- weather_lookup: mock-погода. Аргументи city і date YYYY-MM-DD.
- attraction_search: каталог місць. category any дає до п'яти місць.
- distance_calculator: відстань між містами в км.
- currency_converter: фіксований курс UAH, EUR, USD.
- budget_calculator: сума вже відомих витрат. Спершу конвертуй валюту, якщо суми не в гривнях.
- search_knowledge: правила в'їзду, транспорт, сієста, безпека, поради. Не для погоди і не для списку пам'яток.
- web_search: лише поточні виставки, ціни чи години, яких немає в каталозі і в базі, або якщо mock повернув помилку.
- booking_confirm: незворотне бронювання. Додавай лише якщо прямо просять забронювати.

Правила:
- Від 1 до 10 коротких кроків українською. Кілька конвертацій валюти — окремі кроки. Маршрут по днях лишай останнім, навіть якщо кроків уже багато.
- У кроці назви інструмент і підстав аргументи, які вже є в задачі або в попередніх результатах.
- Якщо просять лише погоду, залиш один крок weather_lookup.
- Якщо просять лише довідку з бази, залиш search_knowledge і не став web_search.
- Якщо просять поточні виставки, залиш web_search і не став search_knowledge.
- Якщо просять лише бронювання, залиш один крок booking_confirm.
- Для повної поїздки не став booking_confirm. Останній крок може бути без інструмента: маршрут по днях із уже зібраних результатів.
- Не ховай умову «якщо дефіцит» всередині одного кроку.
- Якщо є попередні результати і користувач змінює дату, залиш кроки, які залежать від дати (погода), і не повторюй те, що від дати не залежить, якщо результати вже це містять.
"""

EXECUTOR_PROMPT = """Виконай лише поточний крок і зупинись.
Не починай наступні кроки плану. Не вигадуй погоду, ціни, місця і правила.
Аргументи бери з тексту кроку, попередніх результатів і запиту користувача.
Якщо крок просить маршрут без нового інструмента, відповідай текстом за вже зібраними результатами.
Після одного успішного спостереження дай короткий підсумок українською і не викликай інший інструмент.
"""

REPLANNER_PROMPT = """Оціни прогрес і поверни одне рішення.
- continue: наступний крок плану ще потрібен без зміни формулювання.
- replan: заміни лише НЕВИКОНАНІ кроки. updated_steps не містить уже зробленого. Якщо результати показують дефіцит бюджету, а попереду є booking_confirm, action обов'язково replan і без жодного кроку бронювання.
- finish: ціль досягнута, бронювання відхилено або корисної дії більше немає.

Не повторюй виконані кроки. Якщо залишок плану порожній, обирай finish.
Якщо попереду лишився крок маршруту по днях, обирай continue, а не finish.
"""


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(description="Список кроків для досягнення цілі")


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=виконати наступний крок, replan=змінити план, finish=завершити"
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Лише ще не виконані кроки, якщо action=replan",
    )
    reasoning: str = Field(description="Пояснення рішення")


class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool
    replan_count: int
    pending_call: dict | None
    trajectory: list[dict]


def initial_state(query: str) -> PlanExecuteState:
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "replan_count": 0,
        "pending_call": None,
        "trajectory": [],
    }


def user_text(state: PlanExecuteState) -> str:
    """Останнє повідомлення людини. Новий хід сесії не чіпляється за старий запит як єдиний текст."""
    last = ""
    for message in state["messages"]:
        if isinstance(message, HumanMessage):
            last = message_text(message)
    return last


def previous_context(state: PlanExecuteState) -> str:
    """Що вже зібрано в цій сесії. Потрібно, коли користувач змінює дату."""
    if not state.get("results") and not state.get("goal"):
        return ""
    return (
        f"Попередня ціль: {state.get('goal')}\n"
        f"Попередній план: {state.get('plan')}\n"
        f"Попередні результати: {state.get('results')}\n"
    )


def build_app(
    llm=None,
    *,
    db_path: str | Path = DEFAULT_DB,
    tools: list | None = None,
    interrupt_after: list[str] | None = None,
):
    """Збирає граф із файловим SqliteSaver. confirm стоїть за interrupt_before."""
    llm = llm or build_llm()
    tool_list = list(tools or default_tools())
    tool_map = {item.name: item for item in tool_list}
    saver, conn = open_checkpointer(db_path)

    def advance(state: PlanExecuteState, step_idx: int, text: str, *, trajectory: list | None = None) -> dict:
        payload = {
            "current_step": step_idx + 1,
            "results": [*state["results"], f"Крок {step_idx + 1}: {text}"],
            "messages": [AIMessage(content=f"Виконано крок {step_idx + 1}: {text}")],
            "pending_call": None,
            "completed": False,
        }
        if trajectory is not None:
            payload["trajectory"] = trajectory
        return payload

    def planner_node(state: PlanExecuteState) -> dict:
        """Генерує Plan через structured output."""
        task = user_text(state)
        prompt = f"{PLANNER_PROMPT}\n{previous_context(state)}Задача: {task}"
        raw = invoke_structured(llm, Plan, [HumanMessage(content=prompt)])
        plan = raw if isinstance(raw, Plan) else Plan.model_validate(raw)
        if not plan.steps:
            return {
                "goal": plan.goal,
                "plan": [],
                "current_step": 0,
                "results": [],
                "completed": True,
                "pending_call": None,
                "replan_count": 0,
                "messages": [AIMessage(content=f"Ціль: {plan.goal}. План порожній.")],
            }
        return {
            "goal": plan.goal,
            "plan": list(plan.steps),
            "current_step": 0,
            "results": [],
            "completed": False,
            "replan_count": 0,
            "pending_call": None,
            "messages": [AIMessage(content=f"Ціль: {plan.goal}. План: {list(plan.steps)}")],
        }

    def executor_node(state: PlanExecuteState) -> dict:
        """Віддає поточний крок вкладеному ReAct. Бронь виносить на зовнішній confirm."""
        if state.get("completed"):
            return {}
        step_idx = int(state["current_step"])
        plan = state["plan"]
        if step_idx >= len(plan) or step_idx >= MAX_PLAN_STEPS:
            return {"completed": True, "pending_call": None}

        current_step = plan[step_idx]
        prompt = (
            f"{EXECUTOR_PROMPT}\n"
            f"Крок: {current_step}\n"
            f"Попередні результати: {state['results']}\n"
            f"Запит користувача: {user_text(state)}"
        )
        outcome = run_react(llm, prompt, tools=tool_list, thread_id=f"step-{step_idx}")
        values = outcome["values"]
        extra = list(values.get("trajectory") or [])
        merged = [*(state.get("trajectory") or []), *extra]
        if outcome["next"] and "confirm" in outcome["next"]:
            pending = dict(values.get("pending_call") or {})
            pending["step_idx"] = step_idx
            return {
                "pending_call": pending,
                "trajectory": merged,
                "messages": [
                    AIMessage(content=f"Очікує підтвердження {pending.get('name')}: {pending.get('args')}")
                ],
            }
        answer = str(values.get("answer") or "").strip() or "Інструмент не викликано"
        observations = [item.get("observation") for item in extra if item.get("observation")]
        text = answer
        if observations and str(observations[-1]) not in answer:
            text = f"{answer}\nСпостереження: {observations[-1]}"
        return advance(state, step_idx, text, trajectory=merged)

    def confirm_node(state: PlanExecuteState) -> dict:
        """Після interrupt_before виконує або відхиляє booking_confirm."""
        pending = dict(state.get("pending_call") or {})
        name = str(pending.get("name") or "")
        approval = interrupt(approval_request(name, dict(pending.get("args") or {})))
        approved, args, reason = parse_decision(approval, dict(pending.get("args") or {}))
        step_idx = int(pending.get("step_idx", state["current_step"]))
        if name not in RISKY_TOOLS:
            text = fail(f"Невідома ризикова дія: {name}")
        elif not approved:
            text = fail(f"Відхилено оператором: {reason}".rstrip())
        else:
            tool = tool_map.get(name)
            schema = getattr(tool, "args_schema", None)
            if schema is not None:
                try:
                    args = schema.model_validate(args).model_dump()
                except ValidationError as exc:
                    text = fail(f"Помилка валідації: {exc}")
                    args = dict(pending.get("args") or {})
                else:
                    text = run_tool(tool_map, name, args)
            else:
                text = run_tool(tool_map, name, args)
        traj = list(state.get("trajectory") or [])
        traj.append(
            {
                "step": step_idx + 1,
                "thought": "підтвердження людини",
                "tool": name,
                "args": args,
                "observation": text,
            }
        )
        return advance(state, step_idx, text, trajectory=traj)

    def replanner_node(state: PlanExecuteState) -> dict:
        """Вирішує continue, replan або finish. Нові кроки не затирають зроблені."""
        if state.get("completed"):
            return {}
        plan = list(state["plan"])
        step_idx = int(state["current_step"])
        if step_idx >= len(plan):
            return {
                "completed": True,
                "messages": [AIMessage(content="Завершено: кроки плану виконано")],
            }
        if state.get("replan_count", 0) >= MAX_REPLANS:
            return {
                "completed": True,
                "messages": [AIMessage(content="Завершено: досягнуто ліміт перепланувань")],
            }

        remaining = plan[step_idx:]
        prompt = (
            f"{REPLANNER_PROMPT}\n"
            f"Ціль: {state['goal']}\n"
            f"План: {plan}\n"
            f"Виконано кроків: {step_idx}/{len(plan)}\n"
            f"Результати: {state['results']}\n"
            f"Залишилось: {remaining}"
        )
        raw = invoke_structured(llm, ReplanDecision, [HumanMessage(content=prompt)])
        decision = raw if isinstance(raw, ReplanDecision) else ReplanDecision.model_validate(raw)
        if decision.action == "finish":
            return {
                "completed": True,
                "messages": [AIMessage(content=f"Завершено: {decision.reasoning}")],
            }
        if decision.action == "replan" and decision.updated_steps:
            new_plan = [*plan[:step_idx], *decision.updated_steps]
            return {
                "plan": new_plan,
                "current_step": step_idx,
                "replan_count": state.get("replan_count", 0) + 1,
                "messages": [AIMessage(content=f"Новий план: {new_plan}. {decision.reasoning}")],
            }
        return {"messages": [AIMessage(content=f"Продовжуємо: {decision.reasoning}")]}

    def after_executor(state: PlanExecuteState) -> Literal["confirm", "replanner", "__end__"]:
        if state.get("pending_call"):
            return "confirm"
        if state.get("completed"):
            return "__end__"
        return "replanner"

    def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("completed"):
            return "__end__"
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("confirm", confirm_node)
    graph.add_node("replanner", replanner_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges(
        "executor",
        after_executor,
        {"confirm": "confirm", "replanner": "replanner", "__end__": END},
    )
    graph.add_edge("confirm", "replanner")
    graph.add_conditional_edges("replanner", should_end, {"executor": "executor", "__end__": END})
    app = graph.compile(
        checkpointer=saver,
        interrupt_before=["confirm"],
        interrupt_after=interrupt_after or [],
    )
    app.checkpointer_conn = conn
    return app


def state_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}


def dump_state(app, thread_id: str) -> dict:
    """Знімок get_state для демонстрації відновлення."""
    snapshot = app.get_state(state_config(thread_id))
    values = snapshot.values or {}
    return {
        "next": list(snapshot.next or ()),
        "goal": values.get("goal"),
        "plan": values.get("plan"),
        "current_step": values.get("current_step"),
        "completed": values.get("completed"),
        "results": values.get("results"),
        "pending_call": values.get("pending_call"),
    }


def save_run_log(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
