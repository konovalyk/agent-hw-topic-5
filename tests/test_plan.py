"""Plan-and-Execute на підставній моделі: крок, відновлення, зміна дати, HITL."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool as as_tool
from langgraph.types import Command

from plan_execute import Plan, ReplanDecision, build_app, initial_state, state_config
from storage import close_app
from tests.fakes import ScriptedLLM, final_message, tool_message
from tools import BookingInput, ok, weather_lookup


def test_planner_executor_finish(tmp_path):
    llm = ScriptedLLM(
        plans=[Plan(goal="погода", steps=["weather_lookup Барселона 2027-06-12"])],
        decisions=[],
        messages=[
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-12"}),
            final_message("12 червня тепло"),
        ],
    )
    app = build_app(llm, db_path=tmp_path / "plan.db", tools=[weather_lookup])
    try:
        result = app.invoke(initial_state("Яка погода?"), state_config("plan-finish"))
        assert result["completed"] is True
        assert result["current_step"] == 1
        assert "тепло" in result["results"][0]
        assert "summer" in result["results"][0]
    finally:
        close_app(app)


def test_replan_keeps_finished_steps(tmp_path):
    llm = ScriptedLLM(
        plans=[Plan(goal="два кроки", steps=["Погода", "Бронь"])],
        decisions=[
            ReplanDecision(action="replan", updated_steps=["Лише відстань"], reasoning="бронь не потрібна")
        ],
        messages=[
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-12"}),
            final_message("тепло"),
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-09-20"}),
            final_message("вересень"),
        ],
    )
    app = build_app(llm, db_path=tmp_path / "replan.db", tools=[weather_lookup])
    try:
        result = app.invoke(initial_state("План"), state_config("replan"))
        assert result["plan"][0] == "Погода"
        assert result["plan"][1] == "Лише відстань"
        assert result["replan_count"] == 1
        assert result["completed"] is True
    finally:
        close_app(app)


def test_pause_after_executor_survives_new_connection(tmp_path):
    db = tmp_path / "pause.db"
    llm = ScriptedLLM(
        plans=[Plan(goal="пауза", steps=["Погода Барселона"])],
        decisions=[],
        messages=[
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-12"}),
            final_message("тепло"),
        ],
    )
    app = build_app(llm, db_path=db, tools=[weather_lookup], interrupt_after=["executor"])
    try:
        app.invoke(initial_state("Зупинись після кроку"), state_config("pause"))
        paused = app.get_state(state_config("pause"))
        assert paused.values["current_step"] == 1
        assert paused.values["completed"] is False
        assert paused.next
        assert "replanner" in paused.next
    finally:
        close_app(app)

    resumed = build_app(llm, db_path=db, tools=[weather_lookup])
    try:
        restored = resumed.get_state(state_config("pause"))
        assert restored.values["current_step"] == 1
        assert restored.values["completed"] is False
        result = resumed.invoke(None, state_config("pause"))
        assert result["completed"] is True
        assert result["goal"] == "пауза"
    finally:
        close_app(resumed)


def test_change_date_uses_checkpoint_context(tmp_path):
    llm = ScriptedLLM(
        plans=[
            Plan(goal="червень", steps=["weather_lookup 2027-06-12"]),
            Plan(goal="вересень", steps=["weather_lookup 2027-09-20"]),
        ],
        decisions=[],
        messages=[
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-12"}),
            final_message("Погода на 2027-06-12: тепло"),
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-09-20"}),
            final_message("Погода на 2027-09-20: тепліше за літо"),
        ],
    )
    app = build_app(llm, db_path=tmp_path / "date.db", tools=[weather_lookup])
    thread = state_config("change-date")
    try:
        first = app.invoke(initial_state("Погода на 12 червня 2027"), thread)
        assert first["completed"] is True
        assert "2027-06-12" in first["results"][0]
        snapshot = app.get_state(thread)
        assert snapshot.values["plan"] == ["weather_lookup 2027-06-12"]
        second = app.invoke(
            {"messages": [HumanMessage(content="Перенеси поїздку на 20 вересня 2026")]},
            thread,
        )
        plan_prompts = [messages for name, messages in llm.structured if name == "Plan"]
        blob = json.dumps(plan_prompts[1], ensure_ascii=False, default=str)
        assert "Попередні результати" in blob
        assert "2027-06-12" in blob
        assert second["plan"] == ["weather_lookup 2027-09-20"]
        assert "2027-09-20" in second["results"][0]
    finally:
        close_app(app)


def test_hitl_approve_and_reject(tmp_path):
    calls: list[dict] = []

    def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
        """Ризикове бронювання для тесту плану."""
        calls.append({"hotel": hotel, "dates": dates, "total_cost": total_cost})
        return ok({"hotel": hotel, "dates": dates, "total_cost": total_cost, "confirmed": True})

    spy = as_tool("booking_confirm", args_schema=BookingInput)(booking_confirm)
    booking = {"hotel": "Casa Camper", "dates": "2027-06-12..2027-06-14", "total_cost": 420}

    def run(mode: str):
        llm = ScriptedLLM(
            plans=[Plan(goal="бронь", steps=["booking_confirm Casa Camper"])],
            decisions=[],
            messages=[tool_message("booking_confirm", booking)],
        )
        app = build_app(llm, db_path=tmp_path / f"{mode}.db", tools=[spy])
        try:
            app.invoke(initial_state("Забронюй"), state_config(mode))
            paused = app.get_state(state_config(mode))
            assert "confirm" in (paused.next or ())
            resume = {"approved": True} if mode == "approve" else {"approved": False, "reason": "Занадто дорого"}
            return app.invoke(Command(resume=resume), state_config(mode))
        finally:
            close_app(app)

    approved = run("approve")
    assert calls[-1]["hotel"] == "Casa Camper"
    assert any("confirmed" in line for line in approved["results"])

    before = len(calls)
    rejected = run("reject")
    assert len(calls) == before
    joined = "\n".join(rejected["results"])
    assert "Відхилено оператором" in joined
    assert "Занадто дорого" in joined
    assert "confirmed" not in joined


def test_invalid_booking_does_not_interrupt(tmp_path):
    llm = ScriptedLLM(
        plans=[Plan(goal="зламана бронь", steps=["booking_confirm з нулем"])],
        decisions=[],
        messages=[
            tool_message(
                "booking_confirm",
                {"hotel": "Готель", "dates": "2027-06-12", "total_cost": 0},
            ),
            final_message("Бронь не пройшла перевірку"),
        ],
    )
    app = build_app(llm, db_path=tmp_path / "bad.db")
    try:
        result = app.invoke(initial_state("Забронюй невалідно"), state_config("bad-book"))
        assert result["completed"] is True
        assert "confirm" not in (app.get_state(state_config("bad-book")).next or ())
        assert any("Помилка валідації" in line for line in result["results"])
        assert not any("confirmed" in line for line in result["results"])
    finally:
        close_app(app)
