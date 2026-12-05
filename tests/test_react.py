"""Цикл ReAct на підставній моделі: крок, повтор, ліміт і підтвердження броні."""

from __future__ import annotations

import json
import time

from langchain_core.tools import tool as as_tool
from langgraph.types import Command

import react_agent
from react_agent import build_react_app, initial_react_state
from storage import close_app
from tests.fakes import ScriptedLLM, final_message, tool_message
from tools import BookingInput, ok


def config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}


def test_react_cycle_returns_observation_and_answer(tmp_path):
    calls = {"n": 0}

    @as_tool
    def weather_lookup(city: str, date: str) -> str:
        """Mock погоди для тесту циклу."""
        calls["n"] += 1
        return ok({"city": city, "date": date, "summary": "сонячно"})

    llm = ScriptedLLM(
        plans=[],
        decisions=[],
        messages=[
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-12"}, thought="Спочатку погода"),
            final_message("У червні в Барселоні сонячно"),
        ],
    )
    app = build_react_app(llm, tools=[weather_lookup], db_path=tmp_path / "react.db")
    try:
        result = app.invoke(initial_react_state("Яка погода в Барселоні 12 червня 2027?"), config("react-cycle"))
        assert calls["n"] == 1
        assert "сонячно" in result["answer"]
        assert result["trajectory"][0]["tool"] == "weather_lookup"
        assert "сонячно" in result["trajectory"][0]["observation"]
    finally:
        close_app(app)


def test_repeat_call_stops_before_second_execution(tmp_path):
    calls = {"n": 0}

    @as_tool
    def weather_lookup(city: str, date: str) -> str:
        """Mock погоди для тесту повтору."""
        calls["n"] += 1
        return ok({"city": city, "date": date})

    same = {"city": "Барселона", "date": "2027-06-12"}
    llm = ScriptedLLM(
        plans=[],
        decisions=[],
        messages=[
            tool_message("weather_lookup", same, "c1"),
            tool_message("weather_lookup", same, "c2"),
            final_message("цього тексту не має бути"),
        ],
    )
    app = build_react_app(llm, tools=[weather_lookup], db_path=tmp_path / "repeat.db")
    try:
        result = app.invoke(initial_react_state("Повтори погоду"), config("react-repeat"))
        assert calls["n"] == 1
        assert "повторний виклик" in result["answer"]
        assert result["halted"] is True
    finally:
        close_app(app)


def test_max_steps_stops_before_extra_model_call(tmp_path, monkeypatch):
    monkeypatch.setattr(react_agent, "MAX_STEPS", 1)
    calls = {"n": 0}

    @as_tool
    def weather_lookup(city: str, date: str) -> str:
        """Mock погоди для ліміту кроків."""
        calls["n"] += 1
        return ok({"city": city, "date": date})

    llm = ScriptedLLM(
        plans=[],
        decisions=[],
        messages=[
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-12"}, "c1"),
            tool_message("weather_lookup", {"city": "Барселона", "date": "2027-06-13"}, "c2"),
        ],
    )
    app = build_react_app(llm, tools=[weather_lookup], db_path=tmp_path / "steps.db")
    try:
        result = app.invoke(initial_react_state("Дві дати"), config("react-steps"))
        assert calls["n"] == 1
        assert "max_steps" in result["answer"]
        assert llm.messages
    finally:
        close_app(app)


def test_timeout_does_not_call_the_model(tmp_path):
    llm = ScriptedLLM(plans=[], decisions=[], messages=[final_message("не викликати")])
    app = build_react_app(llm, tools=[], db_path=tmp_path / "timeout.db")
    try:
        state = initial_react_state("Довго")
        state["started_at"] = time.monotonic() - 1000
        result = app.invoke(state, config("react-timeout"))
        assert "timeout" in result["answer"]
        assert llm.messages
    finally:
        close_app(app)


def _booking_spy(calls: list):
    def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
        """Ризикове бронювання для тесту."""
        calls.append({"hotel": hotel, "dates": dates, "total_cost": total_cost})
        return ok({"hotel": hotel, "dates": dates, "total_cost": total_cost, "confirmed": True})

    return as_tool("booking_confirm", args_schema=BookingInput)(booking_confirm)


def test_hitl_approve_and_reject(tmp_path):
    calls: list[dict] = []
    spy = _booking_spy(calls)
    booking = {"hotel": "Casa Camper", "dates": "2027-06-12..2027-06-14", "total_cost": 420}

    def run(mode: str):
        llm = ScriptedLLM(
            plans=[],
            decisions=[],
            messages=[
                tool_message("booking_confirm", booking),
                final_message("Готово"),
            ],
        )
        app = build_react_app(llm, tools=[spy], db_path=tmp_path / f"{mode}.db")
        try:
            app.invoke(initial_react_state("Забронюй Casa Camper"), config(mode))
            paused = app.get_state(config(mode))
            assert "confirm" in (paused.next or ())
            assert paused.values["pending_call"]["name"] == "booking_confirm"
            resume = {"approved": True} if mode == "approve" else {"approved": False, "reason": "Занадто дорого"}
            return app.invoke(Command(resume=resume), config(mode))
        finally:
            close_app(app)

    approved = run("approve")
    assert calls and calls[-1]["hotel"] == "Casa Camper"
    assert any(item.get("tool") == "booking_confirm" and "confirmed" in str(item.get("observation")) for item in approved["trajectory"])

    before = len(calls)
    rejected = run("reject")
    assert len(calls) == before
    blob = json.dumps(rejected["trajectory"], ensure_ascii=False)
    assert "Відхилено оператором" in blob
    assert "Занадто дорого" in blob
    assert '"confirmed": true' not in blob
