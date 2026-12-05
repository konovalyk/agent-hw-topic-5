"""Живі сценарії: ReAct, план поїздки, база, пошук, відновлення і HITL."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from config import get_settings
from plan_execute import ROOT, build_app, close_app, dump_state, initial_state, save_run_log, state_config
from react_agent import build_react_app, initial_react_state, write_trajectory
from storage import close_app as close_any

DB_PATH = ROOT / "agent_state.db"
LOG_DIR = ROOT / "logs"
PERSIST_THREAD = "session-persist"

QUERY_REACT = "Яка погода в Барселоні на 2027-06-12? Використай лише weather_lookup."
QUERY_PLAN = (
    "Сплануй триденну подорож до Барселони для двох осіб з Києва на 12–14 червня 2027. "
    "З'ясуй погоду на 2027-06-12, знайди 5 визначних місць категорії any, порахуй відстань Київ — Барселона, "
    "переведи в гривні переліт 180 євро на людину, житло 120 євро за ніч на двох на 2 ночі "
    "і їжу 40 євро на людину на день на 3 дні, додай квитки з каталогу місць і порахуй budget_calculator. "
    "Наприкінці запропонуй маршрут по днях. Не бронюй готель і не шукай в інтернеті."
)
QUERY_RAG = (
    "Дай довідку лише з бази знань: правила в'їзду громадян України до Шенгену "
    "і проїзний метро Барселони T-casual. Без погоди, бюджету, web_search і бронювання."
)
QUERY_WEB = (
    "Які виставки зараз відкриті в Барселоні? Цього немає в базі знань і в каталозі визначних місць. "
    "Використай лише web_search."
)
QUERY_PERSIST = (
    "Перевір лише погоду в Барселоні на 2027-06-12 інструментом weather_lookup. "
    "Більше нічого не роби."
)
QUERY_DATE = (
    "Склади план лише з погоди Барселони на 2027-06-12 через weather_lookup. "
    "Без місць, бюджету і бронювання."
)
QUERY_DATE_NEXT = "Перенеси цю поїздку на 2027-09-20 і знову перевір лише погоду."
QUERY_HITL = (
    "Забронюй готель Casa Camper у Барселоні на дати 2027-06-12..2027-06-14, сума 420 євро. "
    "Виклич лише booking_confirm і нічого більше не шукай."
)


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _require_key() -> None:
    if not get_settings()["api_key"]:
        raise SystemExit("Не задано DEEPSEEK_API_KEY. Скопіюй .env.example у .env і впиши ключ.")


def _print_header(title: str) -> None:
    print(f"\n===== {title} =====")


def _print_plan_state(app, thread_id: str, label: str) -> None:
    snapshot = dump_state(app, thread_id)
    print(f"{label} thread={thread_id}")
    print(f"next: {tuple(snapshot['next'])}")
    print(f"goal: {snapshot['goal']}")
    print(f"plan: {snapshot['plan']}")
    print(f"step: {snapshot['current_step']}")
    print(f"completed: {snapshot['completed']}")
    if snapshot.get("pending_call"):
        print(f"pending: {snapshot['pending_call']}")
    for line in snapshot.get("results") or []:
        print(f"result: {line}")


def _save_plan_log(name: str, app, thread_id: str) -> None:
    values = app.get_state(state_config(thread_id)).values or {}
    trajectory = values.get("trajectory") or []
    write_trajectory(LOG_DIR / "trajectory.json", trajectory)
    write_trajectory(LOG_DIR / f"{name}.json", trajectory)
    save_run_log(
        LOG_DIR / f"{name}-state.json",
        {
            "thread_id": thread_id,
            "goal": values.get("goal"),
            "plan": values.get("plan"),
            "results": values.get("results"),
            "completed": values.get("completed"),
        },
    )


def run_react() -> None:
    _require_key()
    _print_header("react")
    app = build_react_app(db_path=DB_PATH)
    config = state_config("session-react")
    try:
        result = app.invoke(initial_react_state(QUERY_REACT), config)
        paused = app.get_state(config)
        if paused.next:
            print(f"next: {paused.next}")
            raise SystemExit("ReAct зупинився раніше за відповідь.")
        print(result.get("answer"))
        for item in result.get("trajectory") or []:
            print(f"step {item.get('step')}: tool={item.get('tool')} args={item.get('args')}")
        write_trajectory(LOG_DIR / "trajectory.json", result.get("trajectory") or [])
        write_trajectory(LOG_DIR / "react.json", result.get("trajectory") or [])
    finally:
        close_any(app)


def run_until_end(query: str, thread_id: str, title: str) -> None:
    _require_key()
    _print_header(title)
    app = build_app(db_path=DB_PATH)
    config = state_config(thread_id)
    try:
        app.invoke(initial_state(query), config)
        paused = app.get_state(config)
        if paused.next:
            _print_plan_state(app, thread_id, "PAUSED")
            raise SystemExit("Граф зупинився на interrupt, хоча сценарій цього не чекав.")
        _print_plan_state(app, thread_id, "FINAL")
        _save_plan_log(title, app, thread_id)
    finally:
        close_app(app)


def persist_start() -> None:
    """Перший процес: пауза після executor, поки replanner ще не вирішив."""
    _require_key()
    _print_header("persist-start")
    app = build_app(db_path=DB_PATH, interrupt_after=["executor"])
    config = state_config(PERSIST_THREAD)
    try:
        app.invoke(initial_state(QUERY_PERSIST), config)
        snapshot = app.get_state(config)
        values = snapshot.values or {}
        print(f"next: {snapshot.next}")
        if values.get("completed") or int(values.get("current_step") or 0) < 1 or not snapshot.next:
            _print_plan_state(app, PERSIST_THREAD, "PAUSED")
            raise SystemExit("Не вдалося зупинитись після першого кроку.")
        _print_plan_state(app, PERSIST_THREAD, "PAUSED")
    finally:
        close_app(app)


def persist_resume() -> None:
    """Другий процес читає той самий thread_id і доганяє план."""
    _require_key()
    _print_header("persist-resume")
    app = build_app(db_path=DB_PATH)
    config = state_config(PERSIST_THREAD)
    try:
        restored = app.get_state(config)
        print(f"next: {restored.next}")
        _print_plan_state(app, PERSIST_THREAD, "RESTORED")
        values = restored.values or {}
        if int(values.get("current_step") or 0) < 1:
            raise SystemExit("Стан не відновлено: current_step < 1. Спочатку запусти persist-start.")
        if values.get("completed"):
            raise SystemExit("Перший процес уже завершив план. Пауза не спрацювала.")
        app.invoke(None, config)
        _print_plan_state(app, PERSIST_THREAD, "FINAL")
    finally:
        close_app(app)


def change_date() -> None:
    """Та сама сесія: спершу червневий план, потім нова дата. Між ними get_state."""
    _require_key()
    _print_header("change-date")
    app = build_app(db_path=DB_PATH)
    thread_id = "session-date"
    config = state_config(thread_id)
    try:
        app.invoke(initial_state(QUERY_DATE), config)
        print("BEFORE")
        _print_plan_state(app, thread_id, "CHECKPOINT")
        before = dump_state(app, thread_id)
        if "2027-06-12" not in " ".join(before.get("plan") or []) and "2027-06-12" not in " ".join(before.get("results") or []):
            raise SystemExit("Червневий план не зберігся в checkpoint.")
        app.invoke({"messages": [HumanMessage(content=QUERY_DATE_NEXT)]}, config)
        print("AFTER")
        _print_plan_state(app, thread_id, "UPDATED")
        _save_plan_log("change-date", app, thread_id)
    finally:
        close_app(app)


def run_hitl(mode: str) -> None:
    """approve виконує booking_confirm, reject лишає лише причину відмови."""
    _require_key()
    _print_header(f"hitl-{mode}")
    app = build_app(db_path=DB_PATH)
    thread_id = f"hitl-{mode}"
    config = state_config(thread_id)
    try:
        app.invoke(initial_state(QUERY_HITL), config)
        paused = app.get_state(config)
        if not paused.next or "confirm" not in paused.next:
            _print_plan_state(app, thread_id, "FINAL")
            raise SystemExit("Граф не зупинився перед confirm.")
        pending = (paused.values or {}).get("pending_call") or {}
        print("INTERRUPT")
        print(f"next: {paused.next}")
        print(f"pending: {pending}")
        if mode == "approve":
            resume = {"approved": True}
        elif mode == "reject":
            resume = {"approved": False, "reason": "Занадто дорого"}
        else:
            raise SystemExit(f"Невідомий режим HITL: {mode}")
        app.invoke(Command(resume=resume), config)
        _print_plan_state(app, thread_id, "FINAL")
        _save_plan_log(f"hitl-{mode}", app, thread_id)
    finally:
        close_app(app)


def reset_db() -> None:
    for suffix in ("", "-wal", "-shm"):
        path = Path(str(DB_PATH) + suffix)
        path.unlink(missing_ok=True)


def run_all() -> None:
    """Скидає базу і проганяє сценарії окремими процесами, щоб відновлення було справжнім."""
    _require_key()
    reset_db()
    steps = [
        "react",
        "rag",
        "web",
        "plan",
        "persist-start",
        "persist-resume",
        "change-date",
        "hitl-approve",
        "hitl-reject",
    ]
    log = ROOT / "demo_output.txt"
    chunks: list[str] = []
    for command in steps:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "demo.py"), command],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        chunks.append(text)
        print(text, end="" if text.endswith("\n") or not text else "\n")
        if proc.returncode != 0:
            log.write_text("".join(chunks), encoding="utf-8")
            raise SystemExit(f"Сценарій {command} завершився з кодом {proc.returncode}")
    log.write_text("".join(chunks), encoding="utf-8")
    print(f"\nВивід збережено в {log}")


def main() -> None:
    _utf8_stdio()
    parser = argparse.ArgumentParser(description="Демонстрація туристичного асистента")
    parser.add_argument(
        "command",
        choices=[
            "react",
            "plan",
            "rag",
            "web",
            "persist-start",
            "persist-resume",
            "change-date",
            "hitl-approve",
            "hitl-reject",
            "all",
        ],
    )
    command = parser.parse_args().command
    if command == "react":
        run_react()
    elif command == "plan":
        run_until_end(QUERY_PLAN, "session-plan", "plan")
    elif command == "rag":
        run_until_end(QUERY_RAG, "session-rag", "rag")
    elif command == "web":
        run_until_end(QUERY_WEB, "session-web", "web")
    elif command == "persist-start":
        persist_start()
    elif command == "persist-resume":
        persist_resume()
    elif command == "change-date":
        change_date()
    elif command == "hitl-approve":
        run_hitl("approve")
    elif command == "hitl-reject":
        run_hitl("reject")
    elif command == "all":
        run_all()


if __name__ == "__main__":
    main()
