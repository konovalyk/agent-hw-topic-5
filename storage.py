"""Файловий SqliteSaver. З'єднання закриває close_app."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def open_checkpointer(db_path: str | Path):
    """Файл SQLite, не :memory:. Повертає saver і з'єднання."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    if hasattr(saver, "setup"):
        saver.setup()
    return saver, conn


def close_app(app) -> None:
    conn = getattr(app, "checkpointer_conn", None)
    if conn is not None:
        conn.close()
        app.checkpointer_conn = None
