"""Підтвердження людини перед ризиковим бронюванням."""

from __future__ import annotations

RISKY_TOOLS = {"booking_confirm"}


def approval_request(name: str, args: dict) -> dict:
    """Що показати людині, поки граф стоїть перед вузлом confirm."""
    return {
        "action": name,
        "args": args,
        "message": (
            "Підтвердіть ризикову дію:\n"
            f"Tool: {name}\n"
            f"Параметри: {args}"
        ),
    }


def parse_decision(approval: object, original_args: dict) -> tuple[bool, dict, str]:
    """Розбирає approve і reject.

    Будь-яка відповідь без словника approved вважається відмовою.
    Аргументи інструмента лишаються тими, що запросила модель.
    """
    if not isinstance(approval, dict):
        return False, dict(original_args), "Очікувався словник із полем approved"
    approved = bool(approval.get("approved"))
    reason = str(approval.get("reason") or "").strip()
    return approved, dict(original_args), reason
