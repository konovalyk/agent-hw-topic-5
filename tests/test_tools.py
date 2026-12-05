"""Інструменти без живої моделі. Пошук у мережу не ходить."""

from __future__ import annotations

import json

import pytest

from knowledge import DOCUMENTS, search_knowledge
from tools import (
    SUMMARY_LIMIT,
    attraction_search,
    budget_calculator,
    currency_converter,
    distance_calculator,
    weather_lookup,
    web_search,
)


def _data(raw: str) -> dict:
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    return payload["data"]


def _error(raw: str) -> str:
    payload = json.loads(raw)
    assert payload["status"] == "error"
    return payload["error"]


def test_currency_converts_eur_to_uah_and_same_code_is_unchanged():
    data = _data(currency_converter.invoke({"amount": 10, "from_currency": "eur", "to_currency": "UAH"}))
    assert data["converted"] == 490.0
    same = _data(currency_converter.invoke({"amount": 10, "from_currency": "USD", "to_currency": "usd"}))
    assert same["converted"] == 10.0


def test_barcelona_any_returns_five_places():
    data = _data(attraction_search.invoke({"city": "Барселона", "category": "any"}))
    assert len(data["places"]) == 5
    assert {item["name"] for item in data["places"]} >= {"Саграда Фамілія", "Ла Бокерія"}


def test_budget_sums_items():
    data = _data(
        budget_calculator.invoke(
            {"items": [{"name": "Квитки", "cost": 100}, {"name": "Їжа", "cost": 50.5}]}
        )
    )
    assert data["total"] == 150.5
    assert data["items"][0]["name"] == "Квитки"


def test_unknown_city_weather_is_error_json():
    message = _error(weather_lookup.invoke({"city": "Атлантида", "date": "2027-06-12"}))
    assert "Атлантида" in message


def test_distance_kyiv_barcelona():
    data = _data(distance_calculator.invoke({"origin": "Київ", "destination": "Барселона"}))
    assert data["distance_km"] == 2690


def test_search_returns_summary_without_page_body(monkeypatch):
    captured = {}

    def fake_post(url, payload, api_key, timeout=45):
        captured["url"] = url
        captured["payload"] = payload
        return 200, {
            "results": [
                {
                    "title": "Виставки Барселони",
                    "url": "https://example.com/show",
                    "summary": "У червні відкрита виставка в Борні.",
                    "date": "2026-06-01",
                    "content": "SECRET_PAGE",
                }
            ]
        }

    monkeypatch.setattr("tools.http_post", fake_post)
    monkeypatch.setattr(
        "tools.get_settings",
        lambda: {"api_key": "test-key", "search_base_url": "https://api.example/v1/tools"},
    )
    data = _data(web_search.invoke({"query": " виставки Барселона ", "count": 1}))
    assert captured["url"].endswith("/search")
    assert captured["payload"]["need_content"] is False
    assert captured["payload"]["query"] == "виставки Барселона"
    assert data[0]["title"] == "Виставки Барселони"
    assert "SECRET_PAGE" not in json.dumps(data, ensure_ascii=False)


def test_search_empty_results_are_not_an_error(monkeypatch):
    monkeypatch.setattr("tools.http_post", lambda *args, **kwargs: (200, {"results": []}))
    monkeypatch.setattr(
        "tools.get_settings",
        lambda: {"api_key": "test-key", "search_base_url": "https://api.example/v1/tools"},
    )
    assert _data(web_search.invoke({"query": "нічого такого", "count": 2})) == []


def test_search_without_key_does_not_call_network(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("мережа не потрібна")

    monkeypatch.setattr("tools.http_post", explode)
    monkeypatch.setattr(
        "tools.get_settings",
        lambda: {"api_key": "", "search_base_url": "https://api.example/v1/tools"},
    )
    message = _error(web_search.invoke({"query": "Барселона", "count": 1}))
    assert "DEEPSEEK_API_KEY" in message


def test_search_retries_429_once(monkeypatch):
    calls = {"n": 0}

    def fake_post(url, payload, api_key, timeout=45):
        calls["n"] += 1
        if calls["n"] == 1:
            return 429, {"error": {"message": "забагато"}}
        return 200, {"results": []}

    monkeypatch.setattr("tools.http_post", fake_post)
    monkeypatch.setattr("tools.time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        "tools.get_settings",
        lambda: {"api_key": "test-key", "search_base_url": "https://api.example/v1/tools"},
    )
    assert _data(web_search.invoke({"query": "Барселона", "count": 1})) == []
    assert calls["n"] == 2


def test_search_clips_long_summary(monkeypatch):
    def fake_post(url, payload, api_key, timeout=30):
        assert timeout == 30
        return 200, {
            "results": [
                {
                    "title": "Довгий опис",
                    "url": "https://example.com/long",
                    "summary": "а" * 2000,
                    "date": None,
                }
            ]
        }

    monkeypatch.setattr("tools.http_post", fake_post)
    monkeypatch.setattr(
        "tools.get_settings",
        lambda: {"api_key": "test-key", "search_base_url": "https://api.example/v1/tools"},
    )
    data = _data(web_search.invoke({"query": "Барселона", "count": 1}))
    assert data[0]["summary"] == ("а" * SUMMARY_LIMIT) + "…"


def test_knowledge_base_has_enough_documents_and_finds_entry_rules():
    assert len(DOCUMENTS) >= 8

    def sentences(text: str) -> int:
        parts = [part.strip() for part in text.replace("!", ".").replace("?", ".").split(".")]
        return len([part for part in parts if part])

    assert all(2 <= sentences(item) <= 5 for item in DOCUMENTS)
    found = json.loads(search_knowledge.invoke({"query": "правила в'їзду до Шенгену для громадян України"}))
    assert found["status"] == "ok"
    assert "Шенген" in found["data"]["documents"][0]
    metro = json.loads(search_knowledge.invoke({"query": "метро Барселони проїзний T-casual"}))
    assert metro["status"] == "ok"
    assert "T-casual" in metro["data"]["documents"][0]
    with pytest.raises(Exception, match="2"):
        search_knowledge.invoke({"query": "x"})
