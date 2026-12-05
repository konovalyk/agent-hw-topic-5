"""Валідація Pydantic-схем: коректні й некоректні входи."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from knowledge import SearchInput
from tools import (
    AttractionInput,
    BookingInput,
    BudgetInput,
    CurrencyInput,
    DistanceInput,
    WeatherInput,
    WebSearchInput,
)


def test_weather_accepts_city_and_iso_date():
    parsed = WeatherInput(city=" Барселона ", date="2027-06-12")
    assert parsed.city == "Барселона"
    assert parsed.date == "2027-06-12"


def test_weather_rejects_bad_date():
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        WeatherInput(city="Барселона", date="12.06.2026")


def test_currency_rejects_negative_amount():
    with pytest.raises(ValidationError, match="більшою за нуль"):
        CurrencyInput(amount=-1, from_currency="EUR", to_currency="UAH")


def test_currency_rejects_unknown_code():
    with pytest.raises(ValidationError, match="UAH, EUR або USD"):
        CurrencyInput(amount=10, from_currency="GBP", to_currency="UAH")


def test_budget_rejects_empty_items():
    with pytest.raises(ValidationError, match="порожнім"):
        BudgetInput(items=[])


def test_budget_rejects_blank_name():
    with pytest.raises(ValidationError, match="порожньою"):
        BudgetInput(items=[{"name": "  ", "cost": 10}])


def test_booking_rejects_short_hotel():
    with pytest.raises(ValidationError, match="2 символи"):
        BookingInput(hotel=" А ", dates="2027-06-12", total_cost=100)


def test_distance_rejects_short_city():
    with pytest.raises(ValidationError, match="2 символи"):
        DistanceInput(origin=" К ", destination="Барселона")


def test_attraction_rejects_short_category():
    with pytest.raises(ValidationError, match="2 символи"):
        AttractionInput(city="Барселона", category=" a ")


def test_knowledge_query_rejects_one_character():
    with pytest.raises(ValidationError, match="2"):
        SearchInput(query=" я ")


def test_web_search_rejects_wide_count():
    with pytest.raises(ValidationError, match="1 до 5"):
        WebSearchInput(query="виставки Барселона", count=6)
