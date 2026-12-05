"""Інструменти туристичного асистента: mock-довідники, бюджет, бронь і живий пошук."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config import get_settings

RETRY_STATUSES = {429}
UNAVAILABLE_STATUSES = {408, 429, 500, 502, 503, 504}
SEARCH_TIMEOUT = 30
SUMMARY_LIMIT = 800

# Курси до гривні. Однаковий код повертає суму без зміни.
TO_UAH = {"UAH": 1.0, "EUR": 49.0, "USD": 41.5}

CITY_ALIASES = {
    "барселона": "barcelona",
    "barcelona": "barcelona",
    "лісабон": "lisbon",
    "лисабон": "lisbon",
    "lisbon": "lisbon",
    "lisboa": "lisbon",
    "рим": "rome",
    "rome": "rome",
    "roma": "rome",
    "київ": "kyiv",
    "киев": "kyiv",
    "kyiv": "kyiv",
    "kiev": "kyiv",
}

CITY_LABELS = {
    "barcelona": "Барселона",
    "lisbon": "Лісабон",
    "rome": "Рим",
    "kyiv": "Київ",
}

# Типова погода за сезоном, не живий прогноз.
WEATHER = {
    "barcelona": {
        "winter": (12, "хмарно, можливий дощ"),
        "spring": (18, "м'яко, частково сонячно"),
        "summer": (28, "сонячно і тепло"),
        "autumn": (21, "тепло, інколи дощ"),
    },
    "lisbon": {
        "winter": (14, "м'яко, вітряно"),
        "spring": (19, "сонячно"),
        "summer": (27, "сухо і тепло"),
        "autumn": (20, "тепло, інколи дощ"),
    },
    "rome": {
        "winter": (10, "прохолодно"),
        "spring": (18, "м'яко"),
        "summer": (30, "спекотно і сухо"),
        "autumn": (20, "тепло"),
    },
    "kyiv": {
        "winter": (-2, "холодно, можливий сніг"),
        "spring": (12, "мінливо"),
        "summer": (24, "тепло"),
        "autumn": (10, "прохолодно, дощі"),
    },
}

CATEGORY_ALIASES = {
    "museum": "museum",
    "музей": "museum",
    "architecture": "architecture",
    "архітектура": "architecture",
    "park": "park",
    "парк": "park",
    "viewpoint": "viewpoint",
    "оглядовий майданчик": "viewpoint",
    "огляд": "viewpoint",
    "food": "food",
    "їжа": "food",
    "any": "any",
    "all": "any",
    "всі": "any",
    "усі": "any",
    "будь-яка": "any",
    "будь-яке": "any",
}

# Mock-каталог. Вартість у євро, щоб агент конвертував її окремим інструментом.
ATTRACTIONS = [
    {"city": "barcelona", "name": "Саграда Фамілія", "category": "architecture", "cost_eur": 26, "hours": 2.5},
    {"city": "barcelona", "name": "Парк Гуель", "category": "park", "cost_eur": 18, "hours": 2},
    {"city": "barcelona", "name": "Музей Пікассо", "category": "museum", "cost_eur": 12, "hours": 1.5},
    {"city": "barcelona", "name": "Монжуїк", "category": "viewpoint", "cost_eur": 0, "hours": 1.5},
    {"city": "barcelona", "name": "Ла Бокерія", "category": "food", "cost_eur": 15, "hours": 1},
    {"city": "lisbon", "name": "Беленська вежа", "category": "architecture", "cost_eur": 12, "hours": 1},
    {"city": "rome", "name": "Колізей", "category": "architecture", "cost_eur": 18, "hours": 2},
]

ROUTES_KM = {
    frozenset({"kyiv", "barcelona"}): 2690,
    frozenset({"kyiv", "lisbon"}): 3360,
    frozenset({"kyiv", "rome"}): 1890,
    frozenset({"barcelona", "lisbon"}): 1005,
    frozenset({"barcelona", "rome"}): 1360,
    frozenset({"lisbon", "rome"}): 1860,
}


def ok(data: object) -> str:
    """Успішний JSON-результат інструмента."""
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def fail(message: str) -> str:
    """Помилка інструмента в тій самій оболонці."""
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def canonical_city(city: str) -> str | None:
    return CITY_ALIASES.get(city.casefold())


def season_of(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def run_tool(tool_map: dict, name: str, args: dict) -> str:
    """Викликає інструмент і перетворює виняток валідації на JSON-помилку."""
    tool = tool_map.get(name)
    if tool is None:
        return fail(f"Невідомий інструмент: {name}")
    try:
        result = tool.invoke(args)
    except Exception as exc:  # noqa: BLE001 — схема або мережа не мають зривати крок
        return fail(f"Помилка валідації: {exc}")
    if isinstance(result, str):
        return result
    return ok(result)


class WeatherInput(BaseModel):
    """Місто і дата для mock-прогнозу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description="Місто: Барселона, Лісабон, Рим або Київ")
    date: str = Field(description="Дата у форматі YYYY-MM-DD")

    @field_validator("city")
    @classmethod
    def city_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Місто має містити щонайменше 2 символи")
        return value

    @field_validator("date")
    @classmethod
    def date_iso(cls, value: str) -> str:
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("Дата має бути у форматі YYYY-MM-DD") from exc
        return value


class CurrencyInput(BaseModel):
    """Сума і коди валют для фіксованого курсу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    amount: float = Field(description="Сума, більша за нуль")
    from_currency: str = Field(description="Код валюти джерела: UAH, EUR або USD")
    to_currency: str = Field(description="Код валюти результату: UAH, EUR або USD")

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума має бути більшою за нуль")
        return value

    @field_validator("from_currency", "to_currency")
    @classmethod
    def known_code(cls, value: str) -> str:
        code = value.upper()
        if code not in TO_UAH:
            raise ValueError("Валюта має бути UAH, EUR або USD")
        return code


class AttractionInput(BaseModel):
    """Місто і категорія каталогу визначних місць."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description="Місто з каталогу, наприклад Барселона")
    category: str = Field(description="museum, architecture, park, viewpoint, food або any")

    @field_validator("city", "category")
    @classmethod
    def text_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Поле має містити щонайменше 2 символи")
        return value


class BudgetItem(BaseModel):
    """Один рядок витрат. Суми вже в одній валюті."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(description="Назва витрати")
    cost: float = Field(description="Сума, не від'ємна")

    @field_validator("name")
    @classmethod
    def name_present(cls, value: str) -> str:
        if not value:
            raise ValueError("Назва витрати не може бути порожньою")
        return value

    @field_validator("cost")
    @classmethod
    def cost_non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("Сума не може бути від'ємною")
        return value


class BudgetInput(BaseModel):
    """Список витрат для підрахунку загальної суми."""

    model_config = ConfigDict(str_strip_whitespace=True)

    items: list[BudgetItem] = Field(description="Непорожній список витрат із назвами і сумами")

    @field_validator("items")
    @classmethod
    def items_present(cls, value: list[BudgetItem]) -> list[BudgetItem]:
        if not value:
            raise ValueError("Список витрат не може бути порожнім")
        return value


class DistanceInput(BaseModel):
    """Пара міст для mock-відстані в кілометрах."""

    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(description="Місто відправлення")
    destination: str = Field(description="Місто призначення, інше ніж відправлення")

    @field_validator("origin", "destination")
    @classmethod
    def place_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Назва міста має містити щонайменше 2 символи")
        return value


class BookingInput(BaseModel):
    """Параметри незворотного підтвердження броні."""

    model_config = ConfigDict(str_strip_whitespace=True)

    hotel: str = Field(description="Назва готелю")
    dates: str = Field(description="Дати проживання, наприклад 2027-06-12..2027-06-14")
    total_cost: float = Field(description="Загальна сума броні, більша за нуль")

    @field_validator("hotel")
    @classmethod
    def hotel_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Назва готелю має містити щонайменше 2 символи")
        return value

    @field_validator("dates")
    @classmethod
    def dates_present(cls, value: str) -> str:
        if len(value) < 4:
            raise ValueError("Дати мають містити щонайменше 4 символи")
        return value

    @field_validator("total_cost")
    @classmethod
    def cost_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума броні має бути більшою за нуль")
        return value


class WebSearchInput(BaseModel):
    """Параметри живого пошуку DeepSeek."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(description="Пошуковий запит від 1 до 128 символів")
    count: int = Field(default=5, description="Скільки результатів повернути, від 1 до 5")

    @field_validator("query")
    @classmethod
    def query_length(cls, value: str) -> str:
        if not 1 <= len(value) <= 128:
            raise ValueError("Запит має містити від 1 до 128 символів")
        return value

    @field_validator("count")
    @classmethod
    def count_range(cls, value: int) -> int:
        if not 1 <= value <= 5:
            raise ValueError("Кількість результатів має бути від 1 до 5")
        return value


@tool(args_schema=WeatherInput)
def weather_lookup(city: str, date: str) -> str:
    """Повернути mock-погоду міста на дату.

    Викликай, коли потрібен прогноз, а не порада з бази знань і не сторінка з інтернету.
    Відомі міста: Барселона, Лісабон, Рим, Київ. Невідоме місто — помилка.
    Дата лише YYYY-MM-DD. Джерело завжди mock, за сезоном місяця.

    Args:
        city: Назва міста.
        date: Дата поїздки.

    Returns:
        JSON із status ok і температурою або status error.
    """
    key = canonical_city(city)
    if key is None or key not in WEATHER:
        return fail(f"Немає прогнозу для міста {city}")
    parsed = datetime.strptime(date, "%Y-%m-%d")
    season = season_of(parsed.month)
    temp, summary = WEATHER[key][season]
    return ok(
        {
            "city": CITY_LABELS[key],
            "date": date,
            "season": season,
            "temp_c": temp,
            "summary": summary,
            "source": "mock",
        }
    )


@tool(args_schema=CurrencyInput)
def currency_converter(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертувати суму за фіксованим курсом.

    Викликай, коли сума вже відома і її треба перевести в іншу валюту.
    Коди лише UAH, EUR, USD. Однаковий код повертає ту саму суму.
    Інструмент не шукає живий курс і не додає витрати.

    Args:
        amount: Сума більше нуля.
        from_currency: Вихідна валюта.
        to_currency: Валюта результату.

    Returns:
        JSON із конвертованою сумою і курсом до гривні.
    """
    source = from_currency.upper()
    target = to_currency.upper()
    converted = round(amount * TO_UAH[source] / TO_UAH[target], 2)
    return ok(
        {
            "amount": amount,
            "from_currency": source,
            "to_currency": target,
            "converted": converted,
            "source": "mock",
        }
    )


@tool(args_schema=AttractionInput)
def attraction_search(city: str, category: str) -> str:
    """Знайти визначні місця в mock-каталозі.

    Викликай для списку пам'яток, а не для правил в'їзду чи поточної виставки.
    Категорія any повертає до п'яти різних місць. Невідоме місто або категорія — помилка.
    Ціни в полі cost_eur, їх ще треба конвертувати.

    Args:
        city: Місто каталогу.
        category: Категорія або any.

    Returns:
        JSON зі списком місць або помилкою.
    """
    key = canonical_city(city)
    if key is None:
        return fail(f"Немає визначних місць для міста {city}")
    kind = CATEGORY_ALIASES.get(category.casefold())
    if kind is None:
        return fail(f"Невідома категорія {category}")
    found = [item for item in ATTRACTIONS if item["city"] == key and (kind == "any" or item["category"] == kind)]
    if not found:
        return fail(f"Немає місць категорії {category} у місті {city}")
    payload = []
    for item in found[:5]:
        payload.append(
            {
                "name": item["name"],
                "city": CITY_LABELS[key],
                "category": item["category"],
                "cost_eur": item["cost_eur"],
                "hours": item["hours"],
            }
        )
    return ok({"places": payload})


@tool(args_schema=BudgetInput)
def budget_calculator(items: list[BudgetItem]) -> str:
    """Додати вже відомі витрати.

    Викликай, коли кожна сума вже порахована в одній валюті. Інструмент не
    конвертує валюту, не шукає ціни і не бронює. Порожній список — помилка схеми.

    Args:
        items: Назви і суми.

    Returns:
        JSON із загальною сумою і розбивкою.
    """
    rows = []
    total = 0.0
    for item in items:
        if isinstance(item, BudgetItem):
            name, cost = item.name, float(item.cost)
        else:
            raw = dict(item)
            name, cost = str(raw["name"]), float(raw["cost"])
        rows.append({"name": name, "cost": round(cost, 2)})
        total += cost
    return ok({"total": round(total, 2), "items": rows})


@tool(args_schema=DistanceInput)
def distance_calculator(origin: str, destination: str) -> str:
    """Повернути mock-відстань між двома містами в кілометрах.

    Викликай, коли потрібна відстань, а не квиток і не тривалість прогулянки.
    Відомі пари: Київ, Барселона, Лісабон, Рим. Невідома пара — помилка.
    Однакове місто в обох полях теж помилка.

    Args:
        origin: Звідки.
        destination: Куди.

    Returns:
        JSON із кілометрами або помилкою.
    """
    start = canonical_city(origin)
    end = canonical_city(destination)
    if start is None or end is None:
        return fail(f"Немає відстані для пари {origin} — {destination}")
    if start == end:
        return fail("Міста відправлення і призначення мають відрізнятися")
    km = ROUTES_KM.get(frozenset({start, end}))
    if km is None:
        return fail(f"Немає відстані для пари {origin} — {destination}")
    return ok(
        {
            "origin": CITY_LABELS[start],
            "destination": CITY_LABELS[end],
            "distance_km": km,
            "source": "mock",
        }
    )


@tool(args_schema=BookingInput)
def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
    """Підтвердити бронювання готелю. Це незворотна ризикова дія.

    Викликай лише коли користувач або крок прямо просить забронювати і вже
    відомі назва, дати і сума. Не викликай для довідки, погоди чи бюджету.
    Граф зупиниться і запитає людину перед виконанням. Оплати в мережі немає:
    інструмент лише фіксує симуляцію.

    Args:
        hotel: Назва готелю.
        dates: Дати проживання.
        total_cost: Сума більше нуля.

    Returns:
        JSON підтвердження. Без згоди людини граф цей рядок не повертає.
    """
    return ok(
        {
            "hotel": hotel,
            "dates": dates,
            "total_cost": round(float(total_cost), 2),
            "confirmed": True,
        }
    )


def http_post(url: str, payload: dict, api_key: str, timeout: float = SEARCH_TIMEOUT) -> tuple[int, object]:
    """POST JSON. Таймаут і обрив мережі кодує як 504 без повтору."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, _parse_body(raw)
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        return error.code, _parse_body(raw)
    except Exception as error:  # noqa: BLE001 — таймаут і обрив мережі йдуть у ту саму гілку
        return 504, {"error": {"message": str(error)}}


def _parse_body(raw: str) -> object:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def call_api(path: str, payload: dict, timeout: float) -> tuple[int, object]:
    """Виклик DeepSeek Search. Повторює лише 429, один раз."""
    settings = get_settings()
    if not settings["api_key"]:
        return 0, {"error": {"message": "Не задано DEEPSEEK_API_KEY"}}
    url = f"{settings['search_base_url']}{path}"
    status, body = http_post(url, payload, settings["api_key"], timeout=timeout)
    if status in RETRY_STATUSES:
        time.sleep(1)
        status, body = http_post(url, payload, settings["api_key"], timeout=timeout)
    return status, body


def failure_text(status: int, body: object) -> str:
    if status == 0:
        return "Не задано DEEPSEEK_API_KEY"
    if status in UNAVAILABLE_STATUSES:
        return "Джерело тимчасово недоступне"
    if status == 401:
        return "Ключ API відхилено"
    if status == 402:
        return "Недостатньо балансу API"
    if status == 403:
        return "Сторінку відхилено політикою джерела"
    if status == 404:
        return "Немає вмісту за цією адресою"
    detail = body
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        detail = body["error"].get("message") or body["error"]
    return f"Помилка джерела ({status}): {detail}"[:300]


def _clip_text(value: object, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


@tool(args_schema=WebSearchInput)
def web_search(query: str, count: int = 5) -> str:
    """Знайти сторінки в інтернеті через DeepSeek Search.

    Викликай лише якщо mock-інструмент повернув помилку або питання про поточні
    ціни, виставки чи години роботи, яких немає ні в каталозі, ні в базі знань.
    Не викликай для погоди, списку пам'яток, курсу, відстані, бюджету і правил
    в'їзду. Не відкриває сторінку: у відповіді лише title, url, date і summary.
    Порожня видача — це не помилка. Той самий запит не повторюй.

    Args:
        query: Пошуковий запит.
        count: Кількість результатів від 1 до 5.

    Returns:
        JSON зі списком карток або status error, якщо джерело недоступне.
    """
    status, body = call_api(
        "/search",
        {"query": query, "count": count, "need_content": False},
        timeout=SEARCH_TIMEOUT,
    )
    if status != 200 or not isinstance(body, dict):
        return fail(failure_text(status, body))
    results = body.get("results")
    if not isinstance(results, list) or not results:
        return ok([])
    items = []
    for item in results:
        if not isinstance(item, dict):
            continue
        items.append(
            {
                "title": item.get("title") or "Без назви",
                "url": item.get("url") or "",
                "date": item.get("date") or "невідома",
                "summary": _clip_text(item.get("summary") or item.get("snippet") or "", SUMMARY_LIMIT),
            }
        )
    return ok(items)
