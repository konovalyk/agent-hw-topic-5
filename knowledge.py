"""База знань мандрівника в ChromaDB і пошук search_knowledge."""

from __future__ import annotations

import json
import re
from pathlib import Path

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tools import fail, ok

CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "travel_planner"

# Довідка, якої немає в mock-інструментах: не погода, не курс і не каталог із п'яти місць.
DOCUMENTS = [
    "Барселона для прогулянки ділиться на кілька районів. Готичний квартал і Борн зручні пішки, Ешампле тримає широкі проспекти, Барселонета виходить до моря, Ґрасія спокійніша за центр. Це орієнтир маршруту, а не список квитків у пам'ятки.",
    "Громадяни України з біометричним паспортом можуть в'їжджати до Шенгенської зони без візи на коротке перебування до 90 днів у межах 180. На кордоні можуть запитати зворотний квиток, підтвердження житла і кошти на поїздку. Правила в'їзду не замінюють квиток і не містять прогнозу погоди.",
    "У ручну поклажу в салон літака не кладуть ножі, рідини понад 100 мл і павербанки у зданій валізі. Ліки й документи тримають при собі, а не в багажі. На догляд закладають додатковий час перед вильотом.",
    "Метро Барселони покриває центр, Саґраду Фамілію і узбережжя. Разовий квиток дорожчий за проїзний T-casual на десять поїздок, який вигідний на кілька днів. У годину пік валізу краще тримати перед собою, а не в проході.",
    "Сієста в Барселоні означає, що частина невеликих крамниць зачиняється вдень і знову відчиняється надвечір. Великі музеї зазвичай працюють без довгої перерви, але в понеділок деякі зачинені. Вечерю місцеві починають пізніше, ніж у Києві.",
    "У туристичних місцях Барселони рюкзак тримають спереду, особливо в метро і на Рамблі. Кишенькові крадіжки частіші за інші ризики, тож гаманець не кладуть у задню кишеню. Офіційні каси не пишуть першими в месенджер.",
    "Меню дня в обід дешевше за вечерю в тому самому закладі. Столик на вечерю в центрі краще резервувати, бо компанія без броні часто чекає. Чайові не обов'язкові: досить заокруглити рахунок або залишити дрібні.",
    "Якщо бюджет у дефіциті, спершу прибери платні квитки і вечерю в центрі, а не бронюй дорожчий готель. Безкоштовні прогулянки Готичним кварталом і узбережжям закривають день без нового квитка. Повторне бронювання при дефіциті лише збільшує перевитрату.",
    "З аеропорту Барселони до центру їде аеробус і приміський поїзд до станції Сантс. Таксі має сенс пізно ввечері або з великою валізою. Нічний автобус ходить рідше, тож час останнього рейсу краще звірити вдень.",
]


class SearchInput(BaseModel):
    """Запит до бази знань мандрівника."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(description="Пошуковий запит українською, від 2 до 200 символів")

    @field_validator("query")
    @classmethod
    def query_length(cls, value: str) -> str:
        if not 2 <= len(value) <= 200:
            raise ValueError("Запит має містити від 2 до 200 символів")
        return value


# Префікс із чотирьох літер згладжує відмінки. Службові слова не відрізняють документ.
_STOPWORDS = {
    "або", "але", "без", "для", "його", "якщо", "коли", "між", "навіть", "нього",
    "після", "проти", "також", "того", "тоді", "тому", "через", "щоб", "який",
    "яка", "які", "цей", "ця", "це", "вже", "ще", "під", "над", "при", "про",
    "від", "із", "зі", "та", "до", "за", "на", "по", "не", "чи", "що",
}


def _features(text: str) -> set[str]:
    words = re.findall(r"[0-9a-zа-яіїєґ']+", text.casefold())
    found: set[str] = set()
    for word in words:
        if len(word) < 3 or word in _STOPWORDS:
            continue
        found.add(word[:4])
    return found


def _same_documents(collection) -> bool:
    ids = [f"doc_{index}" for index in range(len(DOCUMENTS))]
    if collection.count() != len(ids):
        return False
    got = collection.get(ids=ids)
    stored = dict(zip(got.get("ids") or [], got.get("documents") or []))
    return [stored.get(doc_id) for doc_id in ids] == DOCUMENTS


def get_collection():
    """Відкриває постійну колекцію і перезаписує її, якщо тексти змінились."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(COLLECTION_NAME)
    if not _same_documents(collection):
        client.delete_collection(COLLECTION_NAME)
        collection = client.create_collection(COLLECTION_NAME)
        collection.add(
            documents=DOCUMENTS,
            ids=[f"doc_{index}" for index in range(len(DOCUMENTS))],
        )
    return collection


@tool(args_schema=SearchInput)
def search_knowledge(query: str) -> str:
    """Знайти довідку в базі знань мандрівника.

    Викликай для правил в'їзду до ЄС, місцевого транспорту, сієсти, безпеки,
    чайових і поради на випадок дефіциту бюджету. Не викликай для погоди,
    каталогу пам'яток, курсу, відстані, суми витрат і бронювання. Якщо збігів
    немає, повертається помилка: тоді для поточної події можна web_search.

    Args:
        query: Про що шукати в базі.

    Returns:
        JSON із топ-3 документами або status error, якщо збігу немає.
    """
    collection = get_collection()
    stored = [item for item in (collection.get().get("documents") or []) if item]
    if not stored:
        return fail("Нічого не знайдено в базі знань")
    # MiniLM слабко розрізняє українські тексти, тож відстань Chroma лише розрулює нічию.
    queried = collection.query(
        query_texts=[query],
        n_results=len(stored),
        include=["documents", "distances"],
    )
    distance = {}
    for doc, dist in zip(queried["documents"][0], queried["distances"][0]):
        distance[doc] = dist
    query_features = _features(query)
    ranked = sorted(
        stored,
        key=lambda doc: (-len(query_features & _features(doc)), distance.get(doc, 1.0)),
    )
    if not query_features or not (query_features & _features(ranked[0])):
        return fail("Нічого не знайдено в базі знань")
    return ok({"documents": ranked[:3]})


def parse_tool_json(raw: str) -> dict:
    """Розбирає JSON інструмента в тестах і демо."""
    return json.loads(raw)
