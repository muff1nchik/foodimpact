"""Синтетические демо-данные. Все магазины, семьи, цены и продажи вымышлены.

Партии и семьи заданы явно под сценарии проверки; seed управляет историей продаж.
Запуск: python -m app.seed [--reset]
"""

import argparse
import random
from datetime import datetime, timedelta

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app import config
from app.db import new_session
from app.models import (
    Base,
    Batch,
    Budget,
    DemoUser,
    Household,
    Need,
    Offer,
    PickupPoint,
    Sale,
    Sku,
    Store,
)

SEED = 20261204
HISTORY_DAYS = 28
BUDGET_KOPECKS = 90_000

# id, название, категория, хранение
SKUS = [
    ("milk", "Молоко 1 л", "dairy", "chilled"),
    ("oat-drink", "Овсяный напиток 1 л", "dairy", "ambient"),
    ("buckwheat", "Гречка 800 г", "grain", "ambient"),
    ("bread", "Хлеб 500 г", "bread", "ambient"),
    ("chicken", "Курица охлаждённая 1 кг", "protein", "chilled"),
    ("beans", "Фасоль консервированная 400 г", "protein", "ambient"),
]
# sku, цена в копейках, аллергены
OFFERS = [
    ("milk", 9_500, ["milk"]),
    ("oat-drink", 16_000, ["gluten"]),
    ("buckwheat", 8_900, []),
    ("bread", 5_500, ["gluten"]),
    ("chicken", 28_000, []),
    ("beans", 11_000, []),
]
# id, магазин, sku, остаток, часов до конца срока от демо-часов, аллергены
BATCHES = [
    ("B-MILK", "store-1", "milk", 40, 96, ["milk"]),
    ("B-MILK-EXPIRING", "store-1", "milk", 12, 12, ["milk"]),  # истекает до передачи
    ("B-BREAD", "store-1", "bread", 45, 60, ["gluten"]),
    ("B-BREAD-UNKNOWN", "store-1", "bread", 8, 60, None),  # состав неизвестен
    ("B-CHICKEN", "store-1", "chicken", 18, 72, []),
    ("B-BEANS", "store-1", "beans", 25, 2_000, []),  # в демо остаётся неподтверждённой
    ("B-OTHER-BUCKWHEAT", "store-2", "buckwheat", 20, 2_000, []),
]
STORES = [("store-1", "Демо-магазин 1"), ("store-2", "Демо-магазин 2")]
# Условные пункты: без адресов и координат.
PICKUP_POINTS = [("pp-1", "Пункт выдачи А (условный)"), ("pp-2", "Пункт выдачи Б (условный)")]
# id, подпись, аллергии, холодильник, морозилка, потребности в упаковках, пункт выдачи
HOUSEHOLDS = [
    ("hh-1", "Демо-семья 1", [], True, True, {"dairy": 4, "grain": 2, "bread": 3, "protein": 2}, "pp-1"),
    ("hh-2", "Демо-семья 2", ["milk"], True, False, {"dairy": 2, "grain": 2, "bread": 2}, "pp-1"),
    ("hh-3", "Демо-семья 3", [], False, False, {"dairy": 2, "bread": 2, "protein": 2}, "pp-2"),
    ("hh-4", "Демо-семья 4", ["gluten"], True, False, {"grain": 3, "bread": 2, "protein": 1}, "pp-2"),
]
USERS = [
    ("demo-store-1", "store", "store-1", None),
    ("demo-store-2", "store", "store-2", None),
    ("demo-fund", "fund", None, None),
    *[(f"demo-{h[0]}", "household", None, h[0]) for h in HOUSEHOLDS],
]


def seed(session: Session, seed_value: int = SEED, now: datetime | None = None) -> None:
    now = now or config.now()
    rng = random.Random(seed_value)
    session.add_all(Store(id=i, name=n) for i, n in STORES)
    session.add_all(PickupPoint(id=i, name=n) for i, n in PICKUP_POINTS)
    session.add_all(Sku(id=i, name=n, category=c, storage=s) for i, n, c, s in SKUS)
    session.flush()
    session.add_all(Offer(sku_id=i, price_kopecks=p, allergens=a) for i, p, a in OFFERS)
    session.add_all(
        Batch(
            id=i,
            store_id=store,
            sku_id=sku,
            on_hand_packs=packs,
            available_packs=0,
            expires_at=now + timedelta(hours=hours),
            allergens=allergens,
        )
        for i, store, sku, packs, hours, allergens in BATCHES
    )
    for store, sku in sorted({(b[1], b[2]) for b in BATCHES}):
        base = rng.randint(2, 6)
        for offset in range(HISTORY_DAYS, 0, -1):
            day = now.date() - timedelta(days=offset)
            weekend = 2 if day.weekday() >= 5 else 0
            session.add(Sale(store_id=store, sku_id=sku, day=day, packs=max(base + weekend + rng.randint(-1, 1), 0)))
    for hid, label, allergies, fridge, freezer, needs, point in HOUSEHOLDS:
        session.add(
            Household(
                id=hid, label=label, allergies=allergies, has_fridge=fridge, has_freezer=freezer,
                pickup_point_id=point,
            )
        )
        session.flush()
        session.add_all(Need(household_id=hid, category=c, required_packs=n) for c, n in needs.items())
    session.add(Budget(id=1, total_kopecks=BUDGET_KOPECKS, spent_kopecks=0))
    session.flush()
    session.add_all(DemoUser(token=t, role=r, store_id=s, household_id=h) for t, r, s, h in USERS)
    session.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="удалить демо-данные и создать заново")
    args = parser.parse_args()
    with new_session() as session:
        if args.reset:
            tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
            session.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
            session.commit()
        if session.scalar(select(Budget.id)) is None:
            seed(session)
            print(f"seed={SEED}: демо-данные созданы")
        else:
            print("данные уже есть, seed пропущен")


if __name__ == "__main__":
    main()
