from datetime import date, datetime, timedelta, timezone

import pytest
from conftest import STORE

from app.forecast import SeasonalNaive, potential_surplus

AS_OF = date(2026, 12, 5)


def known(sold, surplus, expired=False):
    return {
        "expired": expired,
        "intraday_demand_unknown": False,
        "insufficient_history": False,
        "expected_sales_packs": sold,
        "potential_surplus_packs": surplus,
    }


EXPIRED = known(0, 0, expired=True)
NO_HISTORY = {
    "expired": False,
    "intraday_demand_unknown": False,
    "insufficient_history": True,
    "expected_sales_packs": None,
    "potential_surplus_packs": None,
}
UNKNOWN = {
    "expired": False,
    "intraday_demand_unknown": True,
    "insufficient_history": False,
    "expected_sales_packs": None,
    "potential_surplus_packs": None,
}


def test_today_is_taken_in_demo_clock_timezone():
    tz = timezone(timedelta(hours=3))
    now = datetime(2026, 12, 5, 23, tzinfo=tz)
    result = potential_surplus(
        # 22:00 UTC 5 декабря — это уже 6 декабря по демо-часам; 20:30 UTC — ещё 5-е.
        [("next", 4, datetime(2026, 12, 5, 22, tzinfo=timezone.utc)),
         ("today", 4, datetime(2026, 12, 5, 20, 30, tzinfo=timezone.utc))],
        {}, now, SeasonalNaive(),
    )
    assert result["today"] == UNKNOWN
    assert result["next"] == NO_HISTORY  # истории нет: чисел нет (раньше было 0 продаж и 4 излишка)


def test_same_weekday_of_last_known_week_without_future_leak():
    history = {AS_OF - timedelta(days=i): i for i in range(1, 15)}
    history[AS_OF] = history[AS_OF + timedelta(days=1)] = 999
    model = SeasonalNaive()
    assert model.predict(history, AS_OF, AS_OF) == 7
    assert model.predict(history, AS_OF, AS_OF + timedelta(days=8)) == 6


def test_usable_history_window():
    model = SeasonalNaive()
    assert not model.has_usable_history({}, AS_OF)
    assert not model.has_usable_history({AS_OF - timedelta(days=8): 5}, AS_OF)   # слишком старая
    assert not model.has_usable_history({AS_OF: 5}, AS_OF)                         # сегодня ещё не закончился
    assert model.has_usable_history({AS_OF - timedelta(days=7): 0}, AS_OF)        # нулевые продажи — тоже история


def test_short_and_empty_history():
    model = SeasonalNaive()
    assert model.predict({AS_OF - timedelta(days=1): 3, AS_OF - timedelta(days=2): 4}, AS_OF, AS_OF) == 3
    assert model.predict({}, AS_OF, AS_OF) == 0


def test_demand_is_consumed_once_across_batches():
    history = {AS_OF - timedelta(days=i): 2 for i in range(1, 15)}
    now = datetime(2026, 12, 5, 9, tzinfo=timezone(timedelta(hours=3)))
    result = potential_surplus(
        [("late", 10, now + timedelta(days=3)), ("soon", 3, now + timedelta(days=2))],
        history, now, SeasonalNaive(),
    )
    assert result["soon"] == known(3, 0)
    assert result["late"] == known(3, 7)


def test_expired_batch_has_no_surplus_signal(client, monkeypatch):
    """Регрессия по ревью: просроченные упаковки показывались как потенциальный излишек."""
    monkeypatch.setenv("APP_NOW", "2026-12-06T09:00:00+03:00")  # B-MILK-EXPIRING истекла
    rows = {b["id"]: b for b in client.get("/store/batches", headers=STORE).json()}
    expired = rows["B-MILK-EXPIRING"]
    assert expired["intraday_demand_unknown"] is False
    assert (expired["expired"], expired["potential_surplus_packs"], expired["expected_sales_packs"]) == (True, 0, 0)
    assert rows["B-MILK"]["expired"] is False


@pytest.mark.parametrize("now_hour, early_expired", [(9, False), (12, True), (13, True)])
def test_two_expiries_within_one_day_use_exact_time(now_hour, early_expired):
    tz = timezone(timedelta(hours=3))
    now = datetime(2026, 12, 5, now_hour, tzinfo=tz)
    result = potential_surplus(
        [("a-late", 5, now.replace(hour=20)), ("z-early", 5, now.replace(hour=12))],
        {}, now, SeasonalNaive(),
    )
    assert result["z-early"] == (EXPIRED if early_expired else UNKNOWN)
    assert result["a-late"] == UNKNOWN


def test_fefo_orders_by_exact_time_and_expired_stock_takes_no_demand():
    tz = timezone(timedelta(hours=3))
    now = datetime(2026, 12, 5, 9, tzinfo=tz)
    history = {AS_OF - timedelta(days=i): 2 for i in range(1, 15)}
    day = datetime(2026, 12, 7, tzinfo=tz)
    result = potential_surplus(
        [("a-late", 5, day.replace(hour=20)), ("z-early", 3, day.replace(hour=8)), ("gone", 5, now)],
        history, now, SeasonalNaive(),
    )
    assert result["gone"] == EXPIRED
    assert result["z-early"]["expected_sales_packs"] == 3
    assert result["a-late"]["expected_sales_packs"] == 1


# ---- Товар без пригодной истории продаж ----

def add_batch(sales: dict[int, int], packs=12, hours=48, batch_id="B-OAT-NEW"):
    """Партия овсяного напитка в store-1: в seed у этой пары нет продаж. sales: {дней назад: упаковок}."""
    from app import config
    from app.db import new_session
    from app.models import Batch, Sale

    now = config.now()
    with new_session() as session:
        session.add(Batch(id=batch_id, store_id="store-1", sku_id="oat-drink", on_hand_packs=packs,
                          available_packs=0, expires_at=now + timedelta(hours=hours), allergens=[]))
        session.add_all(Sale(store_id="store-1", sku_id="oat-drink", day=now.date() - timedelta(days=d), packs=p)
                        for d, p in sales.items())
        session.commit()


def batch_signal(client, batch_id="B-OAT-NEW"):
    rows = {b["id"]: b for b in client.get("/store/batches", headers=STORE).json()}
    b = rows[batch_id]
    return b["expected_sales_packs"], b["potential_surplus_packs"], b["insufficient_history"]


def test_no_history_gives_no_numbers(client):
    """Дефект: 12 уп., срок через два дня, продаж нет — API отдавал 0 продаж и 12 уп. излишка."""
    add_batch({})
    assert batch_signal(client) == (None, None, True)


def test_only_too_old_records_give_no_numbers(client):
    add_batch({8: 5, 9: 5, 15: 4, 30: 6})  # всё старше 7 дней — модель их не читает
    assert batch_signal(client) == (None, None, True)


def test_recorded_zero_sales_are_history(client):
    add_batch({1: 0, 2: 0, 3: 0, 7: 0})
    assert batch_signal(client) == (0, 12, False)


def test_normal_history_keeps_numbers(client):
    add_batch({d: 2 for d in range(1, 29)})
    assert batch_signal(client) == (4, 8, False)  # два дня до срока по 2 уп.


def test_seed_batches_keep_numbers_and_expired_and_today_messages(client, monkeypatch):
    add_batch({}, hours=5, batch_id="B-OAT-TODAY")       # срок сегодня, истории нет
    add_batch({}, hours=-1, batch_id="B-OAT-GONE")       # уже просрочена, истории нет
    rows = {b["id"]: b for b in client.get("/store/batches", headers=STORE).json()}
    assert rows["B-OAT-TODAY"]["intraday_demand_unknown"] is True
    assert rows["B-OAT-TODAY"]["insufficient_history"] is False
    gone = rows["B-OAT-GONE"]
    assert (gone["expired"], gone["expected_sales_packs"], gone["potential_surplus_packs"],
            gone["insufficient_history"]) == (True, 0, 0, False)
    assert rows["B-MILK"]["insufficient_history"] is False
    assert isinstance(rows["B-MILK"]["potential_surplus_packs"], int)
