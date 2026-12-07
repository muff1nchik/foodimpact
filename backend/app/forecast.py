"""Сигнал о потенциальном излишке. Наличие для распределения он не создаёт."""

from datetime import date, datetime, timedelta
from typing import Protocol


class Forecaster(Protocol):
    name: str

    def predict(self, history: dict[date, int], as_of: date, target: date) -> int: ...

    def has_usable_history(self, history: dict[date, int], as_of: date) -> bool: ...


class SeasonalNaive:
    """Продажи того же дня недели из последней доступной недели.

    Использует только дни раньше as_of. Короткая история: округлённое вниз
    среднее по имеющимся из последних 7 дней, без истории — 0.
    """

    name = "seasonal_naive_7d"
    window_days = 7

    def has_usable_history(self, history: dict[date, int], as_of: date) -> bool:
        """Модель читает только последние 7 дней до as_of. Зарегистрированные нулевые продажи — история;
        отсутствие записей или только более старые записи — нет."""
        return any(as_of - timedelta(days=self.window_days) <= d < as_of for d in history)

    def predict(self, history: dict[date, int], as_of: date, target: date) -> int:
        day = target
        while day >= as_of:
            day -= timedelta(days=7)
        if day in history:
            return history[day]
        recent = [v for d, v in history.items() if as_of - timedelta(days=7) <= d < as_of]
        return sum(recent) // len(recent) if recent else 0


def potential_surplus(
    batches: list[tuple[str, int, datetime]],
    history: dict[date, int],
    now: datetime,
    model: Forecaster,
) -> dict[str, dict]:
    """Партии одного SKU (id, остаток, точное время годности); спрос расходуется по FEFO.

    Партия со сроком не позже now просрочена: излишка нет и спрос на неё не расходуется.
    Если срок истекает позже сегодня (день в часовой зоне now), остаток спроса внутри
    дня неизвестен: числа не выдаются (None), спрос на партию не расходуется.
    Для более поздних сроков спрос считается за дни до даты окончания; сам последний
    день не учитывается, потому что продажи есть лишь с дневным шагом.
    Если пригодных записей о продажах нет, ожидаемые продажи и излишек неизвестны (None)
    и отмечается insufficient_history: ноль продаж не подставляется вместо отсутствия данных.
    """
    as_of = now.date()
    enough = model.has_usable_history(history, as_of)
    result = {}
    consumed = 0
    for batch_id, on_hand, expires_at in sorted(batches, key=lambda b: (b[2], b[0])):
        if expires_at <= now:
            result[batch_id] = {
                "expired": True,
                "intraday_demand_unknown": False,
                "insufficient_history": False,
                "expected_sales_packs": 0,
                "potential_surplus_packs": 0,
            }
            continue
        days = (expires_at.astimezone(now.tzinfo).date() - as_of).days
        if days == 0:
            result[batch_id] = {
                "expired": False,
                "intraday_demand_unknown": True,
                "insufficient_history": False,
                "expected_sales_packs": None,
                "potential_surplus_packs": None,
            }
            continue
        if not enough:
            result[batch_id] = {
                "expired": False,
                "intraday_demand_unknown": False,
                "insufficient_history": True,
                "expected_sales_packs": None,
                "potential_surplus_packs": None,
            }
            continue
        demand = sum(model.predict(history, as_of, as_of + timedelta(days=i)) for i in range(days))
        sold = min(on_hand, max(demand - consumed, 0))
        consumed += sold
        result[batch_id] = {
            "expired": False,
            "intraday_demand_unknown": False,
            "insufficient_history": False,
            "expected_sales_packs": sold,
            "potential_surplus_packs": on_hand - sold,
        }
    return result
