"""Временная проверка сезонного прогноза на явно синтетических рядах.

Финальный период (с final_period_start_day) в этом проходе не оценивается:
ряды обрезаются до него сразу после генерации.
"""

import random
from datetime import date, timedelta

from app.forecast import Forecaster, SeasonalNaive


def generate_series(spec: dict, seed: int, start: date, days: int) -> dict[date, int]:
    rng = random.Random(f"forecast:{seed}:{spec['id']}")
    history = {}
    for index in range(days):
        day = start + timedelta(days=index)
        level = spec["base"] + (spec["weekend_uplift"] if day.weekday() >= 5 else 0)
        if "shift_day" in spec and index >= spec["shift_day"]:
            level += spec["shift"]
        value = level + rng.randint(-spec["noise"], spec["noise"])
        if rng.random() < spec["zero_probability"]:
            value = 0
        history[day] = max(value, 0)
    return history


def forecast_window(
    history: dict[date, int], cutoff: date, horizon: int, model: Forecaster
) -> list[tuple[date, int, int, int]]:
    """(дата, шаг, прогноз, факт). Модель получает только дни раньше cutoff."""
    past = {d: v for d, v in history.items() if d < cutoff}
    return [
        (target, step + 1, model.predict(past, cutoff, target), history[target])
        for step in range(horizon)
        for target in [cutoff + timedelta(days=step)]
    ]


def errors(pairs: list[tuple[int, int]]) -> dict:
    """pairs: (прогноз, факт). WAPE не определена при нулевой сумме фактов."""
    absolute = sum(abs(p - a) for p, a in pairs)
    actual = sum(abs(a) for _, a in pairs)
    return {
        "n": len(pairs),
        "abs_error_sum": absolute,
        "actual_sum": actual,
        "mae": round(absolute / len(pairs), 6),
        "wape": round(absolute / actual, 6) if actual else None,
    }


def run_backtest(config: dict) -> tuple[list[dict], list[dict], dict]:
    start = date.fromisoformat(config["start_date"])
    horizon = config["horizon_days"]
    final = config["final_period_start_day"]
    if max(config["validation_cutoff_days"]) + horizon > final or final >= config["days"]:
        raise ValueError("окна проверки не должны заходить в финальный период")
    model = SeasonalNaive()
    predictions = []
    for seed in config["seeds"]:
        for spec in config["series"]:
            history = generate_series(spec, seed, start, config["days"])
            visible = {d: v for d, v in history.items() if d < start + timedelta(days=final)}
            for cutoff_day in config["validation_cutoff_days"]:
                cutoff = start + timedelta(days=cutoff_day)
                for target, step, predicted, actual in forecast_window(visible, cutoff, horizon, model):
                    predictions.append(
                        dict(seed=seed, series=spec["id"], cutoff=cutoff.isoformat(),
                             date=target.isoformat(), step=step, forecast=predicted, actual=actual)
                    )

    def group(keys: tuple[str, ...]) -> list[dict]:
        buckets: dict[tuple, list] = {}
        for row in predictions:
            buckets.setdefault(tuple(row[k] for k in keys), []).append((row["forecast"], row["actual"]))
        return [dict(zip(keys, key)) | errors(pairs) for key, pairs in sorted(buckets.items())]

    detail = group(("seed", "series", "cutoff"))
    summary = {
        "model": model.name,
        "horizon_days": horizon,
        "overall": errors([(r["forecast"], r["actual"]) for r in predictions]),
        "by_series": group(("series",)),
        "by_cutoff": group(("cutoff",)),
        "final_period": {"start": (start + timedelta(days=final)).isoformat(), "evaluated": False},
    }
    return predictions, detail, summary
