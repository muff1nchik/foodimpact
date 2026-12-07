"""Прогноз на один день: по продажам до конца дня D предсказываются продажи D+1.

Признаки строятся только из продаж раньше целевого дня и календаря целевого дня.
Идентификаторы рядов, названия режимов, seed и параметры генератора в модель не входят.
"""

import statistics
import time
from datetime import date, timedelta

from catboost import CatBoostRegressor, Pool

from app.forecast import SeasonalNaive
from experiments.backtest import generate_series

FEATURES = ("lag_1", "lag_7", "mean_7", "zero_rate_7", "weekday")
Histories = dict[tuple[int, str], dict[date, int]]


def build_histories(data: dict) -> Histories:
    """Ряды обрезаются до финального периода сразу после генерации."""
    start = date.fromisoformat(data["start_date"])
    closed_from = start + timedelta(days=data["final_period_start_day"])
    return {
        (seed, spec["id"]): {
            d: v for d, v in generate_series(spec, seed, start, data["days"]).items() if d < closed_from
        }
        for seed in data["seeds"]
        for spec in data["series"]
    }


def features(history: dict[date, int], target: date) -> list:
    """history может содержать будущее: читаются только дни target-7 … target-1."""
    week = [history[target - timedelta(days=i)] for i in range(7, 0, -1)]
    return [week[-1], week[0], sum(week) / 7, week.count(0) / 7, target.weekday()]


def rows(histories: Histories, days: list[date]) -> tuple[list[list], list[int]]:
    x, y = [], []
    for history in histories.values():
        for target in days:
            x.append(features(history, target))
            y.append(history[target])
    return x, y


def days_between(start: date, first: int, end: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(first, end)]


def fit(config: dict, name: str, histories: Histories, train_days: list[date], stop_days: list[date]):
    categorical = [FEATURES.index(f) for f in config["categorical_features"]]

    def pool(days):
        x, y = rows(histories, days)
        return Pool(x, y, cat_features=categorical, feature_names=list(FEATURES))

    params = config["common_params"] | config["candidates"][name]
    model = CatBoostRegressor(**params, verbose=False, allow_writing_files=False)
    train, stop = pool(train_days), pool(stop_days)
    started = time.perf_counter()
    model.fit(train, eval_set=stop)
    return model, time.perf_counter() - started


def evaluate(config: dict, histories: Histories):
    """Одна модель на окно; внутри окна прогноз каждый день по уже известным фактам."""
    data, plan = config["data"], config["validation"]
    start = date.fromisoformat(data["start_date"])
    size, stop_size = plan["window_days"], plan["early_stopping_days"]
    starts = plan["window_starts_day"]
    if any(b - a < size for a, b in zip(starts, starts[1:])) or starts[-1] + size > data["final_period_start_day"]:
        raise ValueError("окна не должны пересекаться и заходить в финальный период")
    baseline = SeasonalNaive()
    predictions, windows, timings = [], [], []

    for number, first in enumerate(starts, 1):
        train_days = days_between(start, 7, first - stop_size)
        stop_days = days_between(start, first - stop_size, first)
        eval_days = days_between(start, first, first + size)
        info = {
            "window": number,
            "train_targets": [train_days[0].isoformat(), train_days[-1].isoformat()],
            "early_stopping_targets": [stop_days[0].isoformat(), stop_days[-1].isoformat()],
            "evaluation_targets": [eval_days[0].isoformat(), eval_days[-1].isoformat()],
            "train_rows": len(train_days) * len(histories),
            "early_stopping_rows": len(stop_days) * len(histories),
            "models": {},
        }
        models = {}
        for name in config["candidates"]:
            models[name], seconds = fit(config, name, histories, train_days, stop_days)
            info["models"][name] = {
                "iterations_run": len(models[name].get_evals_result()["validation"]["RMSE"]),
                "best_iteration": models[name].get_best_iteration() + 1,
                "trees_used": models[name].tree_count_,
                "feature_importance": {
                    f: round(float(v), 4) for f, v in zip(FEATURES, models[name].get_feature_importance())
                },
            }
            timings.append({"window": number, "model": name, "fit_seconds": f"{seconds:.4f}"})
        windows.append(info)

        for (seed, series), history in histories.items():
            for target in eval_days:
                x = features(history, target)
                past = {d: v for d, v in history.items() if d < target}
                row = dict(
                    window=number, seed=seed, series=series, as_of=(target - timedelta(days=1)).isoformat(),
                    date=target.isoformat(), actual=history[target], **dict(zip(FEATURES, x)),
                    SeasonalNaive=baseline.predict(past, target, target),
                )
                predictions.append(row)
        batch = [r for r in predictions if r["window"] == number]
        pool = Pool([[r[f] for f in FEATURES] for r in batch],
                    cat_features=[FEATURES.index(f) for f in config["categorical_features"]],
                    feature_names=list(FEATURES))
        for name, model in models.items():
            for row, value in zip(batch, model.predict(pool)):
                row[name] = round(max(float(value), 0.0), 6)  # спрос неотрицателен
        for row in batch:
            row["mean_7"] = round(row["mean_7"], 6)
            row["zero_rate_7"] = round(row["zero_rate_7"], 6)
    return predictions, windows, timings


def spread(values: list[float]) -> dict:
    return {"min": min(values), "max": max(values), "stdev": round(statistics.stdev(values), 6)}
