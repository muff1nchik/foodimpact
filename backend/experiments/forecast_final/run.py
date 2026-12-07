"""Финальный тест прогноза на один день (дни 140–167). Протокол и параметры заморожены.

    uv run python -m experiments.forecast_final.run --out /tmp/foodimpact-final   # повтор для сравнения

Без --out пишет в experiments/results/block2-forecast-final и отказывается перезаписывать.
Обучение, признаки и ранняя остановка — те же функции, что на проверке (forecast_h1.model).
"""

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path

from experiments.backtest import errors
from experiments.forecast_h1.model import Histories, build_histories, evaluate
from experiments.forecast_h1.run import cpu_name, metrics
from experiments.report import number, table
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "experiments" / "results" / "block2-forecast-final"
MODELS = ("SeasonalNaive", "FourWeekMean", "C2")
BASELINES = ("SeasonalNaive", "FourWeekMean")


def open_final_period(config: dict) -> tuple[dict, Histories]:
    """Единственное место, где финальный период становится видимым."""
    data, plan = config["data"], config["validation"]
    first, size = data["final_period_start_day"], plan["window_days"]
    expected = list(range(first, data["days"], size))
    if plan["window_starts_day"] != expected or expected[-1] + size != data["days"]:
        raise ValueError("окна должны подряд и целиком покрывать финальный период")
    opened = config | {"data": data | {"final_period_start_day": data["days"]}}
    return opened, build_histories(opened["data"])


def four_week_mean(history: dict[date, int], target: date, lags: list[int]) -> float:
    """Среднее четырёх предыдущих одноимённых дней недели, без округления."""
    return sum(history[target - timedelta(days=lag)] for lag in lags) / len(lags)


def predict(config: dict):
    opened, histories = open_final_period(config)
    predictions, windows, timings = evaluate(opened, histories)
    lags = config["controls"]["FourWeekMean"]["lags_days"]
    for row in predictions:
        history = histories[(row["seed"], row["series"])]
        row["FourWeekMean"] = round(four_week_mean(history, date.fromisoformat(row["date"]), lags), 6)
    order = ("window", "seed", "series", "as_of", "date", "actual", *config["features"], *MODELS)
    return [{k: row[k] for k in order} for row in predictions], windows, timings


def block(rows: list[dict], with_zero: bool = False) -> dict:
    result = {m: metrics(rows, m) for m in MODELS}
    if with_zero:  # диагностический ориентир, в сравнении моделей не участвует
        result["AlwaysZero"] = metrics([r | {"AlwaysZero": 0} for r in rows], "AlwaysZero")
    return result


def group(rows: list[dict], key: str) -> dict:
    values = list(dict.fromkeys(r[key] for r in rows))
    return {str(v): block([r for r in rows if r[key] == v]) for v in values}


def mae_delta(rows: list[dict], baseline: str) -> float:
    """MAE(C2) − MAE(baseline): отрицательное значение — C2 точнее."""
    pairs = lambda m: errors([(r[m], r["actual"]) for r in rows])["abs_error_sum"]
    return round((pairs("C2") - pairs(baseline)) / len(rows), 6)


def compare(predictions: list[dict], baseline: str) -> dict:
    def deltas(keys):
        cells: dict = {}
        for r in predictions:
            cells.setdefault(tuple(r[k] for k in keys), []).append(r)
        return {" / ".join(map(str, k)): mae_delta(v, baseline) for k, v in cells.items()}

    cells = deltas(("seed", "series", "window")).values()
    overall = mae_delta(predictions, baseline)
    base = metrics(predictions, baseline)["mae"]
    return {
        "mae_delta": overall,
        "mae_delta_percent": round(100 * overall / base, 3) if base else None,
        "by_window": deltas(("window",)),
        "by_seed": deltas(("seed",)),
        "by_series": deltas(("series",)),
        "cells": {"better": sum(d < -1e-9 for d in cells), "equal": sum(abs(d) <= 1e-9 for d in cells),
                  "worse": sum(d > 1e-9 for d in cells)},
    }


def summarize(config: dict, predictions: list[dict]) -> dict:
    slices = {}
    for label, series in config["analysis_slices"].items():
        rows = [r for r in predictions if r["series"] == series]
        parts = {"all_days": rows, "zero_actual_days": [r for r in rows if r["actual"] == 0],
                 "positive_actual_days": [r for r in rows if r["actual"] > 0]}
        slices[label] = {"series": series} | {
            name: {"all_windows": block(chosen, True),
                   "by_window": {str(w): block([r for r in chosen if r["window"] == w], True)
                                 for w in sorted({r["window"] for r in chosen})}}
            for name, chosen in parts.items() if chosen
        }
    return {
        "overall": block(predictions),
        "by_window": group(predictions, "window"),
        "by_series": group(predictions, "series"),
        "c2_versus": {b: compare(predictions, b) for b in BASELINES},
        "slices": slices,
    }


HEADER = ["Модель", "MAE, уп.", "WAPE", "Смещение, уп.", "MAE после округления", "Точек", "Сумма фактов"]


def rows_of(values: dict) -> list[list]:
    return [[name, number(b["mae"]), number(b["wape"]), f"{b['bias']:+.3f}", number(b["mae_rounded_packs"]),
             b["n"], b["actual_sum"]] for name, b in values.items()]


def render(config: dict, summary: dict, windows: list[dict]) -> str:
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"Все данные синтетические. {config['task']}. {config['protocol']}. "
        f"Основная метрика: {config['primary_metric']}. Смещение = прогноз − факт.\n",
        "## Все точки финального периода\n",
        table(HEADER, rows_of(summary["overall"])),
        "## C2 против бейзлайнов (разница MAE, отрицательная — C2 точнее)\n",
        table(["Против", "Всего", "%", "Окно 1", "Окно 2", "Ячеек seed × ряд × окно: ниже / равно / выше"],
              [[b, f"{c['mae_delta']:+.3f}", f"{c['mae_delta_percent']:+.1f}",
                f"{c['by_window']['1']:+.3f}", f"{c['by_window']['2']:+.3f}",
                f"{c['cells']['better']} / {c['cells']['equal']} / {c['cells']['worse']}"]
               for b, c in summary["c2_versus"].items()]),
        table(["Против", *[f"seed {s}" for s in config["data"]["seeds"]]],
              [[b, *[f"{c['by_seed'][str(s)]:+.3f}" for s in config["data"]["seeds"]]]
               for b, c in summary["c2_versus"].items()]),
        "## Окна\n",
        table(["Окно", "Обучение", "Ранняя остановка", "Оценка", "Деревьев C2", "Итераций пройдено"],
              [[w["window"], " … ".join(w["train_targets"]), " … ".join(w["early_stopping_targets"]),
                " … ".join(w["evaluation_targets"]), w["models"]["C2"]["trees_used"],
                w["models"]["C2"]["iterations_run"]] for w in windows]),
    ]
    for key, values in summary["by_window"].items():
        parts += [f"### Окно {key}\n", table(HEADER, rows_of(values))]
    parts.append("## Ряды\n")
    for series, values in summary["by_series"].items():
        parts += [f"### {series}\n", table(HEADER, rows_of(values))]
    parts.append("## Редкий и нулевой спрос\n\n`AlwaysZero` — диагностический ориентир, не кандидат.\n")
    titles = {"all_days": "все дни", "zero_actual_days": "дни без продаж", "positive_actual_days": "дни с продажами"}
    for data in summary["slices"].values():
        for part, title in titles.items():
            if part not in data:
                continue
            parts += [f"### {data['series']}, {title}\n", table(HEADER, rows_of(data[part]["all_windows"]))]
            for key, values in data[part]["by_window"].items():
                parts += [f"#### Окно {key}\n", table(HEADER, rows_of(values))]
    parts.append(
        "## Ограничения\n\n"
        "- Простые синтетические ряды; на реальный спрос и решения магазина выводы не переносятся.\n"
        "- Один финальный период из 28 дней и 5 seed; доверительные интервалы не строились.\n"
        "- Контроль FourWeekMean добавлен после просмотра проверки на валидации, до открытия финала.\n"
        "- Нет остатков и признака пустой полки. Влияние на излишек и план распределения не измерялось.\n"
    )
    return "\n".join(parts)


def run(config_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    predictions, windows, timings = predict(config)
    summary = summarize(config, predictions)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "windows.json", windows)
    write_csv(out / "predictions.csv", predictions)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, summary, windows), encoding="utf-8")
    sources = sorted([ROOT / "app" / "forecast.py", ROOT / "experiments" / "backtest.py",
                      *(ROOT / "experiments" / "forecast_h1").glob("*.py"), *HERE.glob("*.py")])
    write_json(out / "manifest.json", {
        "command": "uv run python -m experiments.forecast_final.run --out <каталог>",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("catboost", "numpy", "pandas", "scipy")},
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    })
    names = sorted(p.name for p in out.iterdir() if p.name not in ("timings.csv", "checksums.sha256"))
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    total = time.perf_counter() - started
    write_csv(out / "timings.csv", [*timings, {"window": "all", "model": "whole_run", "fit_seconds": f"{total:.4f}"}])
    seconds = sum(float(t["fit_seconds"]) for t in timings)
    print(f"точек {len(predictions)}; обучение C2 {seconds:.2f} с; весь прогон {total:.2f} с; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.resolve() == OUT.resolve() and OUT.exists() and any(OUT.iterdir()):
        raise SystemExit("финальные результаты уже сохранены; для повтора укажите другой каталог через --out")
    run(HERE / "config.json", args.out)


if __name__ == "__main__":
    main()
