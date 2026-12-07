"""FreshRetailNet-50K, первый проход: прогноз на D+1, только validation.

    uv run python -I experiments/freshretail/fetch.py
    uv run python -I experiments/freshretail/run.py

Сравниваются среднее четырёх одноимённых дней недели, CatBoost C2 и их смесь 50/50.
Public test (последние 7 дней) и официальный eval не оцениваются.
Все файлы результата, кроме timings.csv, детерминированы.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # при `python -I` каталог проекта нужно добавить явно
    sys.path.insert(0, str(ROOT))

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import date, timedelta
from importlib.metadata import version

from catboost import Pool

from experiments.backtest import errors
from experiments.forecast_final.run import four_week_mean
from experiments.forecast_h1.model import FEATURES, features, fit
from experiments.forecast_h1.run import cpu_name
from experiments.freshretail import data
from experiments.freshretail.fetch import data_path, sha256
from experiments.report import number, table
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "freshretail-val-pass1"


def periods(config: dict) -> dict:
    """Границы из конфига; проверяется, что они идут подряд и дают заявленную длину."""
    calendar = config["calendar"]
    spans = [[date.fromisoformat(d) for d in calendar[k]] for k in ("train", "validation", "public_test_reserved")]
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start != end + timedelta(days=1):
            raise ValueError("периоды должны идти подряд без пересечений")
    if sum((b - a).days + 1 for a, b in spans) != calendar["expected_days"]:
        raise ValueError("периоды не покрывают календарь")

    def days(a, b):
        return [a + timedelta(days=i) for i in range((b - a).days + 1)]

    train, validation = days(*spans[0]), days(*spans[1])
    tail = config["early_stopping_days"]
    return {
        "first": train[0],
        "last_visible": validation[-1],
        "train_targets": train[7:-tail],
        "early_stopping_targets": train[-tail:],
        "validation_targets": validation,
    }


def predict(config: dict, sales: dict, stock: dict):
    """sales и stock ограничены концом validation. Модель обучается один раз."""
    p = periods(config)
    if tuple(config["features"]) != FEATURES:
        raise ValueError("состав признаков отличается от кода")
    model, seconds = fit(config, "C2", sales, p["train_targets"], p["early_stopping_targets"])
    rows = []
    for (store, product), history in sales.items():
        for target in p["validation_targets"]:
            count, hours_24 = stock[(store, product)][target]
            rows.append(dict(
                store_id=store, product_id=product, as_of=(target - timedelta(days=1)).isoformat(),
                date=target.isoformat(), actual=round(history[target], 6),
                **dict(zip(FEATURES, features(history, target))),
                FourWeekMean=round(four_week_mean(history, target, config["four_week_mean_lags"]), 6),
                # Только для разбора результатов:
                stock_hour6_22_cnt=count, out_of_stock_hours_24=hours_24,
            ))
    pool = Pool([[r[f] for f in FEATURES] for r in rows],
                cat_features=[FEATURES.index(f) for f in config["categorical_features"]],
                feature_names=list(FEATURES))
    weights = config["blend_weights"]
    for row, value in zip(rows, model.predict(pool)):
        row["C2"] = round(max(float(value), 0.0), 6)
        row["Blend"] = round(sum(weights[name] * row[name] for name in weights), 6)
        for name in ("mean_7", "zero_rate_7", "lag_1", "lag_7"):
            row[name] = round(row[name], 6)
    training = {
        "train_targets": [d.isoformat() for d in (p["train_targets"][0], p["train_targets"][-1])],
        "early_stopping_targets": [d.isoformat() for d in (p["early_stopping_targets"][0], p["early_stopping_targets"][-1])],
        "validation_targets": [d.isoformat() for d in (p["validation_targets"][0], p["validation_targets"][-1])],
        "train_rows": len(p["train_targets"]) * len(sales),
        "early_stopping_rows": len(p["early_stopping_targets"]) * len(sales),
        "iterations_run": len(model.get_evals_result()["validation"]["RMSE"]),
        "trees_used": model.tree_count_,
        "feature_importance": {f: round(float(v), 4) for f, v in zip(FEATURES, model.get_feature_importance())},
    }
    return rows, training, seconds


def metrics(rows: list[dict], model: str) -> dict:
    result = errors([(r[model], r["actual"]) for r in rows])
    n = len(rows)
    return {
        "predictions": n,
        "pairs": len({(r["store_id"], r["product_id"]) for r in rows}),
        "actual_sum": round(result["actual_sum"], 6),
        "mae": result["mae"],
        "wape": result["wape"],
        "bias": round(sum(r[model] - r["actual"] for r in rows) / n, 6),
        "under_share": round(sum(r[model] < r["actual"] for r in rows) / n, 6),
        "over_share": round(sum(r[model] > r["actual"] for r in rows) / n, 6),
    }


def summarize(config: dict, rows: list[dict]) -> dict:
    names = config["candidates_order"]

    def block(chosen):
        return {m: metrics(chosen, m) for m in names}

    overall = block(rows)
    winner = min(names, key=lambda m: round(overall[m]["mae"], 6))  # при равенстве — первый по порядку
    base = overall["FourWeekMean"]["mae"]
    availability = {
        "full": [r for r in rows if r["stock_hour6_22_cnt"] == 0],
        "absent": [r for r in rows if r["stock_hour6_22_cnt"] > 0],
        # Дополнительные разрезы:
        "absent_all_16_hours": [r for r in rows if r["stock_hour6_22_cnt"] == 16],
        "full_all_24_hours": [r for r in rows if r["out_of_stock_hours_24"] == 0],
        "full_with_sales": [r for r in rows if r["stock_hour6_22_cnt"] == 0 and r["actual"] > 0],
    }
    by_date = {d: block([r for r in rows if r["date"] == d]) for d in sorted({r["date"] for r in rows})}
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["store_id"], r["product_id"]), []).append(r)
    versus = {}
    for name in names[1:]:
        deltas = [sum(abs(r[name] - r["actual"]) - abs(r["FourWeekMean"] - r["actual"]) for r in c) for c in cells.values()]
        versus[name] = {
            "mae_change": round(overall[name]["mae"] - base, 6),
            "mae_reduction_percent": round(100 * (base - overall[name]["mae"]) / base, 3),
            "pairs_better": sum(d < -1e-9 for d in deltas),
            "pairs_equal": sum(abs(d) <= 1e-9 for d in deltas),
            "pairs_worse": sum(d > 1e-9 for d in deltas),
            "days_better": sum(b[name]["mae"] < b["FourWeekMean"]["mae"] for b in by_date.values()),
            "days": len(by_date),
        }
    components = min(overall["FourWeekMean"]["mae"], overall["C2"]["mae"])
    return {
        "overall": overall,
        "availability": {k: block(v) for k, v in availability.items() if v},
        "by_date": by_date,
        "versus_four_week_mean": versus,
        "selection": {
            "winner": winner,
            "winner_mae_reduction_percent_vs_four_week_mean": round(100 * (base - overall[winner]["mae"]) / base, 3),
            "blend_mae_minus_best_component": round(overall["Blend"]["mae"] - components, 6),
            "blend_helped": overall["Blend"]["mae"] < components,
        },
    }


HEADER = ["Прогноз", "MAE, норм. ед.", "WAPE", "Смещение", "Занижает, доля", "Пар", "Прогнозов"]


def rows_of(block: dict) -> list[list]:
    return [[m, number(b["mae"], 4), number(b["wape"]), f"{b['bias']:+.4f}", f"{b['under_share']:.1%}",
             b["pairs"], b["predictions"]] for m, b in block.items()]


def render(config: dict, summary: dict, calendar: dict, training: dict) -> str:
    d, s = config["dataset"], summary["selection"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"Данные: [{d['id']}](https://huggingface.co/datasets/{d['id']}), Dingdong-Inc, {d['license']}, "
        f"ревизия `{d['revision']}`, только `{d['file']}`. Выборка пар и прогнозы в этом каталоге — производные "
        "от этих данных. Продажи нормализованы авторами; MAE указана в нормализованных единицах.\n",
        f"Задача: {config['task']}. Критерий: {config['selection_rule']}.\n",
        f"Календарь train: {calendar['first_date']} … {calendar['last_date']}, {calendar['unique_dates']} дней, "
        f"{calendar['pairs']} пар, разрывов {calendar['calendar_gaps']}, дубликатов {calendar['duplicate_pair_dates']}, "
        f"неполных пар {calendar['pairs_without_all_dates']}.\n",
        f"Выборка {config['sample']['pairs']} пар (seed {config['sample']['seed']}). Обучение "
        f"{' … '.join(training['train_targets'])}, ранняя остановка {' … '.join(training['early_stopping_targets'])}, "
        f"validation {' … '.join(training['validation_targets'])}. Public test "
        f"{' … '.join(config['calendar']['public_test_reserved'])} и официальный eval не оценивались. "
        f"CatBoost: деревьев {training['trees_used']}, итераций пройдено {training['iterations_run']}.\n",
        "## Validation, все точки\n\nСмещение = прогноз − факт.\n",
        table(HEADER, rows_of(summary["overall"])),
        f"Победитель по критерию: **{s['winner']}**, MAE ниже среднего четырёх недель на "
        f"{s['winner_mae_reduction_percent_vs_four_week_mean']:.2f} %. Смесь "
        f"{'точнее' if s['blend_helped'] else 'не точнее'} лучшего из двух компонентов "
        f"(разница MAE {s['blend_mae_minus_best_component']:+.4f}).\n",
        table(["Против FourWeekMean", "Изменение MAE", "Снижение, %", "Пар лучше / равно / хуже", "Дней лучше"],
              [[m, f"{v['mae_change']:+.4f}", f"{v['mae_reduction_percent']:.2f}",
                f"{v['pairs_better']} / {v['pairs_equal']} / {v['pairs_worse']}", f"{v['days_better']} из {v['days']}"]
               for m, v in summary["versus_four_week_mean"].items()]),
        "## Наличие в прогнозируемый день (только разбор)\n",
    ]
    titles = {
        "full": "Полное наличие: 0 часов отсутствия с 6 до 22",
        "absent": "Отсутствие: хотя бы один час с 6 до 22",
        "absent_all_16_hours": "Дополнительно: отсутствие все 16 часов",
        "full_all_24_hours": "Дополнительно: ни одного часа отсутствия за 24 часа",
        "full_with_sales": "Дополнительно: полное наличие и ненулевые продажи",
    }
    for key, block in summary["availability"].items():
        parts += [f"### {titles[key]}\n", table(HEADER, rows_of(block))]
    parts.append("## По датам validation\n")
    parts.append(table(["Дата", *[f"MAE {m}" for m in config["candidates_order"]]],
                       [[day, *[number(b[m]["mae"], 4) for m in config["candidates_order"]]]
                        for day, b in summary["by_date"].items()]))
    parts.append(
        "## Ограничения\n\n"
        "- Продажи в часы отсутствия занижают спрос; обучение и оценка идут по продажам, не по восстановленному спросу.\n"
        "- Только 1000 пар из train и 14 дней validation; доверительные интервалы не строились.\n"
        "- Признаки — лаги продаж и день недели. Наличие прошлых дней, скидки, акции, праздники и погода не используются.\n"
        "- Победитель выбран по этому же validation, поэтому его оценка оптимистична.\n"
        "- Влияние на излишек, решения магазина и план распределения не измерялось.\n"
    )
    return "\n".join(parts)


def run(config_path: Path, parquet: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    found = sha256(parquet)
    if found != config["dataset"]["sha256"]:
        raise SystemExit(f"файл данных отличается от зафиксированной ревизии: {found}")
    p = periods(config)
    calendar = data.check_calendar(parquet, config["calendar"]["expected_days"])
    if (calendar["first_date"], calendar["last_date"]) != (config["calendar"]["train"][0], config["calendar"]["public_test_reserved"][1]):
        raise SystemExit(f"фактические даты отличаются от конфига: {calendar}")
    chosen = data.sample_pairs(data.all_pairs(parquet), config["sample"]["pairs"], config["sample"]["seed"])
    sales, stock = data.load(parquet, [(s, q) for s, q, _ in chosen], p["first"], p["last_visible"])
    rows, training, seconds = predict(config, sales, stock)
    summary = summarize(config, rows)

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "calendar.json", calendar)
    write_csv(out / "pairs.csv", [dict(store_id=s, product_id=q, sha256=h) for s, q, h in chosen])
    write_csv(out / "predictions.csv", rows)
    write_json(out / "training.json", training)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, summary, calendar, training), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), ROOT / "experiments" / "forecast_h1" / "model.py",
                      ROOT / "experiments" / "forecast_final" / "run.py", ROOT / "experiments" / "backtest.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/freshretail/run.py",
        "dataset_revision": config["dataset"]["revision"],
        "dataset_sha256": found,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("catboost", "numpy", "pandas", "pyarrow")},
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    })
    names = sorted(f.name for f in out.iterdir() if f.name not in ("timings.csv", "checksums.sha256"))
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    total = time.perf_counter() - started
    write_csv(out / "timings.csv", [dict(step="fit_C2", seconds=f"{seconds:.4f}"), dict(step="whole_run", seconds=f"{total:.4f}")])
    print(f"прогнозов {len(rows)}, пар {len(sales)}; обучение {seconds:.2f} с, весь прогон {total:.1f} с; "
          f"{summary['selection']}; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="путь к train.parquet; по умолчанию каталог fetch")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    config_path = HERE / "config.json"
    parquet = args.data or data_path(json.loads(config_path.read_text(encoding="utf-8")))
    if not parquet.exists():
        raise SystemExit("нет данных: uv run python -I experiments/freshretail/fetch.py")
    run(config_path, parquet, args.out)


if __name__ == "__main__":
    main()
