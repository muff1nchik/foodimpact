"""FreshRetailNet-50K, public test 19–25 июня 2024: CatBoost C2 против среднего четырёх недель.

    uv run python -I experiments/freshretail/fetch.py
    uv run python -I experiments/freshretail_test/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/freshretail_test/verify.py

Протокол зафиксирован в config.json до чтения продаж тестовой недели. Без --out результаты
пишутся в experiments/results/freshretail-public-test и повторно не перезаписываются.
Все файлы результата, кроме timings.csv, детерминированы.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # при `python -I` каталог проекта нужно добавить явно
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import date, timedelta
from importlib.metadata import version

from catboost import CatBoostRegressor, Pool

from experiments.forecast_final.run import four_week_mean
from experiments.forecast_h1.model import FEATURES, features, rows as feature_rows
from experiments.forecast_h1.run import cpu_name
from experiments.freshretail import data
from experiments.freshretail.fetch import data_path, sha256
from experiments.report import number, table
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "freshretail-public-test"
BASE, MODEL = "FourWeekMean", "C2"


def days(first: str, last: str) -> list[date]:
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]


def periods(config: dict) -> dict:
    calendar = config["calendar"]
    train, test = days(*calendar["train_targets"]), days(*calendar["test"])
    first = date.fromisoformat(calendar["history_from"])
    if train[0] != first + timedelta(days=7) or test[0] != train[-1] + timedelta(days=1):
        raise ValueError("границы периодов не согласованы")
    return {"first": first, "train_targets": train, "test_targets": test}


def saved_pairs(config: dict) -> list[tuple[int, int]]:
    spec = config["pairs"]
    path = ROOT / spec["file"]
    if sha256(path) != spec["sha256"]:
        raise SystemExit("pairs.csv отличается от зафиксированного в протоколе")
    with path.open(encoding="utf-8", newline="") as f:
        pairs = [(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)]
    if len(pairs) != spec["count"] or len(set(pairs)) != len(pairs):
        raise SystemExit("в pairs.csv не то число пар")
    return pairs


def visible(sales: dict, before: date) -> dict:
    """История, известная вечером дня before-1."""
    return {pair: {d: v for d, v in history.items() if d < before} for pair, history in sales.items()}


def train(config: dict, sales: dict):
    """Одно обучение с фиксированным числом деревьев; дни тестовой недели отрезаются заранее."""
    p = periods(config)
    if tuple(config["features"]) != FEATURES:
        raise ValueError("состав признаков отличается от кода")
    params = config["c2_params"]
    if "early_stopping_rounds" in params or params["use_best_model"]:
        raise ValueError("ранняя остановка должна быть отключена")
    x, y = feature_rows(visible(sales, p["test_targets"][0]), p["train_targets"])
    pool = Pool(x, y, cat_features=[FEATURES.index(f) for f in config["categorical_features"]],
                feature_names=list(FEATURES))
    model = CatBoostRegressor(**params, verbose=False, allow_writing_files=False)
    started = time.perf_counter()
    model.fit(pool)
    seconds = time.perf_counter() - started
    if model.tree_count_ != params["iterations"]:
        raise RuntimeError(f"деревьев {model.tree_count_}, ожидалось {params['iterations']}")
    info = {
        "train_targets": [p["train_targets"][0].isoformat(), p["train_targets"][-1].isoformat()],
        "train_days": len(p["train_targets"]),
        "train_rows": len(y),
        "trees_used": model.tree_count_,
        "early_stopping": False,
        "feature_importance": {f: round(float(v), 4) for f, v in zip(FEATURES, model.get_feature_importance())},
    }
    return model, info, seconds


def forecast(config: dict, model, sales: dict, stock: dict, targets: list[date]) -> list[dict]:
    """День за днём: на дату target передаётся только история до target-1."""
    categorical = [FEATURES.index(f) for f in config["categorical_features"]]
    result = []
    for target in targets:
        known = visible(sales, target)
        batch = []
        for (store, product), history in known.items():
            batch.append(dict(
                store_id=store, product_id=product, as_of=(target - timedelta(days=1)).isoformat(),
                date=target.isoformat(), actual=None,
                **dict(zip(FEATURES, features(history, target))),
                FourWeekMean=round(four_week_mean(history, target, config["four_week_mean_lags"]), 6),
            ))
        pool = Pool([[r[f] for f in FEATURES] for r in batch], cat_features=categorical,
                    feature_names=list(FEATURES))
        for row, value in zip(batch, model.predict(pool)):
            row[MODEL] = round(max(float(value), 0.0), 6)
        # Факт и наличие дня присоединяются после того, как прогнозы дня построены.
        for row in batch:
            pair = (row["store_id"], row["product_id"])
            row["actual"] = round(sales[pair][target], 6)
            row["stock_hour6_22_cnt"], row["out_of_stock_hours_24"] = stock[pair][target]
            for name in ("lag_1", "lag_7", "mean_7", "zero_rate_7"):
                row[name] = round(row[name], 6)
        result += batch
    order = {pair: i for i, pair in enumerate(sales)}
    return sorted(result, key=lambda r: (order[(r["store_id"], r["product_id"])], r["date"]))


def metrics(rows: list[dict], method: str) -> dict:
    n = len(rows)
    absolute = sum(abs(r[method] - r["actual"]) for r in rows)
    actual = sum(r["actual"] for r in rows)
    return {
        "predictions": n,
        "pairs": len({(r["store_id"], r["product_id"]) for r in rows}),
        "days": len({r["date"] for r in rows}),
        "mean_actual": actual / n,
        "mae": absolute / n,
        "wape": absolute / actual if actual else None,
        "bias": sum(r[method] - r["actual"] for r in rows) / n,
        "under_share": sum(r[method] < r["actual"] for r in rows) / n,
        "mean_underforecast": sum(max(r["actual"] - r[method], 0.0) for r in rows) / n,
    }


def compare(rows: list[dict]) -> dict:
    """Все разрезы одной выборки прогнозов: оба метода, пары и дни в пользу C2."""
    def block(chosen):
        return {m: metrics(chosen, m) for m in (BASE, MODEL)}

    def groups(key):
        found: dict = {}
        for r in rows:
            found.setdefault(key(r), []).append(r)
        return found

    def wins(grouped):
        deltas = [sum(abs(r[MODEL] - r["actual"]) - abs(r[BASE] - r["actual"]) for r in g) for g in grouped.values()]
        return {"c2_better": sum(d < -1e-9 for d in deltas), "equal": sum(abs(d) <= 1e-9 for d in deltas),
                "c2_worse": sum(d > 1e-9 for d in deltas), "total": len(deltas)}

    overall = block(rows)
    difference = overall[MODEL]["mae"] - overall[BASE]["mae"]
    availability = {
        "full": [r for r in rows if r["stock_hour6_22_cnt"] == 0],
        "absent": [r for r in rows if r["stock_hour6_22_cnt"] > 0],
    }
    return {
        "overall": overall,
        "mae_difference_c2_minus_four_week": difference,
        "mae_relative_difference_percent": 100 * difference / overall[BASE]["mae"],
        "mae_reduction_percent": -100 * difference / overall[BASE]["mae"],
        "pairs": wins(groups(lambda r: (r["store_id"], r["product_id"]))),
        "days": wins(groups(lambda r: r["date"])),
        "availability": {k: block(v) for k, v in availability.items() if v},
        "by_date": {d: block(g) for d, g in sorted(groups(lambda r: r["date"]).items())},
    }


def validation_reference(config: dict) -> dict:
    """Те же метрики по сохранённым прогнозам validation (там C2 обучен на более коротком периоде)."""
    folder = ROOT / config["validation_reference"]["dir"]
    expected = dict(line.split("  ")[::-1] for line in (folder / "checksums.sha256").read_text().splitlines())
    if sha256(folder / "predictions.csv") != expected["predictions.csv"]:
        raise SystemExit("сохранённые прогнозы validation изменены")
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as f:
        rows = [dict(store_id=int(r["store_id"]), product_id=int(r["product_id"]), date=r["date"],
                     actual=float(r["actual"]), FourWeekMean=float(r[BASE]), C2=float(r[MODEL]),
                     stock_hour6_22_cnt=int(r["stock_hour6_22_cnt"])) for r in csv.DictReader(f)]
    result = compare(rows)
    if abs(result["mae_reduction_percent"] - config["validation_reference"]["mae_reduction_percent"]) > 0.001:
        raise SystemExit("выигрыш на validation не совпал с протоколом")
    del result["by_date"]
    return result


HEADER = ["Метод", "MAE, норм. ед.", "WAPE", "Смещение", "Занижает, доля", "Средний недопрогноз", "Прогнозов", "Пар"]
NAMES = {BASE: "Среднее четырёх одноимённых дней", MODEL: "CatBoost C2"}


def rows_of(block: dict) -> list[list]:
    return [[NAMES[m], number(b["mae"], 4), number(b["wape"]), f"{b['bias']:+.4f}", f"{b['under_share']:.1%}",
             number(b["mean_underforecast"], 4), b["predictions"], b["pairs"]] for m, b in block.items()]


def render(config: dict, summary: dict, training: dict) -> str:
    test, val, d = summary["test"], summary["validation"], config["dataset"]
    pairs, by_day = test["pairs"], test["days"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"Данные: [{d['id']}](https://huggingface.co/datasets/{d['id']}), Dingdong-Inc, {d['license']}, ревизия "
        f"`{d['revision']}`, `{d['file']}`. Прогнозы — производные от этих данных. Продажи нормализованы "
        "авторами; MAE и недопрогноз — в нормализованных единицах.\n",
        f"Протокол записан {config['protocol_fixed_at']}. Те же {config['pairs']['count']} пар, "
        f"public test {' … '.join(config['calendar']['test'])}, прогноз на день вперёд. C2 обучен один раз на "
        f"{' … '.join(training['train_targets'])} ({training['train_rows']} строк), деревьев "
        f"{training['trees_used']}, без ранней остановки.\n",
        "## Все прогнозы\n\nСмещение = прогноз − факт. Средний недопрогноз = среднее max(факт − прогноз, 0).\n",
        table(HEADER, rows_of(test["overall"])),
        f"Разница MAE (C2 − четыре недели): {test['mae_difference_c2_minus_four_week']:+.4f}, относительная "
        f"{test['mae_relative_difference_percent']:+.2f} %. C2 точнее в {pairs['c2_better']} парах из {pairs['total']} "
        f"(равно {pairs['equal']}, хуже {pairs['c2_worse']}) и в {by_day['c2_better']} днях из {by_day['total']}.\n",
        "## Дни полного наличия с 6 до 22 (только разбор)\n",
        table(HEADER, rows_of(test["availability"]["full"])),
        "## Дни с отсутствием хотя бы один час с 6 до 22 (только разбор)\n",
        table(HEADER, rows_of(test["availability"]["absent"])) if "absent" in test["availability"] else "Нет таких дней.\n",
        "## Сравнение с validation\n\nНа validation C2 был обучен на более коротком периоде; "
        "validation — 14 дней, public test — 7.\n",
        table(["Показатель", "Validation", "Public test"], [
            ["Снижение MAE у C2, %", f"{val['mae_reduction_percent']:.2f}", f"{test['mae_reduction_percent']:.2f}"],
            *[[f"MAE, {NAMES[m]}", number(val["overall"][m]["mae"], 4), number(test["overall"][m]["mae"], 4)]
              for m in (BASE, MODEL)],
            *[[f"Полное наличие: занижает, {NAMES[m]}", f"{val['availability']['full'][m]['under_share']:.1%}",
               f"{test['availability']['full'][m]['under_share']:.1%}"] for m in (BASE, MODEL)],
            *[[f"Полное наличие: средний недопрогноз, {NAMES[m]}",
               number(val["availability"]["full"][m]["mean_underforecast"], 4),
               number(test["availability"]["full"][m]["mean_underforecast"], 4)] for m in (BASE, MODEL)],
        ]),
        "## По дням\n",
        table(["Дата", "MAE четыре недели", "MAE C2", "Разница, %"],
              [[day, number(b[BASE]["mae"], 4), number(b[MODEL]["mae"], 4),
                f"{100 * (b[MODEL]['mae'] - b[BASE]['mae']) / b[BASE]['mae']:+.1f}"]
               for day, b in test["by_date"].items()]),
        "## Ограничения\n\n"
        "- Одна неделя и 1000 пар из train; каждый день недели встречается один раз; доверительные интервалы не строились.\n"
        "- Прогнозируются наблюдаемые продажи, не спрос: при отсутствии товара они занижены, в том числе в обучении и лагах.\n"
        "- Public test теперь просмотрен и для подбора не используется.\n"
        "- Влияние на излишек, решения магазина и план распределения не измерялось.\n",
    ]
    return "\n".join(parts)


def run(config_path: Path, parquet: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    found = sha256(parquet)
    if found != config["dataset"]["sha256"]:
        raise SystemExit(f"файл данных отличается от зафиксированной ревизии: {found}")
    p = periods(config)
    data.check_calendar(parquet, 90)
    pairs = saved_pairs(config)
    reference = validation_reference(config)
    sales, stock = data.load(parquet, pairs, p["first"], p["test_targets"][-1])
    model, training, seconds = train(config, sales)
    rows = forecast(config, model, sales, stock, p["test_targets"])
    if len(rows) != len(pairs) * len(p["test_targets"]):
        raise RuntimeError("не то число прогнозов")
    summary = {"test": compare(rows), "validation": reference}

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_csv(out / "predictions.csv", rows)
    write_json(out / "training.json", training)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, summary, training), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), *(ROOT / "experiments" / "freshretail").glob("*.py"),
                      ROOT / "experiments" / "forecast_h1" / "model.py",
                      ROOT / "experiments" / "forecast_final" / "run.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/freshretail_test/run.py",
        "dataset_revision": config["dataset"]["revision"],
        "dataset_sha256": found,
        "pairs_sha256": config["pairs"]["sha256"],
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("catboost", "numpy", "pandas", "pyarrow")},
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "source_sha256": {str(f.relative_to(ROOT)): sha256(f) for f in sources},
    })
    names = sorted(f.name for f in out.iterdir() if f.name not in ("timings.csv", "checksums.sha256"))
    (out / "checksums.sha256").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names))
    total = time.perf_counter() - started
    write_csv(out / "timings.csv", [dict(step="fit_C2", seconds=f"{seconds:.4f}"), dict(step="whole_run", seconds=f"{total:.4f}")])
    test = summary["test"]
    print(f"прогнозов {len(rows)}, пар {len(pairs)}; MAE четыре недели {test['overall'][BASE]['mae']:.6f}, "
          f"C2 {test['overall'][MODEL]['mae']:.6f}; обучение {seconds:.2f} с, прогон {total:.1f} с; результаты: {out}")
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
    if args.out.resolve() == OUT.resolve() and (OUT / "summary.json").exists():
        raise SystemExit("результаты public test уже сохранены; для повтора укажите --out")
    run(config_path, parquet, args.out)


if __name__ == "__main__":
    main()
