"""FreshRetailNet-50K, финальная проверка на официальном eval: CatBoost C2 против среднего четырёх недель.

    uv run python -I experiments/freshretail/fetch.py
    uv run python -I experiments/freshretail_eval/fetch.py
    uv run python -I experiments/freshretail_eval/check.py
    uv run python -I experiments/freshretail_eval/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/freshretail_eval/verify.py

Протокол зафиксирован в config.json до скачивания eval. Без --out результаты пишутся в
experiments/results/freshretail-official-eval и повторно не перезаписываются.
Все файлы результата, кроме timings.csv, детерминированы.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import timedelta
from importlib.metadata import version

from experiments.forecast_h1.run import cpu_name
from experiments.freshretail import data
from experiments.freshretail.fetch import data_path, sha256
from experiments.freshretail_eval import check
from experiments.freshretail_eval.fetch import eval_path
from experiments.freshretail_test import run as pt
from experiments.report import number, table
from experiments.run import write_csv, write_json

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "freshretail-official-eval"
BASE, MODEL = pt.BASE, pt.MODEL


def forecasts(config: dict, train_path: Path, test_path: Path, pairs: list):
    """История из train, дни проверки из test_path; одно обучение, прогноз день за днём."""
    p = pt.periods(config)
    last_train, targets = p["train_targets"][-1], p["test_targets"]
    sales, stock = data.load(train_path, pairs, p["first"], last_train)
    new_sales, new_stock = data.load(test_path, pairs, targets[0], targets[-1])
    for pair in pairs:
        sales[pair] |= new_sales[pair]
        stock[pair] |= new_stock[pair]
    model, training, seconds = pt.train(config, sales)  # дни проверки отрезаются внутри
    return pt.forecast(config, model, sales, stock, targets), training, seconds


def by_pair(rows: list[dict]) -> list[dict]:
    grouped: dict = {}
    for r in rows:
        grouped.setdefault((r["store_id"], r["product_id"]), []).append(r)
    result = []
    for (store, product), chosen in grouped.items():
        base, model = pt.metrics(chosen, BASE), pt.metrics(chosen, MODEL)
        result.append(dict(
            store_id=store, product_id=product, predictions=len(chosen),
            full_availability_days=sum(r["stock_hour6_22_cnt"] == 0 for r in chosen),
            mean_actual=round(base["mean_actual"], 9),
            mae_four_week=round(base["mae"], 9), mae_c2=round(model["mae"], 9),
            bias_four_week=round(base["bias"], 9), bias_c2=round(model["bias"], 9),
            mae_difference=round(model["mae"] - base["mae"], 9),
        ))
    return result


def saved_period(config: dict, key: str) -> dict:
    """Метрики прежнего периода пересчитываются из его сохранённых прогнозов."""
    folder = ROOT / config["combined_table"][key]
    expected = dict(line.split("  ")[::-1] for line in (folder / "checksums.sha256").read_text().splitlines())
    for name in ("predictions.csv", "training.json"):
        if sha256(folder / name) != expected[name]:
            raise SystemExit(f"сохранённый результат изменён: {folder / name}")
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as f:
        rows = [dict(store_id=int(r["store_id"]), product_id=int(r["product_id"]), date=r["date"],
                     actual=float(r["actual"]), FourWeekMean=float(r[BASE]), C2=float(r[MODEL]),
                     stock_hour6_22_cnt=int(r["stock_hour6_22_cnt"])) for r in csv.DictReader(f)]
    training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    return period_row(pt.compare(rows), training)


def period_row(result: dict, training: dict) -> dict:
    full = result["availability"]["full"]
    dates = sorted(result["by_date"])
    return {
        "dates": [dates[0], dates[-1]],
        "train_targets": training["train_targets"],
        "early_stopping_targets": training.get("early_stopping_targets"),
        "predictions": result["overall"][BASE]["predictions"],
        "mean_actual": result["overall"][BASE]["mean_actual"],
        "overall": result["overall"],
        "full": full,
        "mae_relative_difference_percent": result["mae_relative_difference_percent"],
        "pairs": result["pairs"],
        "days": result["days"],
    }


PERIODS = {"validation": "Validation", "public_test": "Public test", "official_eval": "Официальный eval"}


def combined_table(combined: dict) -> str:
    columns = [combined[k] for k in PERIODS]
    lines = [
        ("Даты", lambda c: " … ".join(c["dates"])),
        ("Обучение C2, целевые дни", lambda c: " … ".join(c["train_targets"])
         + (" (+ ранняя остановка)" if c["early_stopping_targets"] else "")),
        ("Прогнозов на метод", lambda c: c["predictions"]),
        ("Пар", lambda c: c["overall"][BASE]["pairs"]),
        ("Средние продажи", lambda c: number(c["mean_actual"], 4)),
        ("MAE, среднее четырёх недель", lambda c: number(c["overall"][BASE]["mae"], 4)),
        ("MAE, C2", lambda c: number(c["overall"][MODEL]["mae"], 4)),
        ("Разница MAE C2 к четырём неделям, %", lambda c: f"{c['mae_relative_difference_percent']:+.2f}"),
        ("WAPE, четыре недели / C2", lambda c: f"{number(c['overall'][BASE]['wape'])} / {number(c['overall'][MODEL]['wape'])}"),
        ("Смещение, четыре недели / C2", lambda c: f"{c['overall'][BASE]['bias']:+.4f} / {c['overall'][MODEL]['bias']:+.4f}"),
        ("C2 точнее: пар", lambda c: f"{c['pairs']['c2_better']} из {c['pairs']['total']}"),
        ("C2 точнее: дней", lambda c: f"{c['days']['c2_better']} из {c['days']['total']}"),
        ("Полное наличие: прогнозов", lambda c: c["full"][BASE]["predictions"]),
        ("Полное наличие: занижает, четыре недели / C2",
         lambda c: f"{c['full'][BASE]['under_share']:.1%} / {c['full'][MODEL]['under_share']:.1%}"),
        ("Полное наличие: средний недопрогноз, четыре недели / C2",
         lambda c: f"{number(c['full'][BASE]['mean_underforecast'], 4)} / {number(c['full'][MODEL]['mean_underforecast'], 4)}"),
    ]
    return table(["Показатель", *PERIODS.values()], [[title, *[f(c) for c in columns]] for title, f in lines])


def render(config: dict, summary: dict, coverage: dict, training: dict) -> str:
    result, d = summary["test"], config["dataset"]
    pairs, by_day = result["pairs"], result["days"]
    n = result["overall"][BASE]["predictions"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"Данные: [{d['id']}](https://huggingface.co/datasets/{d['id']}), Dingdong-Inc, {d['license']}, ревизия "
        f"`{d['revision']}`, `{d['file']}` и `{d['eval_file']}`. Прогнозы — производные от этих данных. "
        "Продажи нормализованы авторами; MAE и недопрогноз — в нормализованных единицах.\n",
        f"Протокол записан {config['protocol_fixed_at']}. Те же {config['pairs']['count']} пар, eval "
        f"{' … '.join(config['calendar']['test'])}, прогноз на день вперёд, {n} прогнозов на метод. C2 обучен один раз "
        f"на {' … '.join(training['train_targets'])} ({training['train_rows']} строк), деревьев "
        f"{training['trees_used']}, без ранней остановки.\n",
        f"Покрытие (только ключи и даты): eval {coverage['eval']['first_date']} … {coverage['eval']['last_date']}, "
        f"{coverage['eval']['pairs']} пар, {coverage['eval']['rows']} строк, пересечений с train "
        f"{len(coverage['overlap_dates'])}, разрывов {coverage['eval']['calendar_gaps']}, повторов "
        f"{coverage['eval']['duplicate_pair_dates']}; выбранных пар отсутствует "
        f"{coverage['selected_pairs']['eval']['missing']}.\n",
        "## Все прогнозы eval\n\nСмещение = прогноз − факт. Средний недопрогноз = среднее max(факт − прогноз, 0).\n",
        table(pt.HEADER, pt.rows_of(result["overall"])),
        f"Разница MAE (C2 − четыре недели): {result['mae_difference_c2_minus_four_week']:+.4f}, относительная "
        f"{result['mae_relative_difference_percent']:+.2f} %. C2 точнее в {pairs['c2_better']} парах из "
        f"{pairs['total']} (равно {pairs['equal']}, хуже {pairs['c2_worse']}) и в {by_day['c2_better']} днях из "
        f"{by_day['total']}. Результаты по каждой паре — `by_pair.csv`.\n",
        "## Полное наличие с 6 до 22 (только разбор)\n",
        table(pt.HEADER, pt.rows_of(result["availability"]["full"])),
        "## Отсутствие хотя бы один час с 6 до 22 (только разбор)\n",
        table(pt.HEADER, pt.rows_of(result["availability"]["absent"])) if "absent" in result["availability"] else "Нет таких дней.\n",
        "## По дням eval\n",
        table(["Дата", "MAE четыре недели", "MAE C2", "Разница, %", "Смещение: четыре недели / C2",
               "Полное наличие: недопрогноз четыре недели / C2"],
              [[day, number(b[BASE]["mae"], 4), number(b[MODEL]["mae"], 4),
                f"{100 * (b[MODEL]['mae'] - b[BASE]['mae']) / b[BASE]['mae']:+.1f}",
                f"{b[BASE]['bias']:+.4f} / {b[MODEL]['bias']:+.4f}",
                f"{number(summary['full_by_date'][day][BASE]['mean_underforecast'], 4)} / "
                f"{number(summary['full_by_date'][day][MODEL]['mean_underforecast'], 4)}"
                if day in summary["full_by_date"] else "н/д"]
               for day, b in result["by_date"].items()]),
        "## Три периода\n",
        combined_table(summary["combined"]),
        "Периоды различаются длиной (14, 7 и 7 дней) и объёмом обучения C2.\n",
        "## Ограничения\n\n"
        "- 1000 пар из 50 000; eval — одна неделя, каждый день недели один раз; доверительные интервалы не строились.\n"
        "- Прогнозируются наблюдаемые продажи, не спрос: при отсутствии товара они занижены, в том числе в обучении и лагах.\n"
        "- Все три периода идут подряд в одном датасете; перенос на другие сети, сезоны и товары не проверялся.\n"
        "- Eval теперь просмотрен и для подбора не используется.\n"
        "- Влияние на излишек, решения магазина и план распределения не измерялось.\n",
    ]
    return "\n".join(parts)


def run(config_path: Path, train_path: Path, test_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    found = {"train": sha256(train_path), "eval": sha256(test_path)}
    if found != {"train": config["dataset"]["sha256"], "eval": config["dataset"]["eval_sha256"]}:
        raise SystemExit(f"файлы данных отличаются от зафиксированной ревизии: {found}")
    pairs = pt.saved_pairs(config)
    coverage = check.coverage(train_path, test_path, pairs, config)
    if coverage["problems"]:
        raise SystemExit("ОСТАНОВКА до расчёта метрик: " + "; ".join(coverage["problems"]))
    earlier = {key: saved_period(config, key) for key in ("validation", "public_test")}
    rows, training, seconds = forecasts(config, train_path, test_path, pairs)
    if len(rows) != len(pairs) * len(pt.periods(config)["test_targets"]):
        raise RuntimeError("не то число прогнозов")
    result = pt.compare(rows)
    full_by_date = {
        day: {m: pt.metrics(chosen, m) for m in (BASE, MODEL)}
        for day in result["by_date"]
        if (chosen := [r for r in rows if r["date"] == day and r["stock_hour6_22_cnt"] == 0])
    }
    summary = {
        "units": "нормализованные продажи",
        "winner": MODEL if round(result["overall"][MODEL]["mae"], 6) < round(result["overall"][BASE]["mae"], 6) else BASE,
        "test": result,
        "full_by_date": full_by_date,
        "combined": earlier | {"official_eval": period_row(result, training)},
    }

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "coverage.json", coverage)
    write_csv(out / "predictions.csv", rows)
    write_csv(out / "by_pair.csv", by_pair(rows))
    write_json(out / "training.json", training)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, summary, coverage, training), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), *(ROOT / "experiments" / "freshretail").glob("*.py"),
                      ROOT / "experiments" / "freshretail_test" / "run.py",
                      ROOT / "experiments" / "freshretail_test" / "verify.py",
                      ROOT / "experiments" / "forecast_h1" / "model.py",
                      ROOT / "experiments" / "forecast_final" / "run.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/freshretail_eval/run.py",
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
    print(f"прогнозов {len(rows)}, пар {len(pairs)}; MAE четыре недели {result['overall'][BASE]['mae']:.6f}, "
          f"C2 {result['overall'][MODEL]['mae']:.6f}; обучение {seconds:.2f} с, прогон {total:.1f} с; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    config_path = HERE / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    train_path, test_path = data_path(config), eval_path(config)
    if not (train_path.exists() and test_path.exists()):
        raise SystemExit("нет данных: запустите оба fetch.py")
    if args.out.resolve() == OUT.resolve() and (OUT / "summary.json").exists():
        raise SystemExit("результаты eval уже сохранены; для повтора укажите --out")
    run(config_path, train_path, test_path, args.out)


if __name__ == "__main__":
    main()
