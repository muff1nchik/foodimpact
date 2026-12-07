"""Независимый пересчёт результатов eval. Код эксперимента (run.py) не импортируется.

    uv run python -I experiments/freshretail_eval/verify.py [--dir КАТАЛОГ]

1. Метрики из predictions.csv (проверка public test, только стандартная библиотека).
2. Результаты по дням и парам, сводная таблица трёх периодов — тоже из сохранённых прогнозов.
3. Факты, лаги, среднее четырёх недель и наличие — заново из train.parquet и eval.parquet.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
import math
from datetime import date, timedelta

from experiments.freshretail_test.verify import read, verify as verify_metrics

METHODS = ("FourWeekMean", "C2")


def stats(rows: list[dict]) -> dict:
    result = {}
    for method in METHODS:
        diff = [float(r[method]) - float(r["actual"]) for r in rows]
        full = [e for e, r in zip(diff, rows) if int(r["stock_hour6_22_cnt"]) == 0]
        actual = math.fsum(float(r["actual"]) for r in rows)
        result[method] = {
            "mae": math.fsum(map(abs, diff)) / len(diff),
            "wape": math.fsum(map(abs, diff)) / actual if actual else None,  # у пары может не быть продаж
            "bias": math.fsum(diff) / len(diff),
            "full_under_share": sum(e < 0 for e in full) / len(full) if full else None,
            "full_mean_underforecast": math.fsum(max(-e, 0.0) for e in full) / len(full) if full else None,
        }
    return result


def check_tables(folder: Path) -> list[str]:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = read(folder / "predictions.csv")
    problems: list[str] = []

    def close(name, got, expected, tolerance=1e-8):
        if got is None or expected is None:
            ok = got == expected
        else:
            ok = math.isclose(got, expected, abs_tol=tolerance)
        if not ok:
            problems.append(f"{name}: пересчёт {got}, сохранено {expected}")

    for day, block in summary["test"]["by_date"].items():
        got = stats([r for r in rows if r["date"] == day])
        for method in METHODS:
            for key in ("mae", "wape", "bias"):
                close(f"{day}.{method}.{key}", got[method][key], block[method][key])
            saved_full = summary["full_by_date"].get(day, {}).get(method, {})
            close(f"{day}.{method}.under", got[method]["full_under_share"], saved_full.get("under_share"))
            close(f"{day}.{method}.underforecast", got[method]["full_mean_underforecast"],
                  saved_full.get("mean_underforecast"))

    grouped: dict = {}
    for r in rows:
        grouped.setdefault((r["store_id"], r["product_id"]), []).append(r)
    saved_pairs = {(r["store_id"], r["product_id"]): r for r in read(folder / "by_pair.csv")}
    if set(saved_pairs) != set(grouped):
        return problems + ["набор пар в by_pair.csv"]
    for key, chosen in grouped.items():
        got = stats(chosen)
        close(f"пара {key} mae_four_week", got["FourWeekMean"]["mae"], float(saved_pairs[key]["mae_four_week"]))
        close(f"пара {key} mae_c2", got["C2"]["mae"], float(saved_pairs[key]["mae_c2"]))

    sources = {"validation": ROOT / config["combined_table"]["validation"],
               "public_test": ROOT / config["combined_table"]["public_test"], "official_eval": folder}
    for period, source in sources.items():
        chosen, saved = read(source / "predictions.csv"), summary["combined"][period]
        got = stats(chosen)
        close(f"{period}.predictions", len(chosen), saved["predictions"])
        for method in METHODS:
            for key in ("mae", "wape", "bias"):
                close(f"{period}.{method}.{key}", got[method][key], saved["overall"][method][key])
            close(f"{period}.{method}.under", got[method]["full_under_share"], saved["full"][method]["under_share"])
            close(f"{period}.{method}.underforecast", got[method]["full_mean_underforecast"],
                  saved["full"][method]["mean_underforecast"])
    winner = min(METHODS, key=lambda m: round(stats(rows)[m]["mae"], 6))
    if winner != summary["winner"]:
        problems.append(f"победитель: пересчёт {winner}, сохранено {summary['winner']}")
    return problems


def check_raw(folder: Path, train_path: Path, eval_path: Path) -> list[str]:
    import pyarrow.parquet as pq

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    rows = read(folder / "predictions.csv")
    wanted = {(int(r["store_id"]), int(r["product_id"])) for r in read(ROOT / config["pairs"]["file"])}
    history: dict = {}
    columns = ["store_id", "product_id", "dt", "sale_amount", "hours_stock_status"]
    for path in (train_path, eval_path):
        stores = sorted({s for s, _ in wanted})
        raw = pq.read_table(path, columns=columns, filters=[("store_id", "in", stores)]).to_pydict()
        for store, product, day, sale, hours in zip(*(raw[c] for c in columns)):
            if (store, product) in wanted:
                if (store, product, day) in history:
                    return [f"повтор в сырых данных: {store}, {product}, {day}"]
                history[(store, product, day)] = (sale, sum(hours[6:22]))
    problems = []
    for r in rows:
        store, product, target = int(r["store_id"]), int(r["product_id"]), date.fromisoformat(r["date"])

        def sale(lag):
            return history[(store, product, (target - timedelta(days=lag)).isoformat())][0]

        week = [sale(k) for k in range(7, 0, -1)]
        expected = {
            "actual": sale(0), "lag_1": week[-1], "lag_7": week[0], "mean_7": sum(week) / 7,
            "zero_rate_7": week.count(0) / 7, "weekday": target.weekday(),
            "FourWeekMean": sum(sale(k) for k in config["four_week_mean_lags"]) / 4,
            "stock_hour6_22_cnt": history[(store, product, r["date"])][1],
        }
        wrong = [k for k, v in expected.items() if not math.isclose(float(r[k]), v, abs_tol=2e-6)]
        if wrong:
            problems.append(f"{store}, {product}, {r['date']}: расходятся {wrong}")
            break
    if not problems:
        print(f"OK: из сырых parquet совпали факты, признаки, среднее четырёх недель и наличие, строк {len(rows)}")
    return problems


def verify(folder: Path, train_path: Path, eval_path: Path) -> list[str]:
    return verify_metrics(folder) or check_tables(folder) or check_raw(folder, train_path, eval_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "experiments" / "results" / "freshretail-official-eval")
    folder = parser.parse_args().dir
    revision = json.loads((folder / "config.json").read_text(encoding="utf-8"))["dataset"]["revision"]
    data = ROOT / "data" / "freshretailnet" / revision
    problems = verify(folder, data / "train.parquet", data / "eval" / "eval.parquet")
    if problems:
        sys.exit("\n".join(problems[:20]))
    print("OK: дни, пары и сводная таблица трёх периодов совпали")


if __name__ == "__main__":
    main()
