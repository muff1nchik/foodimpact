"""Проверка сохранённых результатов public test и пересчёт метрик только по predictions.csv.

    uv run python -I experiments/freshretail_test/verify.py [--dir КАТАЛОГ]

Использует только стандартную библиотеку и не импортирует код эксперимента.
"""

import argparse
import csv
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(folder: Path) -> list[str]:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["test"]
    rows = read(folder / "predictions.csv")
    problems: list[str] = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    first, last = (date.fromisoformat(d) for d in config["calendar"]["test"])
    dates = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    pairs = {(r["store_id"], r["product_id"]) for r in read(ROOT / config["pairs"]["file"])}
    keys = [(r["store_id"], r["product_id"], r["date"]) for r in rows]
    check(len(pairs) == config["pairs"]["count"], "число пар в pairs.csv")
    check(len(rows) == len(pairs) * len(dates), f"строк {len(rows)}, ожидалось {len(pairs) * len(dates)}")
    check(len(set(keys)) == len(keys), "повторы пара × дата")
    check(set(keys) == {(s, p, d) for s, p in pairs for d in dates}, "набор пар и дат отличается от ожидаемого")
    if problems:
        return problems

    index = {key: r for key, r in zip(keys, rows)}
    for (store, product, day), r in index.items():
        previous = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        check(r["as_of"] == previous, "as_of не равен дате минус один день")
        if previous in dates:  # история внутри недели пополняется фактом прошедшего дня
            check(math.isclose(float(r["lag_1"]), float(index[(store, product, previous)]["actual"]), abs_tol=2e-6),
                  f"lag_1 не равен факту предыдущего дня: {store}, {product}, {day}")
        if problems:
            return problems

    def measure(chosen, method):
        diff = [float(r[method]) - float(r["actual"]) for r in chosen]
        actual = math.fsum(float(r["actual"]) for r in chosen)
        absolute = math.fsum(abs(e) for e in diff)
        n = len(chosen)
        return {"predictions": n, "mae": absolute / n, "wape": absolute / actual if actual else None,
                "bias": math.fsum(diff) / n, "under_share": sum(e < 0 for e in diff) / n,
                "mean_underforecast": math.fsum(max(-e, 0.0) for e in diff) / n}

    def same(name, got, expected):
        for key, value in got.items():
            other = expected[key]
            ok = value == other if value is None or other is None else math.isclose(value, other, abs_tol=1e-9)
            check(ok, f"{name}.{key}: пересчёт {value}, в summary {other}")

    slices = {"overall": (rows, saved["overall"]),
              "full": ([r for r in rows if r["stock_hour6_22_cnt"] == "0"], saved["availability"].get("full")),
              "absent": ([r for r in rows if r["stock_hour6_22_cnt"] != "0"], saved["availability"].get("absent"))}
    for name, (chosen, expected) in slices.items():
        if chosen:
            for method in ("FourWeekMean", "C2"):
                same(f"{name}.{method}", measure(chosen, method), expected[method])
    for field, key in (("pairs", lambda r: (r["store_id"], r["product_id"])), ("days", lambda r: r["date"])):
        total: dict = {}
        for r in rows:
            delta = abs(float(r["C2"]) - float(r["actual"])) - abs(float(r["FourWeekMean"]) - float(r["actual"]))
            total[key(r)] = total.get(key(r), 0.0) + delta
        got = {"c2_better": sum(v < -1e-9 for v in total.values()), "c2_worse": sum(v > 1e-9 for v in total.values()),
               "total": len(total)}
        same(field, got, saved[field])
    base, model = (measure(rows, m)["mae"] for m in ("FourWeekMean", "C2"))
    same("difference", {"mae_relative_difference_percent": 100 * (model - base) / base}, saved)
    if not problems:
        print(f"OK: пар {len(pairs)}, дат {len(dates)} ({dates[0]} … {dates[-1]}), прогнозов {len(rows)}; "
              f"MAE четыре недели {base:.6f}, C2 {model:.6f}, разница {100 * (model - base) / base:+.3f} %")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "experiments" / "results" / "freshretail-public-test")
    problems = verify(parser.parse_args().dir)
    if problems:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
