"""Независимый пересчёт решений о передаче из сохранённых прогнозов. Только стандартная библиотека,
run.py не импортируется. Формулы записаны иначе: после передачи в магазине остаётся min(запас, прогноз).

    uv run python -I experiments/transfer_h1/verify.py [--dir КАТАЛОГ]
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("FourWeekMean", "C2")


def verify(folder: Path) -> list[str]:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    tolerance, problems, checked = config["tolerance"], [], 0

    def close(name, got, saved):
        if not math.isclose(got, saved, rel_tol=1e-9, abs_tol=1e-6):
            problems.append(f"{name}: пересчёт {got}, сохранено {saved}")

    for period, spec in config["periods"].items():
        with (ROOT / spec["file"]).open(encoding="utf-8", newline="") as f:
            source = list(csv.DictReader(f))
        if len(source) != summary[period]["input_rows"]:
            problems.append(f"{period}: число строк прогнозов")
        for multiplier in config["stock_scenarios"]:
            slices = {"full": [r for r in source if r["stock_hour6_22_cnt"] == "0"],
                      "full_24h": [r for r in source if r["out_of_stock_hours_24"] == "0"], "all_days": source}
            for name, rows in slices.items():
                block = summary[period]["scenarios"][str(multiplier)][name]
                for method in METHODS:
                    sums = dict.fromkeys(("transfer", "needed_for_sales", "transferred_spare", "spare_left",
                                          "spare", "shortage_anyway"), 0.0)
                    excess = 0
                    for r in rows:
                        stock, forecast, actual = multiplier * float(r["mean_7"]), float(r[method]), float(r["actual"])
                        kept = min(stock, forecast)              # остаётся в магазине после передачи
                        moved = stock - kept
                        needed = min(actual, stock) - min(actual, kept)
                        unsold_with = kept - min(actual, kept)   # свободное, которое не передали
                        values = (moved, needed, moved - needed, unsold_with,
                                  stock - min(actual, stock), actual - min(actual, stock))
                        for key, value in zip(sums, values):
                            sums[key] += value
                        excess += needed > tolerance
                        if not math.isclose((moved - needed) + unsold_with, stock - min(actual, stock), abs_tol=1e-9):
                            problems.append(f"тождество свободного товара: {r['store_id']}, {r['product_id']}, {r['date']}")
                            return problems
                    saved = block["methods"][method]
                    for key, value in sums.items():
                        close(f"{period}.{multiplier}.{name}.{method}.{key}", value, saved[key])
                    close(f"{period}.{multiplier}.{name}.{method}.excess_days", excess, saved["excess_days"])
                    close(f"{period}.{multiplier}.{name}.{method}.pair_days", len(rows), saved["pair_days"])
                    checked += 1
                matched = block["volume_matched"]
                if matched:
                    moved = needed = 0.0
                    for r in rows:
                        stock, actual = multiplier * float(r["mean_7"]), float(r["actual"])
                        kept = min(stock, matched["multiplier"] * float(r["FourWeekMean"]))
                        moved += stock - kept
                        needed += min(actual, stock) - min(actual, kept)
                    close(f"{period}.{multiplier}.{name}.matched.volume", moved, block["methods"]["C2"]["transfer"])
                    close(f"{period}.{multiplier}.{name}.matched.needed", needed, matched["needed_for_sales_scaled_four_week"])

    with (folder / "decisions.csv").open(encoding="utf-8", newline="") as f:
        decisions = list(csv.DictReader(f))
    expected = sum(summary[p]["input_rows"] for p in config["periods"]) * len(config["stock_scenarios"])
    if len(decisions) != expected:
        problems.append(f"decisions.csv: строк {len(decisions)}, ожидалось {expected}")
    for period in config["periods"]:
        for multiplier in config["stock_scenarios"]:
            rows = [r for r in decisions if r["period"] == period and float(r["scenario"]) == multiplier
                    and r["full_6_22"] == "1"]
            for method in METHODS:
                saved = summary[period]["scenarios"][str(multiplier)]["full"]["methods"][method]
                for key in ("transfer", "needed_for_sales", "spare_left"):
                    got = math.fsum(float(r[f"{method}_{key}"]) for r in rows)
                    if abs(got - saved[key]) > 1e-4:
                        problems.append(f"decisions.csv {period}.{multiplier}.{method}.{key}: {got} против {saved[key]}")
    if not problems:
        print(f"OK: пересчитано {checked} сумм метод × срез × сценарий и {len(decisions)} строк решений")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "experiments" / "results" / "transfer-h1-pass1")
    problems = verify(parser.parse_args().dir)
    if problems:
        sys.exit("\n".join(problems[:20]))


if __name__ == "__main__":
    main()
