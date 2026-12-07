"""Независимый пересчёт эксперимента со страховым запасом. Только стандартная библиотека, run.py не
импортируется. Формулы записаны иначе: после решения в магазине остаётся min(S, F + M); квантили — через
statistics.quantiles (метод inclusive). Бутстреп не пересчитывается.

    uv run python -I experiments/transfer_margin/verify.py [--dir КАТАЛОГ]
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEEKS = ("public_test_week", "official_eval_week")


def tau_quantile(values: list[float], tau: float) -> float:
    steps = 20 if round(tau * 20) == tau * 20 and round(tau * 10) != tau * 10 else 10
    cuts = statistics.quantiles(values, n=steps, method="inclusive")
    return cuts[round(tau * steps) - 1]


def verify(folder: Path) -> tuple[list[str], int]:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    tol, taus = config["tolerance"], config["margin"]["tau_levels"]
    problems, checked = [], 0

    def close(name, got, saved):
        nonlocal checked
        checked += 1
        if got is None or saved is None:
            if got is not saved:
                problems.append(f"{name}: пересчёт {got}, сохранено {saved}")
        elif not math.isclose(got, saved, rel_tol=1e-9, abs_tol=1e-7):
            problems.append(f"{name}: пересчёт {got}, сохранено {saved}")

    # Калибровка.
    with (ROOT / config["calibration"]["file"]).open(encoding="utf-8", newline="") as f:
        val = [r for r in csv.DictReader(f) if r["stock_hour6_22_cnt"] == "0"]
    rel = [float(r["actual"]) / float(r["C2"]) - 1 for r in val if float(r["C2"]) > 1e-6]
    absolute = [float(r["actual"]) - float(r["C2"]) for r in val]
    q = {"relative": {}, "absolute": {}}
    for t in taus:
        q["relative"][t], q["absolute"][t] = tau_quantile(rel, t), tau_quantile(absolute, t)
        close(f"калибровка отн. {t}", q["relative"][t], calibration["relative"][str(t)])
        close(f"калибровка абс. {t}", q["absolute"][t], calibration["absolute"][str(t)])
    low_edge = statistics.quantiles([float(r["mean_7"]) for r in val], n=5, method="inclusive")[0]
    close("граница нижней группы", low_edge, calibration["low_sales_edge_mean_7"])

    # Проверочные пары и прогнозы.
    with (ROOT / config["check_pairs"]["file"]).open(encoding="utf-8", newline="") as f:
        locked = {(r["store_id"], r["product_id"]) for r in csv.DictReader(f)}
    lock = json.loads((ROOT / config["check_pairs"]["lock"]).read_text(encoding="utf-8"))
    if hashlib.sha256((ROOT / config["check_pairs"]["file"]).read_bytes()).hexdigest() != lock["sha256"]:
        problems.append("check_pairs.csv изменён после сохранения")
    with (ROOT / config["check_pairs"]["disjoint_from"]).open(encoding="utf-8", newline="") as f:
        original = {(r["store_id"], r["product_id"]) for r in csv.DictReader(f)}
    with (folder / "forecasts.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if {(r["store_id"], r["product_id"]) for r in rows} != locked or locked & original or len(locked) != 1000:
        problems.append("пары прогнозов не совпадают с сохранённым списком или пересекаются с исходными")
    if len(rows) != 14000 or len({(r["store_id"], r["product_id"], r["date"]) for r in rows}) != 14000:
        problems.append("ожидалось 14000 уникальных товаро-дней")
    if any(r["as_of"] >= r["date"] for r in rows):
        problems.append("решение не накануне")

    rules = ["R1", *[f"R2@{t}" for t in taus], *[f"Abs@{t}" for t in taus]]

    def reserve(rule, forecast):
        if rule == "R1":
            return 0.0
        kind, t = rule.split("@")
        value = q["relative" if kind == "R2" else "absolute"][float(t)]
        return max(value, 0.0) * forecast if kind == "R2" else max(value, 0.0)

    for mode, column in (("rolling_7d", "mean_7"), ("fixed_period", "mean_fixed")):
        for k in config["stock_modes"]["multipliers"]:
            cell = summary["cells"][f"{mode}|{k}"]
            for slice_name in ("full", "all_days"):
                for week in ("pooled", *WEEKS):
                    chosen = [r for r in rows if (slice_name == "all_days" or r["stock_hour6_22_cnt"] == "0")
                              and week in ("pooled", r["week"])]
                    saved = cell[slice_name][week]
                    sums = {}
                    for rule in rules:
                        moved = needed = free = spare = 0.0
                        days = excess = 0
                        for r in chosen:
                            stock, forecast, actual = k * float(r[column]), float(r["C2"]), float(r["actual"])
                            kept = min(stock, forecast + reserve(rule, forecast))
                            sold_without = min(actual, stock)
                            sold_with = min(actual, kept)
                            moved += stock - kept
                            needed += sold_without - sold_with
                            free += (stock - kept) - (sold_without - sold_with)
                            spare += stock - sold_without
                            days += stock - kept > tol
                            excess += sold_without - sold_with > tol
                        sums[rule] = (moved, needed, free, spare, days / len(chosen), excess / len(chosen))
                        got = saved["rules"][rule]
                        name = f"{mode} {k} {slice_name} {week} {rule}"
                        for key, value in zip(("transfer", "needed_for_sales", "transferred_spare", "spare",
                                               "day_share_with_transfer", "excess_day_share"), sums[rule]):
                            close(f"{name} {key}", value, got[key])
                        stops = days / len(chosen) <= 0.05 or (rule != "R1" and moved <= 0.10 * sums["R1"][0])
                        if stops != got["almost_stops"]:
                            problems.append(f"{name}: признак «почти прекращается»")
                    for rule in rules[1:]:
                        d_needed = sums["R1"][1] - sums[rule][1]
                        d_free = sums["R1"][2] - sums[rule][2]
                        close(f"{mode} {k} {slice_name} {week} {rule} цена",
                              d_free / d_needed if d_needed > tol else None,
                              saved["versus_r1"][rule]["spare_per_saved_unit"])
    return problems, checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "experiments" / "results" / "transfer-margin-pass1")
    folder = parser.parse_args().dir
    problems, checked = verify(folder)
    expected = dict(line.split("  ")[::-1] for line in (folder / "checksums.sha256").read_text().splitlines())
    for name, digest in expected.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            problems.append(f"контрольная сумма {name}")
    if problems:
        print("\n".join(problems[:30]))
        sys.exit(f"расхождений: {len(problems)}")
    print(f"OK: сверено значений {checked}, контрольные суммы {len(expected)} файлов")


if __name__ == "__main__":
    main()
