"""Независимая сверка сохранённого результата availability-pass1 (только стандартная библиотека).

    uv run python -I experiments/availability/verify.py [--dir КАТАЛОГ]

Проверяет контрольные суммы и состав пар; по самим сохранённым строкам — что признаки дня D
взяты из дня D−1 (часы отсутствия, продажи), а не из дня D; пересчитывает метрики точности,
квантили буфера, рабочие точки и итоги передачи другой записью формул. Бутстреп проверяется
только на согласованность с точечной оценкой.
"""

import csv
import hashlib
import json
import statistics
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "experiments" / "results" / "availability-pass1"


def main() -> int:
    folder = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else DIR
    problems, checked = [], 0

    def expect(ok, message):
        nonlocal checked
        checked += 1
        if not ok:
            problems.append(message)

    def close(a, b, tol=1e-9):
        return a is not None and b is not None and abs(a - b) <= tol

    for line in (folder / "checksums.sha256").read_text().splitlines():
        value, name = line.split("  ")
        expect(hashlib.sha256((folder / name).read_bytes()).hexdigest() == value, f"контрольная сумма {name}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    simulation = json.loads((folder / "simulation.json").read_text(encoding="utf-8"))
    names = config["variants_order"]
    columns = names + [f"{n}@{s}" for s in config["seeds"]["spread"] for n in names]

    def load(name):
        with (folder / name).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for c in columns + ["actual", "mean_7", "mean_fixed", "lag_1", "oos_hours_lag_1"]:
                r[c] = float(r[c])
            r["cnt"] = int(r["stock_hour6_22_cnt"])
        return rows

    test, validation = load("predictions.csv"), load("validation_predictions.csv")
    with (ROOT / config["heldout_pairs"]["file"]).open(encoding="utf-8", newline="") as f:
        heldout = {(r["store_id"], r["product_id"]) for r in csv.DictReader(f)}
    expect(len(test) == 14_000 and {(r["store_id"], r["product_id"]) for r in test} == heldout, "состав прогнозов")
    expect(len(validation) == 14_000, "число строк validation")

    # Признаки дня D совпадают с фактом дня D−1 той же пары (внутри недели), а не с днём D.
    index = {(r["store_id"], r["product_id"], r["date"]): r for r in test}
    later = same_as_today = 0
    for r in test:
        expect(date.fromisoformat(r["as_of"]) == date.fromisoformat(r["date"]) - timedelta(days=1), "as_of ≠ D − 1")
        expect(all(r[c] >= 0 for c in columns), "отрицательный прогноз")
        prev = index.get((r["store_id"], r["product_id"], (date.fromisoformat(r["date"]) - timedelta(days=1)).isoformat()))
        if prev is None:
            continue
        later += 1
        expect(r["oos_hours_lag_1"] == prev["cnt"], "oos_hours_lag_1 ≠ часы отсутствия D − 1")
        expect(abs(r["lag_1"] - prev["actual"]) <= 1e-6, "lag_1 ≠ продажи D − 1")
        same_as_today += r["oos_hours_lag_1"] == r["cnt"]
    expect(later == 13_000, f"проверено пар соседних дней: {later}")  # 6 000 + 7 000: у 26.06 день D−1 — 25.06 первой недели

    def metric(rows, m):
        e = [r[m] - r["actual"] for r in rows]
        return {"mae": statistics.fmean(abs(x) for x in e), "bias": statistics.fmean(e),
                "wape": sum(abs(x) for x in e) / sum(r["actual"] for r in rows),
                "under_share": sum(x < 0 for x in e) / len(e),
                "mean_underforecast": statistics.fmean(max(-x, 0.0) for x in e)}

    acc = summary["accuracy"]
    blocks = {"overall": test, "full": [r for r in test if r["cnt"] == 0], "absent": [r for r in test if r["cnt"] > 0]}
    for key, rows in blocks.items():
        for m in names:
            for k, v in metric(rows, m).items():
                expect(close(acc[key][m][k], v), f"{key}/{m}/{k}")
    for w in ("public_test_week", "official_eval_week"):
        for m in names:
            expect(close(acc["by_week"][w][m]["mae"], metric([r for r in test if r["week"] == w], m)["mae"]), f"{w}/{m}")
    for m in names:
        for s in config["seeds"]["spread"]:
            expect(close(acc["seeds"][m][str(s)], metric(test, f"{m}@{s}")["mae"]), f"seed {s}/{m}")
    for key, c in acc["comparisons"].items():
        a, b = key.split("_vs_")
        d = metric(test, a)["mae"] - metric(test, b)["mae"]
        expect(close(c["mae_difference"], d), f"{key}: разница")
        expect(c["ci95"]["low"] <= d <= c["ci95"]["high"], f"{key}: точка вне интервала")

    # Квантили буфера: statistics.quantiles(method="inclusive") — тот же тип 7.
    for c in columns:
        errors = [(r["actual"] - r[c]) / r[c] for r in validation if r["cnt"] == 0 and r[c] > 1e-6]
        cuts = statistics.quantiles(errors, n=100, method="inclusive")
        for t, q in calibration["quantiles"][c].items():
            expect(close(q, cuts[round(float(t) * 100) - 1], 1e-9), f"квантиль {c} {t}")

    def outcome_sum(rows, column, mode, k, q):
        total = dict(transfer=0.0, needed=0.0, spare_got=0.0, spare=0.0)
        for r in rows:
            s = k * (r["mean_7"] if mode == "rolling_7d" else r["mean_fixed"])
            f = r[column]
            t = s - f - (q * f if q > 0 else 0.0)
            t = t if t > 0 else 0.0
            sold_without = r["actual"] if r["actual"] < s else s
            sold_with = r["actual"] if r["actual"] < s - t else s - t
            total["transfer"] += t
            total["needed"] += sold_without - sold_with
            total["spare_got"] += t - (sold_without - sold_with)
            total["spare"] += s - r["actual"] if s > r["actual"] else 0.0
        return total

    for key, cell in calibration["points"].items():
        mode, k = key.split("×")
        k = float(k)
        full_val = [r for r in validation if r["cnt"] == 0]
        ref = outcome_sum(full_val, "C2", mode, k, calibration["quantiles"]["C2"]["0.70"])
        expect(close(cell["target_share"], ref["spare_got"] / ref["spare"], 1e-9), f"{key}: целевая доля")
        for c, p in cell["variants"].items():
            if p["tau"] is None:
                continue
            v = outcome_sum(full_val, c, mode, k, p["q"])
            expect(close(p["validation_share"], v["spare_got"] / v["spare"], 1e-9), f"{key}/{c}: доля validation")
        for name in names:
            p = cell["variants"][name]
            if p["tau"] is None:
                continue
            for slice_name, rows in (("full", blocks["full"]), ("absent", blocks["absent"])):
                got = simulation[key]["tables"][f"{slice_name}|both|{name}|R2"]
                ref = outcome_sum(rows, name, mode, k, p["q"])
                expect(close(got["transfer"], ref["transfer"], 1e-6) and close(got["needed_for_sales"], ref["needed"], 1e-6)
                       and close(got["transferred_spare"], ref["spare_got"], 1e-6) and close(got["spare"], ref["spare"], 1e-6),
                       f"{key}/{slice_name}/{name}: итоги передачи")
                r1 = simulation[key]["tables"][f"{slice_name}|both|{name}|R1"]
                ref = outcome_sum(rows, name, mode, k, -1.0)
                expect(close(r1["needed_for_sales"], ref["needed"], 1e-6), f"{key}/{slice_name}/{name}: R1")
        for label, c in simulation[key]["comparisons"].items():
            expect(c["needed_ci95"]["low"] <= c["needed_difference"] <= c["needed_ci95"]["high"], f"{key}/{label}: интервал")

    print(f"проверок {checked}, расхождений {len(problems)}; признаков D−1 сверено {later}, "
          f"из них час отсутствия D−1 совпал с днём D в {same_as_today} строках (совпадение возможно, но не обязательно)")
    for p in problems[:20]:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
