"""Независимая сверка сохранённого результата blend-pass1 (только стандартная библиотека).

    uv run python -I experiments/blend/verify.py [--dir КАТАЛОГ]

Проверяет контрольные суммы, пары и порядок «веса записаны → продажи отложенных пар прочитаны»;
по строкам — признаки дня D из дня D−1, формулу гибрида и смесей; заново выбирает веса по
validation_predictions.csv; пересчитывает метрики, разницы, критерии, квантили буфера, рабочие
точки и итоги передачи другой записью формул. Бутстреп — только согласованность с точкой.
"""

import csv
import hashlib
import json
import statistics
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "experiments" / "results" / "blend-pass1"
SECOND = {"Blend_C2": "C2", "Blend_Hybrid": "Hybrid"}
SIM = ("MLP", "Blend_C2", "Blend_Hybrid")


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
    weights = json.loads((folder / "weights.json").read_text(encoding="utf-8"))
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    simulation = json.loads((folder / "simulation.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / config["heldout_pairs"]["lock"]).read_text(encoding="utf-8"))
    expect(hashlib.sha256((ROOT / config["heldout_pairs"]["file"]).read_bytes()).hexdigest() == lock["sha256"], "пары изменены")
    expect(lock["config_sha256"] == hashlib.sha256((Path(__file__).resolve().parent / "config.json").read_bytes()).hexdigest(),
           "протокол изменён после выбора пар")
    expect(config["protocol_fixed_at"] < lock["saved_at"], "пары выбраны раньше протокола")
    with (folder / "timings.csv").open(encoding="utf-8", newline="") as f:
        steps = [r["step"] for r in csv.DictReader(f)]
    expect(steps.index("weights_and_points_saved") < steps.index("heldout_sales_loaded"), "веса записаны после чтения отложенных пар")

    spread = [str(s) for s in config["seeds"]["spread"]]
    numeric = ["actual", "MLP", "C2", "Ridge", "Hybrid", "Hybrid_correction", "mean_7", "mean_fixed", "lag_1", "oos_hours_lag_1",
               *SECOND, *[f"MLP@{s}" for s in spread], *[f"{n}@{s}" for s in spread for n in SECOND]]

    def load(name):
        with (folder / name).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for c in numeric:
                r[c] = float(r[c])
            r["cnt"] = int(r["stock_hour6_22_cnt"])
        return rows

    test, validation = load("predictions.csv"), load("validation_predictions.csv")
    with (ROOT / config["heldout_pairs"]["file"]).open(encoding="utf-8", newline="") as f:
        heldout = {(r["store_id"], r["product_id"]) for r in csv.DictReader(f)}
    for other in config["heldout_pairs"]["disjoint_from"]:
        with (ROOT / other).open(encoding="utf-8", newline="") as f:
            expect(not heldout & {(r["store_id"], r["product_id"]) for r in csv.DictReader(f)}, f"пересечение с {other}")
    expect(len(test) == 14_000 and {(r["store_id"], r["product_id"]) for r in test} == heldout, "состав прогнозов")
    expect(len(validation) == 14_000, "число строк validation")

    def blend(a, b, w):
        return round(max((1.0 - w) * a + w * b, 0.0), 6)

    # Веса: заново по validation, MAE до 6 знаков, при равенстве — меньший вес.
    chosen = weights["chosen"]
    for name, second in SECOND.items():
        scores = {w: round(statistics.fmean(abs(blend(r["MLP"], r[second], w) - r["actual"]) for r in validation), 6)
                  for w in config["weights"]["grid"]}
        best = min(scores.values())
        expect(chosen[name] == min(w for w, v in scores.items() if v == best), f"вес {name}")
    for rows in (test, validation):
        for r in rows:
            expect(abs(r["Hybrid"] - max(r["Ridge"] + r["Hybrid_correction"], 0.0)) <= 1.01e-6, "Hybrid ≠ max(Ridge + поправка, 0)")
            for name, second in SECOND.items():
                expect(r[name] == blend(r["MLP"], r[second], chosen[name]), f"{name} ≠ формуле смеси")
                for s in spread:
                    expect(r[f"{name}@{s}"] == blend(r[f"MLP@{s}"], r[second], chosen[name]), f"{name}@{s}")

    index = {(r["store_id"], r["product_id"], r["date"]): r for r in test}
    later = 0
    for r in test:
        expect(date.fromisoformat(r["as_of"]) == date.fromisoformat(r["date"]) - timedelta(days=1), "as_of ≠ D − 1")
        prev = index.get((r["store_id"], r["product_id"], (date.fromisoformat(r["date"]) - timedelta(days=1)).isoformat()))
        if prev is None:
            continue
        later += 1
        expect(r["oos_hours_lag_1"] == prev["cnt"], "oos_hours_lag_1 ≠ часы отсутствия D − 1")
        expect(abs(r["lag_1"] - prev["actual"]) <= 1e-6, "lag_1 ≠ продажи D − 1")
    expect(later == 13_000, f"проверено пар соседних дней: {later}")

    def metric(rows, m):
        e = [r[m] - r["actual"] for r in rows]
        return {"mae": statistics.fmean(abs(x) for x in e), "bias": statistics.fmean(e),
                "wape": sum(abs(x) for x in e) / sum(r["actual"] for r in rows),
                "under_share": sum(x < 0 for x in e) / len(e),
                "mean_underforecast": statistics.fmean(max(-x, 0.0) for x in e)}

    acc = summary["accuracy"]
    weeks = ("public_test_week", "official_eval_week")
    blocks = {"overall": test, "full": [r for r in test if r["cnt"] == 0], "absent": [r for r in test if r["cnt"] > 0]}
    names = ["MLP", "Hybrid", "Blend_C2", "Blend_Hybrid", "C2", "Ridge"]
    for key, rows in blocks.items():
        for m in names:
            for k, v in metric(rows, m).items():
                expect(close(acc[key][m][k], v), f"{key}/{m}/{k}")
    for w in weeks:
        for m in names:
            expect(close(acc["by_week"][w][m]["mae"], metric([r for r in test if r["week"] == w], m)["mae"]), f"{w}/{m}")
    for key, c in acc["comparisons"].items():
        a, b = key.split("_vs_")
        ma, mb = metric(test, a)["mae"], metric(test, b)["mae"]
        expect(close(c["mae_difference"], ma - mb), f"{key}: разница")
        expect(c["ci95"]["low"] <= ma - mb <= c["ci95"]["high"], f"{key}: точка вне интервала")
        week_ok = all(metric([r for r in test if r["week"] == w], a)["mae"] < metric([r for r in test if r["week"] == w], b)["mae"]
                      for w in weeks)
        beats = ma < mb and c["ci95"]["high"] < 0 and week_ok
        ua, ub = metric(blocks["full"], a)["mean_underforecast"], metric(blocks["full"], b)["mean_underforecast"]
        gain = beats and 100 * (mb - ma) / mb >= 1.0 and ua <= 1.05 * ub
        expect(c["checks"]["beats"] == beats and c["practical_gain"] == gain, f"{key}: критерий")
    d = acc["decision"]
    expect(d["add_hybrid"] == (acc["comparisons"]["Blend_Hybrid_vs_MLP"]["practical_gain"]
                               and acc["comparisons"]["Blend_Hybrid_vs_Blend_C2"]["practical_gain"]), "решение о гибриде")

    columns = [*SIM, *[f"{n}@{s}" for s in spread for n in SIM]]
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

    full_val = [r for r in validation if r["cnt"] == 0]
    for key, cell in calibration["points"].items():
        mode, k = key.split("×")
        k = float(k)
        ref = outcome_sum(full_val, "MLP", mode, k, calibration["quantiles"]["MLP"]["0.70"])
        target = ref["spare_got"] / ref["spare"]
        expect(close(cell["target_share"], target), f"{key}: целевая доля")
        for c, p in cell["variants"].items():
            if p["tau"] is None:
                continue
            shares = {}
            for t, q in calibration["quantiles"][c].items():
                v = outcome_sum(full_val, c, mode, k, q)
                shares[float(t)] = v["spare_got"] / v["spare"]
            best = min(abs(v - target) for v in shares.values())
            expect(close(p["tau"], min(t for t, v in shares.items() if abs(v - target) == best)), f"{key}/{c}: τ")
        for name in SIM:
            p = cell["variants"][name]
            if p["tau"] is None:
                continue
            for slice_name, rows in (("full", blocks["full"]), ("absent", blocks["absent"])):
                got = simulation[key]["tables"][f"{slice_name}|both|{name}|R2"]
                ref = outcome_sum(rows, name, mode, k, p["q"])
                expect(close(got["transfer"], ref["transfer"], 1e-6) and close(got["needed_for_sales"], ref["needed"], 1e-6)
                       and close(got["transferred_spare"], ref["spare_got"], 1e-6) and close(got["spare"], ref["spare"], 1e-6),
                       f"{key}/{slice_name}/{name}: итоги передачи")
        for label, c in simulation[key]["comparisons"].items():
            a, b = label.split("_vs_")
            ra = outcome_sum(blocks["full"], a, mode, k, cell["variants"][a]["q"])
            rb = outcome_sum(blocks["full"], b, mode, k, cell["variants"][b]["q"])
            expect(close(c["needed_difference"], ra["needed"] - rb["needed"], 1e-6), f"{key}/{label}: ΣL")
            expect(c["needed_ci95"]["low"] <= c["needed_difference"] <= c["needed_ci95"]["high"], f"{key}/{label}: интервал")

    print(f"проверок {checked}, расхождений {len(problems)}; веса {chosen}; признаков D−1 сверено {later}")
    for p in problems[:20]:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
