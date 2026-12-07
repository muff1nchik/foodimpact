"""Независимая сверка сохранённого результата forecast-hybrid-pass1 (только стандартная библиотека).

    uv run python -I experiments/forecast_hybrid/verify.py [--dir КАТАЛОГ]

Проверяет контрольные суммы, состав прогнозов и отложенных пар, правило гибрида, отсутствие
будущих дат в окнах остатков и пересчитывает метрики, пары, дни и критерии (кроме бутстрепа)
по predictions.csv другой записью формул. Бутстреп проверяется только на согласованность знака.
"""

import csv
import gzip
import hashlib
import json
import statistics
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "experiments" / "results" / "forecast-hybrid-pass1"
METHODS = ("FourWeekMean", "Ridge", "C2", "Hybrid")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tol=1e-9) -> bool:
    return abs(a - b) <= tol


def stats(rows: list[dict], m: str) -> dict:
    errors = [r[m] - r["actual"] for r in rows]
    return {
        "mae": statistics.fmean(abs(e) for e in errors),
        "wape": sum(sorted(abs(e) for e in errors)) / sum(sorted(r["actual"] for r in rows)),
        "bias": statistics.fmean(errors),
        "under_share": statistics.fmean(1.0 if e < 0 else 0.0 for e in errors),
        "mean_underforecast": statistics.fmean(-e if e < 0 else 0.0 for e in errors),
        "predictions": len(rows),
    }


def main() -> int:
    folder = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else DIR
    problems, checked = [], 0

    def expect(ok: bool, message: str):
        nonlocal checked
        checked += 1
        if not ok:
            problems.append(message)

    for line in (folder / "checksums.sha256").read_text().splitlines():
        value, name = line.split("  ")
        expect(digest(folder / name) == value, f"контрольная сумма {name}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / config["heldout_pairs"]["lock"]).read_text(encoding="utf-8"))
    expect(digest(ROOT / config["heldout_pairs"]["file"]) == lock["sha256"], "список отложенных пар изменён")
    expect(lock["config_sha256"] == digest(Path(__file__).resolve().parent / "config.json"), "протокол изменён после выбора пар")

    def pairs_of(path: Path) -> set:
        with path.open(encoding="utf-8", newline="") as f:
            return {(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)}

    heldout = pairs_of(ROOT / config["heldout_pairs"]["file"])
    for other in config["heldout_pairs"]["disjoint_from"]:
        expect(not heldout & pairs_of(ROOT / other), f"пересечение с {other}")

    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as f:
        rows = [dict(r, actual=float(r["actual"]), stock=int(r["stock_hour6_22_cnt"]),
                     correction=float(r["Hybrid_correction"]), **{m: float(r[m]) for m in METHODS})
                for r in csv.DictReader(f)]
    expect(len(rows) == 14_000, "не 14 000 прогнозов")
    expect({(int(r["store_id"]), int(r["product_id"])) for r in rows} == heldout, "прогнозы не по отложенным парам")
    for r in rows:
        expect(date.fromisoformat(r["as_of"]) == date.fromisoformat(r["date"]) - timedelta(days=1), "as_of ≠ дата − 1")
        expect(all(r[m] >= 0 for m in METHODS), "отрицательный прогноз")
        expect(abs(r["Hybrid"] - max(r["Ridge"] + r["correction"], 0.0)) <= 1.01e-6, "Hybrid ≠ max(Ridge + поправка, 0)")
    weeks = {w: [date.fromisoformat(d) for d in spec["dates"]] for w, spec in config["check_weeks"].items()}
    for r in rows:
        first, last = weeks[r["week"]]
        expect(first <= date.fromisoformat(r["date"]) <= last, "дата вне недели")

    # Окна остатков: Ridge блока обучен только на днях раньше блока; остаток = факт − Ridge_oof.
    for week, t in training.items():
        test_start = weeks[week][0]
        for block in t["oof_blocks"]:
            start, end = (date.fromisoformat(d) for d in block["targets"])
            expect(date.fromisoformat(block["ridge_train_targets"][1]) == start - timedelta(days=1), "окно Ridge заходит в блок")
            expect(end < test_start, "блок остатков заходит в неделю проверки")
    with gzip.open(folder / "oof_residuals.csv.gz", "rt", encoding="utf-8", newline="") as f:
        oof = list(csv.DictReader(f))
    blocks = {(w, b["block"]): b["targets"] for w, t in training.items() for b in t["oof_blocks"]}
    for r in oof:
        a, b = blocks[(r["week"], int(r["block"]))]
        expect(a <= r["date"] <= b, "строка остатка вне своего блока")
        expect(abs(float(r["residual"]) - (float(r["actual"]) - float(r["ridge_oof"]))) <= 1.01e-6, "остаток ≠ факт − Ridge_oof")
    expect(len(oof) == sum(t["residual_model"]["rows"] for t in training.values()), "число строк остатков")

    def same(block: dict, chosen: list[dict], where: str):
        for m in METHODS:
            got = stats(chosen, m)
            for k, v in got.items():
                expect(close(block[m][k], v), f"{where}/{m}/{k}: {block[m][k]} ≠ {v}")

    same(summary["overall"], rows, "overall")
    same(summary["availability"]["full"], [r for r in rows if r["stock"] == 0], "full")
    same(summary["availability"]["absent"], [r for r in rows if r["stock"] > 0], "absent")
    for w in weeks:
        same(summary["by_week"][w], [r for r in rows if r["week"] == w], w)
    for d in summary["by_date"]:
        same(summary["by_date"][d], [r for r in rows if r["date"] == d], d)

    def wins(key, a, b) -> dict:
        totals: dict = {}
        for r in rows:
            totals[key(r)] = totals.get(key(r), 0.0) + abs(r[a] - r["actual"]) - abs(r[b] - r["actual"])
        return {"better": sum(v < -1e-9 for v in totals.values()), "equal": sum(abs(v) <= 1e-9 for v in totals.values()),
                "worse": sum(v > 1e-9 for v in totals.values()), "total": len(totals)}

    for name, c in summary["comparisons"].items():
        a, b = name.split("_vs_")
        diff = stats(rows, a)["mae"] - stats(rows, b)["mae"]
        expect(close(c["mae_difference"], diff), f"{name}: разница MAE")
        expect(c["pairs"] == wins(lambda r: (r["store_id"], r["product_id"]), a, b), f"{name}: пары")
        expect(c["days"] == wins(lambda r: r["date"], a, b), f"{name}: дни")
        expect(c["ci95"]["low"] <= diff <= c["ci95"]["high"], f"{name}: точечная разница вне интервала")

    d = summary["decision"]
    mae = {m: round(stats(rows, m)["mae"], 6) for m in ("Ridge", "C2", "Hybrid")}
    best = min(("Ridge", "C2"), key=lambda m: (mae[m], m != "Ridge"))
    expect(d["best_single"] == best, "лучший одиночный")
    expect(d["beats_both"] == (mae["Hybrid"] < mae["Ridge"] and mae["Hybrid"] < mae["C2"]), "beats_both")
    vs = summary["comparisons"][f"Hybrid_vs_{best}"]
    full = [r for r in rows if r["stock"] == 0]
    week_ok = all(stats([r for r in rows if r["week"] == w], "Hybrid")["mae"] < stats([r for r in rows if r["week"] == w], best)["mae"] for w in weeks)
    expect(d["checks"]["better_than_best_in_both_weeks"] == week_ok, "критерий недель")
    expect(d["checks"]["better_than_best_on_10_of_14_days"] == (vs["days"]["better"] >= 10), "критерий дней")
    expect(d["checks"]["reduction_vs_best_at_least_1_percent"]
           == (100 * (stats(rows, best)["mae"] - stats(rows, "Hybrid")["mae"]) / stats(rows, best)["mae"] >= 1.0), "критерий 1 %")
    expect(d["checks"]["full_availability_underforecast_within_5_percent"]
           == (stats(full, "Hybrid")["mean_underforecast"] <= 1.05 * stats(full, best)["mean_underforecast"]), "критерий недопрогноза")

    print(f"проверок {checked}, расхождений {len(problems)}")
    for p in problems[:20]:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
