"""Смесь MLP с историей наличия и старого гибрида Ridge + поправка CatBoost: прогноз на завтра и передача фонду.

    uv run python -I experiments/blend/select.py               # один раз, до расчёта
    uv run python -I experiments/blend/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/blend/verify.py

Компоненты берутся из сохранённых конфигов: MLP+avail (availability, 11 эпох), C2 (303 дерева),
гибрид forecast_hybrid (Ridge alpha 1 + CatBoost на остатке Ridge из последовательных окон).
Все компоненты обучаются на исходных 1000 парах на общих отсечках: validation (до 04.06),
19–25.06 (до 18.06), 26.06–02.07 (до 25.06). Веса смесей и буферы передачи выбираются на validation
и записываются на диск до чтения продаж отложенных пар (ранги 4001–5000). Продажи и наличие
реальные, остатки и передачи смоделированы. Все файлы, кроме timings.csv, детерминированы.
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
from datetime import date, datetime, timedelta
from importlib.metadata import version

import numpy as np

from experiments.availability import run as av
from experiments.forecast_h1.run import cpu_name
from experiments.forecast_hybrid import run as fh
from experiments.freshretail.fetch import sha256
from experiments.freshretail_eval import check
from experiments.report import table
from experiments.run import write_csv, write_json
from experiments.transfer_margin import run as tm

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "blend-pass1"
DATA = ROOT / "data" / "freshretailnet"
WEEKS = av.WEEKS
MAIN, ALT = "rolling_7d×1.5", "fixed_period×1"
VARIANTS = ("MLP", "Hybrid", "Blend_C2", "Blend_Hybrid")
SIM = ("MLP", "Blend_C2", "Blend_Hybrid")
SECOND = {"Blend_C2": "C2", "Blend_Hybrid": "Hybrid"}
COMPARISONS = {"Blend_Hybrid_vs_MLP": ("Blend_Hybrid", "MLP"), "Blend_Hybrid_vs_Blend_C2": ("Blend_Hybrid", "Blend_C2"),
               "Blend_C2_vs_MLP": ("Blend_C2", "MLP"), "Hybrid_vs_MLP": ("Hybrid", "MLP"),
               "Blend_Hybrid_vs_Hybrid": ("Blend_Hybrid", "Hybrid")}
SIM_COMPARISONS = {"Blend_Hybrid_vs_MLP": ("Blend_Hybrid", "MLP"), "Blend_C2_vs_MLP": ("Blend_C2", "MLP"),
                   "Blend_Hybrid_vs_Blend_C2": ("Blend_Hybrid", "Blend_C2")}
LABELS = {"MLP": "MLP с наличием", "Hybrid": "Гибрид Ridge + CatBoost", "Blend_C2": "Смесь MLP + C2",
          "Blend_Hybrid": "Смесь MLP + гибрид", "C2": "C2 (компонент)", "Ridge": "Ridge (компонент)"}


# ---------- формулы ----------

def blend(first: float, second: float, w: float) -> float:
    """w — вес второго прогноза; общее правило: не меньше 0, 6 знаков."""
    return av.publish((1.0 - w) * first + w * second)


def choose_weight(rows: list[dict], second: str, grid: list[float]) -> tuple[float, dict]:
    """Минимум MAE (округлённой до 6 знаков) на ранней валидации; при равенстве — меньший вес второго прогноза."""
    scores = {}
    for w in grid:
        errors = [abs(blend(r["MLP"], r[second], w) - r["actual"]) for r in rows]
        scores[w] = round(sum(errors) / len(errors), 6)
    return min(grid, key=lambda w: (scores[w], w)), {f"{w:.1f}": v for w, v in scores.items()}


def window_config(c2config: dict, fit_days: list[date], targets: list[date]) -> dict:
    """Календарь старого гибрида для общей отсечки: те же параметры, другие даты."""
    return dict(c2config, calendar=dict(c2config["calendar"], train_targets=[fit_days[0].isoformat(), fit_days[-1].isoformat()],
                                        test=[targets[0].isoformat(), targets[-1].isoformat()]))


# ---------- конфиги и пары ----------

def load_configs(config: dict) -> tuple[dict, dict, dict]:
    comp = config["components"]
    checks = [(comp["MLP"]["config"], comp["MLP"]["config_sha256"]), (comp["Hybrid"]["config"], comp["Hybrid"]["config_sha256"]),
              ("experiments/results/availability-pass1/tuning.json", comp["MLP"]["size_sha256"])]
    for path, value in checks:
        if sha256(ROOT / path) != value:
            raise SystemExit(f"сохранённый конфиг изменён: {path}")
    avc = json.loads((ROOT / comp["MLP"]["config"]).read_text(encoding="utf-8"))
    hc = json.loads((ROOT / comp["Hybrid"]["config"]).read_text(encoding="utf-8"))
    sizes = json.loads((ROOT / "experiments/results/availability-pass1/tuning.json").read_text(encoding="utf-8"))["sizes"]
    if sizes["MLP+avail"]["epochs"] != 11 or sizes["C2"]["trees"] != 303 or hc["ridge"]["alpha"] != 1.0:
        raise SystemExit("размеры компонентов отличаются от протокола")
    return avc, hc, {"epochs": sizes["MLP+avail"]["epochs"], "trees": sizes["C2"]["trees"]}


def pairs_of(config: dict) -> tuple[list, list, dict]:
    spec = config["training_pairs"]
    if sha256(ROOT / spec["file"]) != spec["sha256"]:
        raise SystemExit("обучающие пары изменены")
    training = av.read_pairs(ROOT / spec["file"])
    held = config["heldout_pairs"]
    lock = json.loads((ROOT / held["lock"]).read_text(encoding="utf-8"))
    if sha256(ROOT / held["file"]) != lock["sha256"] or lock["config_sha256"] != sha256(HERE / "config.json"):
        raise SystemExit("отложенные пары или протокол изменены после выбора пар")
    heldout = av.read_pairs(ROOT / held["file"])
    for other in held["disjoint_from"]:
        if set(av.read_pairs(ROOT / other)) & set(heldout):
            raise SystemExit(f"отложенные пары пересекаются с {other}")
    if len(training) != 1000 or len(set(heldout)) != 1000:
        raise SystemExit("не то число пар")
    return training, heldout, lock


# ---------- компоненты ----------

def seeds(config: dict) -> list[int]:
    return [config["seeds"]["main"], *config["seeds"]["spread"]]


def fit_components(config, avc, hc, size, sales, stock, pairs, fit_days, targets, timings, label) -> tuple[dict, dict]:
    """Все компоненты на одной отсечке: целевые дни обучения fit_days, признаки — только до D−1."""
    models = {}
    x, y, _ = av.build(sales, stock, pairs, fit_days, True)
    for s in seeds(config):
        started = time.perf_counter()
        models[f"MLP@{s}"] = av.mlp_fit(avc, x, y, s, size["epochs"])
        timings.append(dict(step=f"{label}:MLP@{s}", seconds=f"{time.perf_counter() - started:.4f}"))
    xb, yb, _ = av.build(sales, stock, pairs, fit_days, False)
    started = time.perf_counter()
    models["C2"] = av.catboost_fit(avc, xb, yb, config["seeds"]["main"], iterations=size["trees"])
    timings.append(dict(step=f"{label}:C2", seconds=f"{time.perf_counter() - started:.4f}"))
    c2config = window_config(tm.week_config(hc, "public_test_week"), fit_days, targets)
    started = time.perf_counter()
    hybrid, _, info = fh.train_week(hc, c2config, sales)  # дни с targets[0] отрезаются внутри
    timings.append(dict(step=f"{label}:Hybrid", seconds=f"{time.perf_counter() - started:.4f}"))
    models["Hybrid"] = (hybrid, c2config)
    info["ridge"] = {k: v for k, v in info["ridge"].items() if k in ("train_targets", "rows", "alpha", "intercept", "beta")}
    return models, info


def predict(config: dict, models: dict, sales, stock, pairs, targets) -> dict:
    xa, _, keys = av.build(sales, stock, pairs, targets, True)
    xb, _, _ = av.build(sales, stock, pairs, targets, False)
    out = {}
    for s in seeds(config):
        model, encode = models[f"MLP@{s}"]
        column = "MLP" if s == config["seeds"]["main"] else f"MLP@{s}"
        out[column] = {k: av.publish(v) for k, v in zip(keys, model.predict(encode(xa)))}
    out["C2"] = {k: av.publish(v) for k, v in zip(keys, av.catboost_predict(models["C2"], xb))}
    hybrid, c2config = models["Hybrid"]
    ridge = fh.predict_ridge(hybrid["ridge"], xb)
    fix = fh.predict_catboost(c2config, hybrid["residual"], xb)
    out["Ridge"] = {k: fh.publish(v) for k, v in zip(keys, ridge)}
    out["Hybrid_correction"] = {k: round(float(v), 6) for k, v in zip(keys, fix)}
    out["Hybrid"] = {k: fh.hybrid(out["Ridge"][k], float(v)) for k, v in zip(keys, fix)}
    return out


def add_blends(config: dict, rows: list[dict], weights: dict) -> None:
    for r in rows:
        for name, second in SECOND.items():
            r[name] = blend(r["MLP"], r[second], weights[name])
            for s in config["seeds"]["spread"]:
                r[f"{name}@{s}"] = blend(r[f"MLP@{s}"], r[second], weights[name])


def component_columns(config: dict) -> list[str]:
    return ["MLP", "C2", "Ridge", "Hybrid_correction", "Hybrid", *[f"MLP@{s}" for s in config["seeds"]["spread"]]]


def frame(config, got: dict, sales, stock, pairs, targets, fixed, week) -> list[dict]:
    """Строки как в availability.frame: признаки до D−1, наличие дня D — только для оценки."""
    shape = {"variants_order": component_columns(config), "seeds": {"spread": []}}
    return av.frame(shape, got, sales, stock, pairs, targets, fixed, week)


def reproduce_saved(path: Path, digest: str, column: str, got: dict) -> dict:
    if sha256(path) != digest:
        raise SystemExit(f"сохранённые прогнозы изменены: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        saved = {(int(r["store_id"]), int(r["product_id"]), r["date"]): float(r[column]) for r in csv.DictReader(f)}
    mine = {(p[0], p[1], d.isoformat()): v for (p, d), v in got.items()}
    if set(mine) != set(saved):
        raise SystemExit(f"набор прогнозов не совпал с {path}")
    worst = max(abs(mine[k] - saved[k]) for k in saved)
    result = {"reference": str(path.relative_to(ROOT)), "column": column, "predictions": len(saved),
              "max_abs_difference": worst, "passed": worst <= 1e-6}
    if not result["passed"]:
        raise SystemExit(f"ОСТАНОВКА: {column} не воспроизвёл {path}: {worst}")
    return result


# ---------- весь расчёт ----------

def forecasts(config: dict, paths: dict, out: Path) -> dict:
    avc, hc, size = load_configs(config)
    training, heldout, lock = pairs_of(config)
    eval_config = tm.week_config(config, "official_eval_week")
    coverage = check.coverage(paths["train"], paths["eval"], heldout, eval_config)
    if coverage["problems"]:
        raise SystemExit("ОСТАНОВКА до расчёта: " + "; ".join(coverage["problems"]))
    timings: list[dict] = []
    sales, stock = tm.load_week(paths, training, eval_config, "official_eval_week")

    # 1. Ранняя валидация на обучающих парах: веса смесей и рабочие точки передачи.
    v = config["windows"]["validation"]
    v_fit, v_targets = av.days(*v["fit_targets"]), av.days(*v["targets"])
    models, v_info = fit_components(config, avc, hc, size, sales, stock, training, v_fit, v_targets, timings, "validation")
    validation = frame(config, predict(config, models, sales, stock, training, v_targets), sales, stock, training,
                       v_targets, av.days("2024-05-08", "2024-06-04"), "validation")
    grid = config["weights"]["grid"]
    weights, scores = {}, {}
    for name, second in SECOND.items():
        weights[name], scores[name] = choose_weight(validation, second, grid)
    add_blends(config, validation, weights)
    calibration = operating_points(config, validation)

    # 2. Модели недель проверки и воспроизведение сохранённых прогнозов до чтения отложенных пар.
    week_models, training_info, reproduction = {}, {"validation": v_info}, {}
    for week in WEEKS:
        spec = config["windows"]["test"][week]
        fit_days, targets = av.days(*spec["fit_targets"]), av.days(*spec["targets"])
        week_models[week], training_info[week] = fit_components(config, avc, hc, size, sales, stock, training, fit_days,
                                                                targets, timings, week)
        got = predict(config, week_models[week], sales, stock, training, targets)
        reproduction[f"C2:{week}"] = tm.reproduce(config, week, [
            dict(store_id=p[0], product_id=p[1], date=d.isoformat(), C2=v) for (p, d), v in got["C2"].items()])
    rep = config["reproduction"]
    for column, source, ref, digest, saved_column in (
            ("Hybrid", "experiments/forecast_hybrid/heldout_pairs.csv", rep["hybrid_reference"], rep["hybrid_reference_sha256"], "Hybrid"),
            ("MLP", "experiments/availability/heldout_pairs.csv", rep["mlp_reference"], rep["mlp_reference_sha256"], "MLP+avail")):
        pairs = av.read_pairs(ROOT / source)
        o_sales, o_stock = tm.load_week(paths, pairs, eval_config, "official_eval_week")
        got = {}
        for week in WEEKS:
            targets = av.days(*config["windows"]["test"][week]["targets"])
            got |= predict(config, week_models[week], o_sales, o_stock, pairs, targets)[column]
        reproduction[column] = reproduce_saved(ROOT / ref, digest, saved_column, got)

    # 3. Веса и рабочие точки — на диск до чтения продаж отложенных пар.
    out.mkdir(parents=True, exist_ok=True)
    fixed = {"grid": grid, "rule": config["weights"]["rule"], "validation_mae": scores, "chosen": weights,
             "fixed_before_heldout": True}
    write_json(out / "weights.json", fixed)
    write_json(out / "calibration.json", calibration)
    write_csv(out / "validation_predictions.csv", validation)
    before = {n: sha256(out / n) for n in ("weights.json", "calibration.json", "validation_predictions.csv")}
    timings.append(dict(step="weights_and_points_saved", seconds="0", at=datetime.now().astimezone().isoformat(timespec="seconds")))

    # 4. Только теперь — продажи отложенных пар.
    h_sales, h_stock = tm.load_week(paths, heldout, eval_config, "official_eval_week")
    timings.append(dict(step="heldout_sales_loaded", seconds="0", at=datetime.now().astimezone().isoformat(timespec="seconds")))
    test, t_fixed = [], av.days("2024-05-22", "2024-06-18")
    for week in WEEKS:
        targets = av.days(*config["windows"]["test"][week]["targets"])
        got = predict(config, week_models[week], h_sales, h_stock, heldout, targets)
        test += frame(config, got, h_sales, h_stock, heldout, targets, t_fixed, week)
    add_blends(config, test, weights)
    return {"validation": validation, "test": test, "weights": fixed, "calibration": calibration, "before": before,
            "training": training_info, "reproduction": reproduction, "coverage": coverage, "timings": timings,
            "lock": lock, "missing": {"training_pairs": av.missing_counts(stock), "heldout_pairs": av.missing_counts(h_stock)}}


# ---------- точность ----------

def accuracy(config: dict, rows: list[dict]) -> dict:
    names, spec, spread = [*VARIANTS, "C2", "Ridge"], config["metrics"]["bootstrap"], config["seeds"]["spread"]
    full = [r for r in rows if r["stock_hour6_22_cnt"] == 0]
    result = {
        "overall": {m: av.metrics(rows, m) for m in names},
        "by_week": {w: {m: av.metrics([r for r in rows if r["week"] == w], m) for m in names} for w in WEEKS},
        "full": {m: av.metrics(full, m) for m in names},
        "absent": {m: av.metrics([r for r in rows if r["stock_hour6_22_cnt"] > 0], m) for m in names},
    }

    def at(m, s):
        return f"{m}@{s}" if m != "Hybrid" else m  # гибрид и C2 — один seed из сохранённых конфигов

    result["seeds"] = {m: {str(config["seeds"]["main"]): av.metrics(rows, m)["mae"],
                           **{str(s): av.metrics(rows, at(m, s))["mae"] for s in spread}} for m in VARIANTS}
    result["comparisons"] = {}
    for key, (a, b) in COMPARISONS.items():
        c = av.mae_compare(rows, a, b, spec)
        c["seed_differences"] = {str(config["seeds"]["main"]): c["mae_difference"],
                                 **{str(s): av.metrics(rows, at(a, s))["mae"] - av.metrics(rows, at(b, s))["mae"] for s in spread}}
        ua, ub = result["full"][a]["mean_underforecast"], result["full"][b]["mean_underforecast"]
        c["checks"] = {"beats": bool(c["mae_difference"] < 0 and c["ci95"]["high"] < 0 and c["weeks_better"] == len(WEEKS)),
                       "reduction_at_least_1_percent": bool(-c["relative_percent"] >= 1.0),
                       "full_underforecast_within_5_percent": bool(ua <= 1.05 * ub)}
        c["practical_gain"] = all(c["checks"].values())
        result["comparisons"][key] = c
    comps = result["comparisons"]
    result["decision"] = {
        "blend_hybrid_beats_mlp": comps["Blend_Hybrid_vs_MLP"]["checks"]["beats"],
        "blend_hybrid_beats_blend_c2": comps["Blend_Hybrid_vs_Blend_C2"]["checks"]["beats"],
        "practical_gain_over_mlp": comps["Blend_Hybrid_vs_MLP"]["practical_gain"],
        "practical_gain_over_blend_c2": comps["Blend_Hybrid_vs_Blend_C2"]["practical_gain"],
        "add_hybrid": comps["Blend_Hybrid_vs_MLP"]["practical_gain"] and comps["Blend_Hybrid_vs_Blend_C2"]["practical_gain"],
        "mae_leader": min(VARIANTS, key=lambda m: result["overall"][m]["mae"]),
    }
    return result


# ---------- передача ----------

def sim_columns(config: dict) -> list[str]:
    return [*SIM, *[f"{n}@{s}" for s in config["seeds"]["spread"] for n in SIM]]


def operating_points(config: dict, validation: list[dict]) -> dict:
    """Как availability.operating_points, но ориентир — MLP с τ = 0,70."""
    full = [r for r in validation if r["stock_hour6_22_cnt"] == 0]
    grid = av.tau_grid()
    q = {c: av.quantiles(validation, c, grid) for c in sim_columns(config)}
    result = {"quantiles": q, "points": {}}
    for mode, k in av.scenarios(config):
        s, f, a = av.arrays(full, "MLP", mode, k)
        target = av.share(av.vector_outcomes(s, f, a, q["MLP"]["0.70"]))
        points = {}
        for c in sim_columns(config):
            s, f, a = av.arrays(full, c, mode, k)
            shares = {t: av.share(av.vector_outcomes(s, f, a, q[c][f"{t:.2f}"])) for t in grid}
            r1 = av.share(av.vector_outcomes(s, f, a, -1.0))
            if target is None or any(v is None for v in shares.values()):
                points[c] = {"tau": None, "validation_share": None, "r1_validation_share": r1}
                continue
            tau = min(grid, key=lambda t: (abs(shares[t] - target), t))
            points[c] = {"tau": tau, "q": q[c][f"{tau:.2f}"], "validation_share": shares[tau], "r1_validation_share": r1}
        result["points"][av.scenario_key(mode, k)] = {"target_share": target, "variants": points}
    return result


def transfer_results(config: dict, test: list[dict], calibration: dict) -> dict:
    spec = config["metrics"]["bootstrap"]
    slices = {"full": [r for r in test if r["stock_hour6_22_cnt"] == 0],
              "absent": [r for r in test if r["stock_hour6_22_cnt"] > 0]}
    result = {}
    for mode, k in av.scenarios(config):
        key = av.scenario_key(mode, k)
        points = calibration["points"][key]["variants"]
        cell = {"tables": {}, "comparisons": {}, "seeds": {}}
        for slice_name, chosen in slices.items():
            for week in ("both", *WEEKS):
                part = chosen if week == "both" else [r for r in chosen if r["week"] == week]
                for c in SIM:
                    cell["tables"][f"{slice_name}|{week}|{c}|R1"] = av.totals(part, c, mode, k, -1.0)
                    if points[c]["tau"] is not None:
                        cell["tables"][f"{slice_name}|{week}|{c}|R2"] = av.totals(part, c, mode, k, points[c]["q"])
        if all(points[c]["tau"] is not None for c in sim_columns(config)):
            full = slices["full"]
            for label, (a, b) in SIM_COMPARISONS.items():
                c = av.transfer_compare(full, (a, points[a]["q"]), (b, points[b]["q"]), mode, k, spec)
                c["comparable"] = abs(c["share_difference_pp"]) <= 2.0
                c["risk_reduced"] = c["comparable"] and c["needed_ci95"]["high"] < 0
                cell["comparisons"][label] = c
            for s in config["seeds"]["spread"]:
                cell["seeds"][str(s)] = {}
                for label, (a, b) in SIM_COMPARISONS.items():
                    ta = av.totals(full, f"{a}@{s}", mode, k, points[f"{a}@{s}"]["q"])
                    tb = av.totals(full, f"{b}@{s}", mode, k, points[f"{b}@{s}"]["q"])
                    cell["seeds"][str(s)][label] = {
                        "needed_difference": ta["needed_for_sales"] - tb["needed_for_sales"],
                        "share_difference_pp": 100 * (ta["captured_share"] - tb["captured_share"])}
        result[key] = cell
    return result


def category(c: dict | None) -> str:
    if c is None:
        return "нет рабочих точек"
    if not c["comparable"]:
        return "доли разошлись"
    return "риск снижен" if c["risk_reduced"] else "снижение не доказано"


def transfer_verdicts(sim: dict) -> dict:
    out = {}
    for label in SIM_COMPARISONS:
        m, a = sim[MAIN]["comparisons"].get(label), sim[ALT]["comparisons"].get(label)
        out[label] = {"main": category(m), "alternative": category(a),
                      "changes": bool(category(m) != category(a)
                                      or (m is not None and a is not None
                                          and np.sign(m["needed_difference"]) != np.sign(a["needed_difference"])))}
    return out


# ---------- отчёт ----------

def f4(v):
    return "н/д" if v is None else f"{v:+.4f}" if v < 0 or v > 0 else "0.0000"


def m4(v):
    return "н/д" if v is None else f"{v:.4f}"


def pct(v):
    return "н/д" if v is None else f"{100 * v:.1f} %"


def yes(v: bool) -> str:
    return "да" if v else "нет"


def label(name: str, weights: dict) -> str:
    if name in weights:
        return f"{LABELS[name]} (w = {weights[name]:.1f})"
    return LABELS[name]


def render(config: dict, res: dict, acc: dict, cal: dict, sim: dict, verdicts: dict, inputs: dict) -> str:
    w = res["weights"]["chosen"]
    d = acc["decision"]
    comps = acc["comparisons"]
    parts = [
        "# Отчёт blend-pass1 (генерируется командой, вручную не править)\n",
        f"**{config['result_label'][0].upper() + config['result_label'][1:]}.** Продажи и наличие реальные: "
        f"FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0, ревизия `{config['dataset']['revision'][:12]}…`), продажи нормализованы "
        "авторами. **Остатки и передачи смоделированы.**\n",
        f"Протокол зафиксирован {config['protocol_fixed_at']} (sha256 `{inputs['config_sha256'][:8]}…`), отложенные пары "
        f"(ранги 4001–5000) сохранены {inputs['saved_at']} (sha256 `{inputs['pairs_sha256'][:8]}…`) до чтения их продаж. "
        "Все компоненты обучены на исходных 1000 парах на общих отсечках. Веса смесей и буферы выбраны на ранней валидации "
        "(обучающие пары, 05–18.06) и записаны на диск до чтения продаж отложенных пар.\n",
        "## Ответы\n",
        f"Выбранные веса второго прогноза: **смесь MLP + C2 — w = {w['Blend_C2']:.1f}**, "
        f"**смесь MLP + гибрид — w = {w['Blend_Hybrid']:.1f}** (сетка 0 … 1 с шагом 0,1; MAE ранней валидации).\n",
    ]
    rows = []
    for key in ("Blend_Hybrid_vs_MLP", "Blend_Hybrid_vs_Blend_C2", "Blend_C2_vs_MLP", "Hybrid_vs_MLP", "Blend_Hybrid_vs_Hybrid"):
        c = comps[key]
        a, b = COMPARISONS[key]
        rows.append([f"{LABELS[a]} − {LABELS[b]}", f"{f4(c['mae_difference'])} ({c['relative_percent']:+.2f} %)",
                     f"{f4(c['ci95']['low'])} … {f4(c['ci95']['high'])}", f"{c['weeks_better']} из 2",
                     " / ".join(f4(v) for v in c["seed_differences"].values()), yes(c["checks"]["beats"]),
                     yes(c["practical_gain"])])
    parts.append(table(["Сравнение", "Разница MAE", "95 % интервал по парам", "Недель лучше", "Разница по seed 42 / 7 / 2024",
                        "Обошла", "Практический выигрыш"], rows))
    parts.append(
        f"\nСмесь со старым гибридом обошла одиночную MLP: **{yes(d['blend_hybrid_beats_mlp'])}**; обошла смесь с C2: "
        f"**{yes(d['blend_hybrid_beats_blend_c2'])}**. Практический выигрыш (обошла, снижение MAE ≥ 1 %, недопрогноз при "
        f"полном наличии не хуже более чем на 5 %): над MLP — {yes(d['practical_gain_over_mlp'])}, над смесью с C2 — "
        f"{yes(d['practical_gain_over_blend_c2'])}. **Добавлять гибрид по заранее заданному правилу: "
        f"{yes(d['add_hybrid'])}.** Лидер по MAE: {LABELS[d['mae_leader']]}.\n")

    def metric_table(block):
        return table(["Вариант", "MAE", "WAPE", "Смещение", "Ниже факта", "Средний недопрогноз", "Прогнозов"],
                     [[label(m, w), m4(block[m]["mae"]), f"{block[m]['wape']:.3f}", f4(block[m]["bias"]),
                       pct(block[m]["under_share"]), m4(block[m]["mean_underforecast"]), str(block[m]["predictions"])]
                      for m in (*VARIANTS, "C2", "Ridge")])

    parts += ["## Точность: 1000 отложенных пар × 14 дней, основной seed\n",
              "Смещение = прогноз − факт; средний недопрогноз = среднее max(факт − прогноз, 0). C2 и Ridge — компоненты, "
              "для справки.\n", metric_table(acc["overall"]),
              "\n### Полное наличие с 6 до 22 в день D\n", metric_table(acc["full"]),
              "\n### Хотя бы час отсутствия в день D\n", metric_table(acc["absent"])]
    for week, title in WEEKS.items():
        parts += [f"\n### Неделя {title}\n", metric_table(acc["by_week"][week])]
    parts += ["\n### MAE по seed MLP (гибрид и C2 — один seed из сохранённых конфигов)\n",
              table(["Вариант", "seed 42", "seed 7", "seed 2024"],
                    [[label(m, w), *[m4(v) for v in acc["seeds"][m].values()]] for m in VARIANTS])]
    v_scores = res["weights"]["validation_mae"]
    parts += ["\n### Выбор весов на ранней валидации (MAE)\n",
              table(["w", *[LABELS[n] for n in SECOND]],
                    [[k, *[m4(v_scores[n][k]) for n in SECOND]] for k in v_scores["Blend_C2"]])]

    def transfer_table(cell_tables, slice_name, week, rules=("R1", "R2")):
        rows = []
        for rule in rules:
            for c in SIM:
                t = cell_tables.get(f"{slice_name}|{week}|{c}|{rule}")
                if t is None:
                    continue
                p = cal["points"][MAIN]["variants"][c]
                rows.append([label(c, w), "без буфера" if rule == "R1" else f"буфер τ = {p['tau']:.2f}",
                             f"{t['transfer']:.1f}", f"{t['needed_for_sales']:.1f}", f"{t['transferred_spare']:.1f}",
                             pct(t["captured_share"]), pct(p["r1_validation_share"] if rule == "R1" else p["validation_share"]),
                             pct(t["transfer_day_share"])])
        return table(["Вариант", "Правило", "ΣT", "ΣL", "Σ(T − L)", "Доля излишка", "Доля на validation", "Дней с передачей"], rows)

    main = sim[MAIN]
    parts += [f"\n## Передача фонду: основной сценарий — остаток 1,5 × среднее продаж за 7 дней\n",
              f"Рабочие точки выбраны на ранней валидации: целевая доля переданного излишка "
              f"{pct(cal['points'][MAIN]['target_share'])} (MLP, τ = 0,70). Ниже — отложенные пары, полное наличие, обе недели. "
              "ΣT — предложено, ΣL — понадобилось бы магазину, Σ(T − L) — действительно свободное у фонда, доля — от "
              "доступного излишка Σ max(S − A, 0).\n", transfer_table(main["tables"], "full", "both")]
    rows = []
    for key, c in main["comparisons"].items():
        a, b = SIM_COMPARISONS[key]
        rows.append([f"{LABELS[a]} − {LABELS[b]}", f"{c['needed_difference']:+.1f} ({c['needed_relative_percent']:+.1f} %)",
                     f"{c['needed_ci95']['low']:+.1f} … {c['needed_ci95']['high']:+.1f}", f"{c['share_difference_pp']:+.2f}",
                     f"{c['share_ci95_pp']['low']:+.2f} … {c['share_ci95_pp']['high']:+.2f}", yes(c["comparable"]),
                     "н/д" if c["spare_per_unit_needed_reduced"] is None else f"{c['spare_per_unit_needed_reduced']:.2f}",
                     category(c)])
    parts += ["\n", table(["Сравнение в рабочих точках", "Разница ΣL", "95 % интервал ΣL", "Разница доли, п.п.",
                           "95 % интервал доли", "Доли сопоставимы",
                           "Фонд теряет свободного на 1 ед. снижения L (минус — получает больше)", "Вывод"], rows)]
    rows = [[s, *[f"{v[k]['needed_difference']:+.1f} / {v[k]['share_difference_pp']:+.2f}" for k in SIM_COMPARISONS]]
            for s, v in main["seeds"].items()]
    parts += ["\n", table(["Seed MLP", *[f"{LABELS[a]} − {LABELS[b]}: ΣL / доля, п.п." for a, b in SIM_COMPARISONS.values()]], rows)]
    for week, title in WEEKS.items():
        parts += [f"\n### Неделя {title}, полное наличие\n", transfer_table(main["tables"], "full", week, ("R2",))]
    parts += ["\n### Дни с отсутствием товара (продажи могут занижать спрос)\n", transfer_table(main["tables"], "absent", "both")]

    rows = []
    for key, cell in sim.items():
        line = [key, pct(cal["points"][key]["target_share"])]
        for label_ in SIM_COMPARISONS:
            c = cell["comparisons"].get(label_)
            line.append("н/д" if c is None else f"{c['needed_difference']:+.1f} [{c['needed_ci95']['low']:+.1f} … "
                        f"{c['needed_ci95']['high']:+.1f}], доля {c['share_difference_pp']:+.2f} п.п. — {category(c)}")
        rows.append(line)
    parts += ["\n## Другие сценарии остатков (полное наличие, рабочие точки своего сценария)\n",
              table(["Сценарий", "Целевая доля", *[f"{LABELS[a]} − {LABELS[b]}: ΣL" for a, b in SIM_COMPARISONS.values()]], rows),
              "\n", table(["Сравнение", "Основной сценарий (скользящий × 1,5)", "Другой сценарий (фиксированный × 1)", "Вывод меняется"],
                          [[f"{LABELS[a]} − {LABELS[b]}", verdicts[k]["main"], verdicts[k]["alternative"], yes(verdicts[k]["changes"])]
                           for k, (a, b) in SIM_COMPARISONS.items()])]

    rep = res["reproduction"]
    parts += ["\n## Воспроизведение и ограничения\n",
              f"- До чтения отложенных пар компоненты воспроизвели сохранённые прогнозы: C2 исходных пар — "
              f"{max(rep[f'C2:{x}']['max_abs_difference'] for x in WEEKS):.1e}; гибрид отложенных пар forecast-hybrid-pass1 — "
              f"{rep['Hybrid']['max_abs_difference']:.1e}; MLP+avail отложенных пар availability-pass1 — "
              f"{rep['MLP']['max_abs_difference']:.1e} (допуск 1e-6).",
              f"- Пропусков наличия: {res['missing']}.",
              "- Недели 19.06–02.07 уже использовались на других парах: это перенос на новые пары, не на новое время; две недели.",
              "- Веса смесей и буферы выбраны на одной и той же ранней валидации; гибрид на ней обучен на более коротком окне "
              "(Ridge первого блока остатков видит 13 дней).",
              "- Гибрид и C2 — один seed из сохранённых конфигов; разброс по seed показан только для MLP.",
              "- Остатки, передачи и буфер смоделированы; спрос в часы отсутствия не восстанавливался.",
              "- Демо и его база не менялись.\n"]
    return "\n".join(parts)


def run(config_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = {"train": DATA / config["dataset"]["revision"] / "train.parquet",
             "eval": DATA / config["dataset"]["revision"] / "eval" / "eval.parquet"}
    for key, path in paths.items():
        if sha256(path) != config["dataset"][f"{key}_sha256"]:
            raise SystemExit(f"{path} отличается от зафиксированной ревизии")
    res = forecasts(config, paths, out)
    acc = accuracy(config, res["test"])
    sim = transfer_results(config, res["test"], res["calibration"])
    verdicts = transfer_verdicts(sim)
    inputs = {"config_sha256": res["lock"]["config_sha256"], "saved_at": res["lock"]["saved_at"],
              "pairs_sha256": res["lock"]["sha256"]}
    if any(sha256(out / n) != v for n, v in res["before"].items()):
        raise SystemExit("веса или рабочие точки изменились после чтения отложенных пар")

    write_json(out / "config.json", config)
    write_json(out / "coverage.json", res["coverage"])
    write_json(out / "training.json", {"components": res["training"], "missing_availability_values": res["missing"]})
    write_json(out / "reproduction.json", res["reproduction"])
    write_csv(out / "predictions.csv", res["test"])
    write_json(out / "simulation.json", sim)
    write_json(out / "summary.json", {"label": config["result_label"], "weights": res["weights"]["chosen"],
                                      "accuracy": acc, "transfer": verdicts})
    (out / "report.md").write_text(render(config, res, acc, res["calibration"], sim, verdicts, inputs), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), ROOT / "experiments" / "availability" / "run.py",
                      ROOT / "experiments" / "forecast_hybrid" / "run.py", ROOT / "experiments" / "forecast_h1" / "model.py",
                      ROOT / "experiments" / "transfer_margin" / "run.py", ROOT / "experiments" / "transfer_h1" / "run.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/blend/run.py",
        "inputs": inputs,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("catboost", "scikit-learn", "numpy", "pyarrow")},
        "platform": f"{platform.system()} {platform.machine()}", "cpu": cpu_name(), "cpu_count": os.cpu_count(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    })
    names = sorted(f.name for f in out.iterdir() if f.name not in ("timings.csv", "checksums.sha256", "manifest.json"))
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    total = time.perf_counter() - started
    write_csv(out / "timings.csv", [dict(r, at=r.get("at", "")) for r in res["timings"]]
              + [dict(step="whole_run", seconds=f"{total:.4f}", at="")])
    print(f"готово за {total:.0f} с; веса {res['weights']['chosen']}; решение {acc['decision']}; передача {verdicts}; {out}")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="каталог для повтора; по умолчанию сохранённый результат")
    args = parser.parse_args()
    if args.out is None and OUT.exists():
        raise SystemExit(f"результат уже сохранён: {OUT}; для повтора укажите --out")
    run(HERE / "config.json", args.out or OUT)


if __name__ == "__main__":
    main()
