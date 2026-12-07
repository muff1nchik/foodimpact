"""Страховой запас при передаче излишка: проверка на других 1000 парах FreshRetailNet в тот же период.

    uv run python -I experiments/transfer_margin/select.py               # один раз, до расчёта
    uv run python -I experiments/transfer_margin/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/transfer_margin/verify.py

Правила: R0 — не передавать; R1 — T = max(S − F, 0); R2(τ) — T = max(S − F − M, 0), M = max(0, q_τ) × F.
q_τ — квантиль относительной ошибки C2 на сохранённом validation исходных пар. C2 переобучается на исходных
парах с прежними параметрами и обязан воспроизвести их сохранённые прогнозы. Продажи реальные, остатки
и передачи смоделированы. Протокол — config.json. Без --out результаты пишутся в
experiments/results/transfer-margin-pass1 и повторно не перезаписываются. Все файлы, кроме timings.csv,
детерминированы.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import time
from datetime import date
from importlib.metadata import version

import numpy as np

from experiments.forecast_h1.run import cpu_name
from experiments.freshretail import data
from experiments.freshretail.fetch import sha256
from experiments.freshretail_eval import check
from experiments.freshretail_test import run as pt
from experiments.report import number, table
from experiments.run import write_csv, write_json
from experiments.transfer_h1.run import outcome

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "transfer-margin-pass1"
DATA = ROOT / "data" / "freshretailnet"
WEEKS = {"public_test_week": "19–25.06", "official_eval_week": "26.06–02.07"}
MODES = {"rolling_7d": "Скользящее среднее 7 дней", "fixed_period": "Фиксированное среднее 22.05–18.06"}
SLICES = {"full": "Полное наличие с 6 до 22 (основной срез)", "all_days": "Все дни"}
KEYS = ("transfer", "needed_for_sales", "transferred_spare", "spare", "shortage_anyway")


# ---------- формулы ----------

def quantile(values: list[float], q: float) -> float:
    """Линейная интерполяция между порядковыми статистиками (тип 7, как numpy по умолчанию)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def margin(forecast: float, q: float, scale: str) -> float:
    """Страховой запас с нижней границей в нуле. relative: доля прогноза; absolute: норм. единицы."""
    floored = max(q, 0.0)
    if scale == "relative":
        return floored * forecast
    if scale == "absolute":
        return floored
    raise ValueError(scale)


def transfer(stock: float, forecast: float, reserve: float = 0.0) -> float:
    """Решение вечером накануне: только запас, прогноз и страховой запас, факт дня сюда не передаётся."""
    return max(stock - forecast - reserve, 0.0)


def rule_names(config: dict) -> list[str]:
    taus = config["margin"]["tau_levels"]
    return ["R0", "R1", *[f"R2@{t}" for t in taus], *[f"Abs@{t}" for t in taus]]


def decide(rule: str, stock: float, forecast: float, calibration: dict) -> float:
    if rule == "R0":
        return 0.0
    if rule == "R1":
        return transfer(stock, forecast)
    kind, tau = rule.split("@")
    scale = "relative" if kind == "R2" else "absolute"
    q = calibration[scale][tau]
    return transfer(stock, forecast, margin(forecast, q, scale))


def stock_level(row: dict, mode: str, multiplier: float) -> float:
    base = {"rolling_7d": row["mean_7"], "fixed_period": row["mean_fixed"]}[mode]
    return multiplier * base


def price(r1: dict, r2: dict, tolerance: float) -> dict:
    """Сколько действительно свободного фонд недополучает на единицу, сохранённую для продаж (R2 против R1)."""
    saved = r1["needed_for_sales"] - r2["needed_for_sales"]
    lost = r1["transferred_spare"] - r2["transferred_spare"]
    return {
        "saved_for_sales": saved,
        "lost_spare": lost,
        "spare_per_saved_unit": lost / saved if saved > tolerance else None,
        "saved_share_of_r1_needed": saved / r1["needed_for_sales"] if r1["needed_for_sales"] > tolerance else None,
        "kept_share_of_r1_spare": (r2["transferred_spare"] / r1["transferred_spare"]
                                   if r1["transferred_spare"] > tolerance else None),
    }


def almost_stops(rule: dict, r1: dict | None, config: dict) -> bool:
    """Передача почти прекращается: ≤ 10 % объёма R1 или ≤ 5 % товаро-дней с передачей (для R1 — второе)."""
    if rule["day_share_with_transfer"] <= 0.05:
        return True
    return r1 is not None and rule["transfer"] <= 0.10 * r1["transfer"]


# ---------- калибровка ----------

def calibrate(config: dict) -> dict:
    spec = config["calibration"]
    path = ROOT / spec["file"]
    if sha256(path) != spec["sha256"]:
        raise SystemExit(f"сохранённые прогнозы validation изменены: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = [dict(actual=float(r["actual"]), forecast=float(r["C2"]), mean_7=float(r["mean_7"]),
                     full=int(r["stock_hour6_22_cnt"]) == 0, date=r["date"]) for r in csv.DictReader(f)]
    first, last = spec["dates"]
    if not all(first <= r["date"] <= last for r in rows):
        raise SystemExit("в калибровке есть даты вне validation")
    taus = config["margin"]["tau_levels"]
    full = [r for r in rows if r["full"]]
    usable = [r for r in full if r["forecast"] > 1e-6]
    relative = [(r["actual"] - r["forecast"]) / r["forecast"] for r in usable]
    absolute = [r["actual"] - r["forecast"] for r in full]
    every = [r for r in rows if r["forecast"] > 1e-6]
    edges = [quantile([r["mean_7"] for r in full], q) for q in (0.2, 0.4, 0.6, 0.8)]

    def group(value):
        return sum(value >= e for e in edges)

    by_level = []
    for g in range(5):
        part = [r for r in usable if group(r["mean_7"]) == g]
        by_level.append({
            "group": g + 1, "rows": len(part),
            "mean_7_average": math.fsum(r["mean_7"] for r in part) / len(part),
            "absolute_q": {str(t): quantile([r["actual"] - r["forecast"] for r in part], t) for t in taus},
            "relative_q": {str(t): quantile([(r["actual"] - r["forecast"]) / r["forecast"] for r in part], t)
                           for t in taus},
        })
    return {
        "rows_total": len(rows), "rows_full": len(full), "rows_excluded_small_forecast": len(full) - len(usable),
        "relative": {str(t): quantile(relative, t) for t in taus},
        "absolute": {str(t): quantile(absolute, t) for t in taus},
        "reference_all_days_relative": {str(t): quantile([(r["actual"] - r["forecast"]) / r["forecast"]
                                                          for r in every], t) for t in taus},
        "low_sales_edge_mean_7": edges[0],
        "mean_7_group_edges": edges,
        "by_mean_7_group": by_level,
    }


# ---------- прогнозы проверочных пар ----------

def check_pairs(config: dict) -> list[tuple[int, int]]:
    spec = config["check_pairs"]
    lock = json.loads((ROOT / spec["lock"]).read_text(encoding="utf-8"))
    path = ROOT / spec["file"]
    if sha256(path) != lock["sha256"]:
        raise SystemExit("check_pairs.csv отличается от сохранённого до расчёта")
    with path.open(encoding="utf-8", newline="") as f:
        pairs = [(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)]
    original = set(original_pairs(config))
    if len(pairs) != spec["count"] or len(set(pairs)) != len(pairs) or set(pairs) & original:
        raise SystemExit("проверочные пары: не то число, повторы или пересечение с исходными")
    return pairs


def original_pairs(config: dict) -> list[tuple[int, int]]:
    week = config["check_weeks"]["public_test_week"]
    return pt.saved_pairs(json.loads((ROOT / week["c2_config"]).read_text(encoding="utf-8")))


def week_config(config: dict, week: str) -> dict:
    spec = config["check_weeks"][week]
    path = ROOT / spec["c2_config"]
    if sha256(path) != spec["c2_config_sha256"]:
        raise SystemExit(f"конфиг C2 изменён: {path}")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if loaded["calendar"]["test"] != spec["dates"]:
        raise SystemExit(f"даты недели {week} не совпадают с конфигом C2")
    return loaded


def load_week(paths: dict, pairs: list, c2config: dict, week: str):
    """История с 28.03 до конца недели проверки; дни недели для официального eval берутся из eval.parquet."""
    p = pt.periods(c2config)
    first, targets = p["first"], p["test_targets"]
    if week == "public_test_week":
        return data.load(paths["train"], pairs, first, targets[-1])
    sales, stock = data.load(paths["train"], pairs, first, p["train_targets"][-1])
    new_sales, new_stock = data.load(paths["eval"], pairs, targets[0], targets[-1])
    for pair in pairs:
        sales[pair] |= new_sales[pair]
        stock[pair] |= new_stock[pair]
    return sales, stock


def reproduce(config: dict, week: str, rows: list[dict]) -> dict:
    spec = config["check_weeks"][week]
    path = ROOT / spec["reproduction_reference"]
    if sha256(path) != spec["reproduction_sha256"]:
        raise SystemExit(f"сохранённые прогнозы изменены: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        saved = {(int(r["store_id"]), int(r["product_id"]), r["date"]): float(r["C2"]) for r in csv.DictReader(f)}
    got = {(r["store_id"], r["product_id"], r["date"]): r["C2"] for r in rows}
    if set(got) != set(saved):
        raise SystemExit(f"{week}: набор прогнозов исходных пар не совпал с сохранённым")
    worst = max(abs(got[k] - saved[k]) for k in saved)
    result = {"predictions": len(saved), "max_abs_difference": worst, "passed": worst <= 1e-6}
    if not result["passed"]:
        raise SystemExit(f"ОСТАНОВКА: C2 не воспроизвёл сохранённые прогнозы исходных пар ({week}): {worst}")
    return result


def forecasts(config: dict, paths: dict) -> tuple[list[dict], dict, list[dict]]:
    pairs, original = check_pairs(config), original_pairs(config)
    fixed = [date.fromisoformat(d) for d in config["stock_modes"]["fixed_period_dates"]]
    fixed_days = pt.days(*config["stock_modes"]["fixed_period_dates"])
    rows, reproduction, timings = [], {}, []
    for week in WEEKS:
        c2config = week_config(config, week)
        if week == "official_eval_week":
            coverage = check.coverage(paths["train"], paths["eval"], pairs, c2config)
            if coverage["problems"]:
                raise SystemExit("ОСТАНОВКА до расчёта: " + "; ".join(coverage["problems"]))
        targets = pt.periods(c2config)["test_targets"]
        if fixed[1] >= targets[0]:
            raise SystemExit("фиксированный период должен закончиться до недели проверки")
        sales, stock = load_week(paths, original, c2config, week)
        model, training, seconds = pt.train(c2config, sales)  # дни недели отрезаются внутри
        timings.append(dict(step=f"fit_C2_{week}", seconds=f"{seconds:.4f}"))
        reproduction[week] = reproduce(config, week, pt.forecast(c2config, model, sales, stock, targets))
        reproduction[week]["training"] = training
        # Продажи проверочных пар читаются только после успешного воспроизведения.
        sales, stock = load_week(paths, pairs, c2config, week)
        for r in pt.forecast(c2config, model, sales, stock, targets):
            history = sales[(r["store_id"], r["product_id"])]
            rows.append(dict(
                week=week, store_id=r["store_id"], product_id=r["product_id"], as_of=r["as_of"], date=r["date"],
                actual=r["actual"], C2=r["C2"], mean_7=r["mean_7"],
                mean_fixed=round(math.fsum(history[d] for d in fixed_days) / len(fixed_days), 9),
                lag_1=r["lag_1"], lag_7=r["lag_7"], zero_rate_7=r["zero_rate_7"], weekday=r["weekday"],
                stock_hour6_22_cnt=r["stock_hour6_22_cnt"], out_of_stock_hours_24=r["out_of_stock_hours_24"],
            ))
    return rows, reproduction, timings


def load_forecasts(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return [dict(r, store_id=int(r["store_id"]), product_id=int(r["product_id"]), actual=float(r["actual"]),
                     C2=float(r["C2"]), mean_7=float(r["mean_7"]), mean_fixed=float(r["mean_fixed"]),
                     stock_hour6_22_cnt=int(r["stock_hour6_22_cnt"])) for r in csv.DictReader(f)]


# ---------- оценка ----------

def aggregate(outcomes: list[dict], tolerance: float) -> dict:
    n = len(outcomes)
    totals = {k: math.fsum(o[k] for o in outcomes) for k in KEYS}
    transfer_days = sum(o["transfer"] > tolerance for o in outcomes)
    excess_days = sum(o["needed_for_sales"] > tolerance for o in outcomes)
    return totals | {
        "pair_days": n,
        "transfer_days": transfer_days,
        "excess_days": excess_days,
        "day_share_with_transfer": transfer_days / n,
        "excess_day_share": excess_days / n,
        "captured_share_of_spare": totals["transferred_spare"] / totals["spare"] if totals["spare"] > tolerance else None,
        "needed_share_of_transfer": (totals["needed_for_sales"] / totals["transfer"]
                                     if totals["transfer"] > tolerance else None),
    }


def simulate(rows: list[dict], mode: str, multiplier: float, config: dict, calibration: dict) -> list[dict]:
    """{rule: outcome} на каждую строку rows — все правила на одних и тех же товаро-днях."""
    rules = rule_names(config)
    result = []
    for r in rows:
        stock = stock_level(r, mode, multiplier)
        result.append({rule: outcome(stock, decide(rule, stock, r["C2"], calibration), r["actual"]) for rule in rules})
    return result


def pick(rows: list[dict], slice_name: str, week: str | None) -> list[int]:
    return [i for i, r in enumerate(rows)
            if (slice_name == "all_days" or r["stock_hour6_22_cnt"] == 0) and (week is None or r["week"] == week)]


def bootstrap(rows: list[dict], decisions: list[dict], rules: list[str], config: dict) -> dict:
    """Пары с возвращением; одни и те же реплики для всех ячеек."""
    spec, tol = config["bootstrap"], config["tolerance"]
    index = pick(rows, "full", None)
    pairs = sorted({(rows[i]["store_id"], rows[i]["product_id"]) for i in index})
    position = {p: j for j, p in enumerate(pairs)}
    owner = np.array([position[(rows[i]["store_id"], rows[i]["product_id"])] for i in index])
    rng = np.random.default_rng(spec["seed"])
    draws = rng.integers(0, len(pairs), size=(spec["replicates"], len(pairs)))
    weights = np.stack([np.bincount(d, minlength=len(pairs)) for d in draws]).astype(float)

    def per_pair(rule, key):
        return np.bincount(owner, weights=[decisions[i][rule][key] for i in index], minlength=len(pairs))

    base_needed, base_spare = per_pair("R1", "needed_for_sales"), per_pair("R1", "transferred_spare")
    result = {}
    for rule in rules:
        saved = weights @ (base_needed - per_pair(rule, "needed_for_sales"))
        lost = weights @ (base_spare - per_pair(rule, "transferred_spare"))
        kept = weights @ per_pair(rule, "transferred_spare")
        total = weights @ base_spare
        defined = saved > tol
        ratio = lost[defined] / saved[defined]
        undefined = int((~defined).sum())
        ok = undefined <= 0.01 * spec["replicates"]
        result[rule] = {
            "undefined_replicates": undefined,
            "spare_per_saved_unit_ci95": [float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))] if ok else None,
            "kept_share_of_r1_spare_ci95": ([float(np.quantile(kept / total, 0.025)), float(np.quantile(kept / total, 0.975))]
                                            if (total > tol).all() else None),
        }
    return {"pairs": len(pairs), "replicates": spec["replicates"], "seed": spec["seed"], "rules": result}


def evaluate(config: dict, rows: list[dict], calibration: dict) -> dict:
    tol = config["tolerance"]
    rules = rule_names(config)
    margin_rules = [r for r in rules if r.startswith(("R2@", "Abs@"))]
    low_edge = calibration["low_sales_edge_mean_7"]
    cells = {}
    for mode, k in itertools.product(MODES, config["stock_modes"]["multipliers"]):
        decisions = simulate(rows, mode, k, config, calibration)
        cell = {}
        for slice_name in SLICES:
            cell[slice_name] = {}
            for week in [None, *WEEKS]:
                index = pick(rows, slice_name, week)
                aggregates = {rule: aggregate([decisions[i][rule] for i in index], tol) for rule in rules}
                for rule, a in aggregates.items():
                    a["almost_stops"] = (None if rule == "R0" else
                                         almost_stops(a, None if rule == "R1" else aggregates["R1"], config))
                prices = {rule: price(aggregates["R1"], aggregates[rule], tol) for rule in margin_rules}
                cell[slice_name][week or "pooled"] = {"rules": aggregates, "versus_r1": prices}
        index = pick(rows, "full", None)
        cell["full"]["pooled"]["bootstrap"] = bootstrap(rows, decisions, margin_rules, config)
        cell["full"]["pooled"]["by_sales_level"] = {
            name: {rule: aggregate([decisions[i][rule] for i in index if test(rows[i]["mean_7"])], tol)
                   for rule in rules if rule != "R0"}
            for name, test in (("low", lambda m: m < low_edge), ("rest", lambda m: m >= low_edge))
        }
        cells[f"{mode}|{k}"] = cell
    return {"cells": cells, "dependence": dependence(config, cells)}


def dependence(config: dict, cells: dict) -> dict:
    """Критерий из протокола: флаг «почти прекращается», цена ×1,5, доля свободного ±15 п.п."""
    found = []
    for k in config["stock_modes"]["multipliers"]:
        a, b = (cells[f"{m}|{k}"]["full"]["pooled"] for m in MODES)
        for rule in ["R1", *[f"R2@{t}" for t in config["margin"]["tau_levels"]]]:
            ra, rb = a["rules"][rule], b["rules"][rule]
            reasons = []
            if ra["almost_stops"] != rb["almost_stops"]:
                reasons.append("признак «почти прекращается»")
            if rule != "R1":
                pa, pb = a["versus_r1"][rule]["spare_per_saved_unit"], b["versus_r1"][rule]["spare_per_saved_unit"]
                if (pa is None) != (pb is None) or (pa is not None and pb is not None
                                                    and (min(pa, pb) <= 0 or max(pa, pb) / min(pa, pb) > 1.5)):
                    reasons.append("цена запаса")
            ca, cb = ra["captured_share_of_spare"], rb["captured_share_of_spare"]
            if ca is not None and cb is not None and abs(ca - cb) > 0.15:
                reasons.append("доля переданного свободного")
            found.append({"multiplier": k, "rule": rule, "reasons": reasons})
    return {"cells": found, "depends": any(c["reasons"] for c in found)}


# ---------- отчёт ----------

def amount(value) -> str:
    return number(value, 1)


def share(value) -> str:
    return "н/д" if value is None else f"{value:.1%}"


def rule_title(rule: str) -> str:
    if rule == "R0":
        return "R0 не передавать"
    if rule == "R1":
        return "R1 сверх прогноза"
    kind, tau = rule.split("@")
    return f"R2 τ={tau}" if kind == "R2" else f"абс. τ={tau}"


def ci(values) -> str:
    return "н/д" if values is None else f"[{values[0]:.2f}; {values[1]:.2f}]"


def rules_table(block: dict, rules: list[str]) -> str:
    rows = []
    for rule in rules:
        a = block["rules"][rule]
        rows.append([rule_title(rule), amount(a["transfer"]), amount(a["needed_for_sales"]),
                     amount(a["transferred_spare"]), share(a["captured_share_of_spare"]),
                     share(a["day_share_with_transfer"]), share(a["excess_day_share"]),
                     "**да**" if a["almost_stops"] and rule != "R0" else ""])
    return table(["Правило", "Передано", "Пригодилось бы магазину", "Действительно свободно из переданного",
                  "Доля свободного передана", "Дни с передачей", "Дни с изъятием нужного", "Почти прекращается"], rows)


def price_rows(config: dict, cells: dict, slice_name: str, week: str, with_ci: bool) -> list[list]:
    rows = []
    for mode, title in MODES.items():
        for k in config["stock_modes"]["multipliers"]:
            block = cells[f"{mode}|{k}"][slice_name][week]
            for tau in config["margin"]["tau_levels"]:
                rule = f"R2@{tau}"
                p, a = block["versus_r1"][rule], block["rules"][rule]
                line = [title, f"{k} ×", tau, amount(p["saved_for_sales"]), amount(p["lost_spare"]),
                        number(p["spare_per_saved_unit"], 2)]
                if with_ci:
                    line.append(ci(block["bootstrap"]["rules"][rule]["spare_per_saved_unit_ci95"]))
                line += [share(p["saved_share_of_r1_needed"]), share(p["kept_share_of_r1_spare"]),
                         "**да**" if a["almost_stops"] else ""]
                rows.append(line)
    return rows


PRICE_HEADER = ["Остаток", "k", "τ", "Сохранено для продаж", "Фонд недополучил свободного", "Цена: свободного за 1 ед."]
PRICE_TAIL = ["Изъятие нужного снижено", "Свободного сохранено от R1", "Почти прекращается"]


def render(config: dict, calibration: dict, reproduction: dict, summary: dict, inputs: dict) -> str:
    cells, rules = summary["cells"], rule_names(config)
    main_rules = [r for r in rules if not r.startswith("Abs@")]
    taus = config["margin"]["tau_levels"]
    any_cell = cells[f"rolling_7d|{config['stock_modes']['multipliers'][0]}"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        "**Продажи реальные, остатки и передачи смоделированы.** FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0), "
        "нормализованные единицы. Начального остатка в датасете нет: он задан двумя способами. Ни одна передача не "
        "происходила.\n",
        f"Протокол записан {config['fixed_at']} до выбора проверочных пар. Проверочные пары — ранги 1001–2000 "
        f"того же хеша (сохранены {inputs['pairs_saved_at']}, sha256 `{inputs['pairs_sha256'][:12]}…`), без "
        "пересечения с исходными. Даты 19.06–02.07 уже использовались на исходных парах: проверяется перенос "
        "на другие пары в тот же период.\n",
        "Правила: R0 — ничего не передавать; R1 — T = max(S − F, 0); R2(τ) — T = max(S − F − M, 0), "
        "M = max(0, q_τ) × F, F — прогноз C2 на завтра. Все правила считаются на одних и тех же товаро-днях. "
        "«Пригодилось бы» L = min(A, S) − min(A, S − T); «действительно свободно из переданного» = T − L; "
        "«свободно всего» = max(S − A, 0).\n",
        "## Воспроизведение C2 на исходных парах\n",
        table(["Неделя", "Целевые дни обучения", "Деревьев", "Прогнозов исходных пар", "Макс. расхождение с сохранёнными"],
              [[WEEKS[w], " … ".join(r["training"]["train_targets"]), r["training"]["trees_used"], r["predictions"],
                f"{r['max_abs_difference']:.1e}"] for w, r in reproduction.items()]),
        "## Калибровка (validation исходных пар, 05.06–18.06)\n",
        f"Строк validation {calibration['rows_total']}, из них полного наличия {calibration['rows_full']} "
        f"(исключено с прогнозом ≈ 0: {calibration['rows_excluded_small_forecast']}).\n",
        table(["τ", "q_τ относительной ошибки (рабочая)", "то же по всем дням (справка)", "q_τ абсолютной ошибки (диагностика)"],
              [[t, f"{calibration['relative'][str(t)]:+.3f}", f"{calibration['reference_all_days_relative'][str(t)]:+.3f}",
                f"{calibration['absolute'][str(t)]:+.3f}"] for t in taus]),
        "Шкала по уровню продаж (пятые части по mean_7 строк калибровки):\n",
        table(["Группа", "Строк", "Средний mean_7", *[f"абс. q{t}" for t in taus], *[f"отн. q{t}" for t in taus]],
              [[g["group"], g["rows"], number(g["mean_7_average"], 3),
                *[f"{g['absolute_q'][str(t)]:+.2f}" for t in taus], *[f"{g['relative_q'][str(t)]:+.2f}" for t in taus]]
               for g in calibration["by_mean_7_group"]]),
        "## Главный результат: цена страхового запаса\n",
        "Основной срез: полное наличие с 6 до 22, обе недели вместе. «Цена» — сколько единиц действительно "
        "свободного товара фонд недополучает на каждую единицу, сохранённую для продаж благодаря запасу "
        f"(R2 против R1). Интервал — бутстреп по парам ({any_cell['full']['pooled']['bootstrap']['replicates']} "
        "реплик).\n",
        table(PRICE_HEADER + ["95 % интервал"] + PRICE_TAIL, price_rows(config, cells, "full", "pooled", True)),
    ]
    dep = summary["dependence"]
    parts.append("### Зависит ли вывод от способа задать остаток\n")
    parts.append(f"По заранее записанному критерию: **{'да' if dep['depends'] else 'нет'}**.\n")
    parts.append(table(["k", "Правило", "Расхождение"],
                       [[c["multiplier"], rule_title(c["rule"]), ", ".join(c["reasons"]) or "—"] for c in dep["cells"]]))
    for slice_name, slice_title in SLICES.items():
        for mode, title in MODES.items():
            parts.append(f"## {slice_title}. {title}, обе недели\n")
            for k in config["stock_modes"]["multipliers"]:
                block = cells[f"{mode}|{k}"][slice_name]["pooled"]
                r0 = block["rules"]["R0"]
                parts.append(f"**Запас {k} × среднее.** Товаро-дней {r0['pair_days']}; свободно всего "
                             f"{amount(r0['spare'])}; дефицит и без передачи {amount(r0['shortage_anyway'])}.\n")
                parts.append(rules_table(block, main_rules))
    parts.append("## По неделям: цена запаса (полное наличие)\n")
    for week, title in WEEKS.items():
        parts.append(f"### Неделя {title}\n")
        parts.append(table(PRICE_HEADER + PRICE_TAIL, price_rows(config, cells, "full", week, False)))
    parts.append("## Все дни: цена запаса, обе недели\n")
    parts.append(table(PRICE_HEADER + PRICE_TAIL, price_rows(config, cells, "all_days", "pooled", False)))
    parts.append("## Диагностика шкалы: относительный и абсолютный запас (полное наличие, обе недели)\n")
    parts.append(f"Нижняя группа — товаро-дни с mean_7 < {calibration['low_sales_edge_mean_7']:.3f} (20-й процентиль "
                 "калибровки). Доля — переданное действительно свободное от всего свободного в группе.\n")
    diag = []
    for mode, title in MODES.items():
        for k in config["stock_modes"]["multipliers"]:
            levels = cells[f"{mode}|{k}"]["full"]["pooled"]["by_sales_level"]
            for tau in taus:
                line = [title, f"{k} ×", tau]
                for rule in (f"R2@{tau}", f"Abs@{tau}"):
                    line += [share(levels["low"][rule]["captured_share_of_spare"]),
                             share(levels["low"][rule]["day_share_with_transfer"]),
                             share(levels["rest"][rule]["captured_share_of_spare"])]
                diag.append(line)
    parts.append(table(["Остаток", "k", "τ", "Отн.: доля свободного, нижняя", "Отн.: дни с передачей, нижняя",
                        "Отн.: доля свободного, остальные", "Абс.: доля свободного, нижняя",
                        "Абс.: дни с передачей, нижняя", "Абс.: доля свободного, остальные"], diag))
    parts.append(
        "## Ограничения\n\n"
        "- Остатки, передачи и последствия смоделированы. Остаток задан как k × среднее продаж; реальный заказ магазина неизвестен.\n"
        "- Основной срез отбирается по наличию в сам прогнозируемый день — накануне это неизвестно; отбор нужен "
        "только для оценки. Дни полного наличия могут быть днями более низкого спроса.\n"
        "- Продажи — приближение спроса: не видно ушедших покупателей и замен. mean_7 и фиксированное среднее включают дни отсутствия товара.\n"
        "- Калибровка взята из прогнозов validation-модели (обучение до 21.05 с ранней остановкой), а проверка — "
        "у моделей, обученных до 18.06 и 25.06. Даты проверки знакомы по исходным парам; другое время не проверялось.\n"
        "- Один день, без переноса остатка, упаковок, минимальной партии, логистики и потребности получателя. "
        "Единицы нормализованы: перевод в упаковки, деньги или спасённую еду невозможен.\n"
        "- Цена ошибок для магазина и фонда не согласована; цена запаса показана для заранее заданных τ.\n"
    )
    return "\n".join(parts)


def run(config_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    revision = DATA / config["dataset"]["revision"]
    paths = {"train": revision / "train.parquet", "eval": revision / "eval" / "eval.parquet"}
    found = {k: sha256(p) for k, p in paths.items()}
    if found != {"train": config["dataset"]["train_sha256"], "eval": config["dataset"]["eval_sha256"]}:
        raise SystemExit(f"файлы данных отличаются от зафиксированной ревизии: {found}")
    calibration = calibrate(config)
    rows, reproduction, timings = forecasts(config, paths)
    summary = evaluate(config, rows, calibration)
    lock = json.loads((ROOT / config["check_pairs"]["lock"]).read_text(encoding="utf-8"))
    inputs = {"pairs_saved_at": lock["saved_at"], "pairs_sha256": lock["sha256"]}

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "calibration.json", calibration)
    write_json(out / "reproduction.json", reproduction)
    write_csv(out / "forecasts.csv", rows)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, calibration, reproduction, summary, inputs), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), ROOT / "experiments" / "transfer_h1" / "run.py",
                      ROOT / "experiments" / "freshretail_test" / "run.py", ROOT / "experiments" / "freshretail" / "data.py",
                      ROOT / "experiments" / "forecast_h1" / "model.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/transfer_margin/run.py",
        "dataset_sha256": found,
        "check_pairs": lock,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("catboost", "numpy", "pandas", "pyarrow")},
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    })
    names = sorted(f.name for f in out.iterdir() if f.name not in ("timings.csv", "checksums.sha256"))
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    total = time.perf_counter() - started
    write_csv(out / "timings.csv", [*timings, dict(step="whole_run", seconds=f"{total:.4f}")])
    print(f"прогнозов {len(rows)}; зависимость от остатка: {summary['dependence']['depends']}; "
          f"{total:.1f} с; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.resolve() == OUT.resolve() and (OUT / "summary.json").exists():
        raise SystemExit("результаты уже сохранены; для повтора укажите --out")
    run(HERE / "config.json", args.out)


if __name__ == "__main__":
    main()
