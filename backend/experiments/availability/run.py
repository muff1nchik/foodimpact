"""История наличия в прогнозе на завтра и в передаче излишка фонду: C2, C2+avail, MLP, MLP+avail.

    uv run python -I experiments/availability/select.py               # один раз, до расчёта
    uv run python -I experiments/availability/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/availability/verify.py

Модели обучаются на исходных 1000 парах; размер (деревья, эпохи) подбирается на раннем окне,
буфер и рабочие точки передачи — на validation тех же пар; проверка — 1000 новых пар в недели
19–25.06 и 26.06–02.07.2024 (уже знакомые на других парах: проверка переноса на новые пары).
Продажи и наличие реальные, остатки и передачи смоделированы. Протокол — config.json. Без --out
результаты пишутся в experiments/results/availability-pass1 и повторно не перезаписываются.
Все файлы, кроме timings.csv, детерминированы.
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
import math
import os
import platform
import time
from datetime import date, timedelta
from importlib.metadata import version

import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.neural_network import MLPRegressor

from experiments.forecast_h1.model import features as base_features
from experiments.forecast_h1.run import cpu_name
from experiments.freshretail.fetch import sha256
from experiments.freshretail_eval import check
from experiments.freshretail_test import run as pt
from experiments.report import number, table
from experiments.run import write_csv, write_json
from experiments.transfer_h1.run import outcome
from experiments.transfer_margin import run as tm

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "availability-pass1"
DATA = ROOT / "data" / "freshretailnet"
WEEKS = {"public_test_week": "19–25.06", "official_eval_week": "26.06–02.07"}
HOURS = 16  # окно 06:00–22:00: stock_hour6_22_cnt == сумма hours_stock_status[6:22]
WEEKDAY = 4  # индекс weekday в базовых признаках


# ---------- признаки ----------

def availability_features(cnt: dict, target: date) -> list[float]:
    """Только дни D−7 … D−1. cnt: день → часы отсутствия с 6 до 22 или None (неизвестно)."""
    week = [cnt.get(target - timedelta(days=i)) for i in range(7, 0, -1)]
    known = [v for v in week if v is not None]
    lag = week[-1]
    return [
        float(lag) if lag is not None else math.nan,
        sum(known) / (HOURS * len(known)) if known else math.nan,
        float(sum(v == 0 for v in known)),
    ]


def row(sales: dict, cnt: dict, target: date, with_availability: bool) -> list[float]:
    x = base_features(sales, target)  # читает только D−7 … D−1
    return x + availability_features(cnt, target) if with_availability else x


def build(sales: dict, stock: dict, pairs: list, targets: list[date], with_availability: bool):
    """Строки по парам (внешний цикл) и дням (внутренний) — тот же порядок, что у прежнего C2."""
    x, y, keys = [], [], []
    for pair in pairs:
        cnt = {d: (v[0] if v is not None else None) for d, v in stock[pair].items()}
        for target in targets:
            x.append(row(sales[pair], cnt, target, with_availability))
            y.append(sales[pair][target])
            keys.append((pair, target))
    return x, y, keys


# ---------- модели ----------

def catboost_fit(config: dict, x, y, seed: int, iterations: int | None = None, stop=None):
    params = config["catboost"]["params"] | {"random_seed": seed}
    if stop is None:
        params |= {"iterations": iterations, "use_best_model": False}
    else:
        params |= {"iterations": 1000, "early_stopping_rounds": 50, "use_best_model": True}
    model = CatBoostRegressor(**params, verbose=False, allow_writing_files=False)
    pool = Pool(x, y, cat_features=[WEEKDAY])
    model.fit(pool, eval_set=Pool(stop[0], stop[1], cat_features=[WEEKDAY]) if stop else None)
    if stop is None and model.tree_count_ != iterations:
        raise RuntimeError("число деревьев не совпало")
    return model


def catboost_predict(model, x) -> np.ndarray:
    return model.predict(Pool(x, cat_features=[WEEKDAY]))


class Encoder:
    """Пропуски — средним обучающих строк, затем стандартизация; weekday — 7 индикаторов."""

    def __init__(self, x):
        values = np.asarray(x, dtype=float)
        numeric = np.delete(values, WEEKDAY, axis=1)
        self.fill = np.nanmean(numeric, axis=0)
        filled = np.where(np.isnan(numeric), self.fill, numeric)
        std = filled.std(axis=0)
        self.mean, self.std = filled.mean(axis=0), np.where(std > 0, std, 1.0)

    def __call__(self, x) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        numeric = np.delete(values, WEEKDAY, axis=1)
        numeric = (np.where(np.isnan(numeric), self.fill, numeric) - self.mean) / self.std
        days = np.eye(7)[values[:, WEEKDAY].astype(int)]
        return np.hstack([numeric, days])


def mlp_new(config: dict, seed: int) -> MLPRegressor:
    spec = config["mlp"]
    return MLPRegressor(hidden_layer_sizes=tuple(spec["hidden_layers"]), activation=spec["activation"],
                        solver=spec["solver"], learning_rate_init=spec["learning_rate_init"], alpha=spec["alpha"],
                        batch_size=spec["batch_size"], shuffle=True, random_state=seed)


def mlp_tune(config: dict, x, y, stop_x, stop_y, seed: int) -> dict:
    encode = Encoder(x)
    train, stop, target = encode(x), encode(stop_x), np.asarray(stop_y)
    model, best, curve = mlp_new(config, seed), (math.inf, 0), []
    for epoch in range(1, 201):
        model.partial_fit(train, y)
        rmse = float(np.sqrt(np.mean((model.predict(stop) - target) ** 2)))
        curve.append(round(rmse, 6))
        if rmse < best[0]:
            best = (rmse, epoch)
        elif epoch - best[1] >= 10:
            break
    return {"epochs": best[1], "best_rmse": best[0], "epochs_run": len(curve), "curve": curve}


def mlp_fit(config: dict, x, y, seed: int, epochs: int):
    encode = Encoder(x)
    train = encode(x)
    model = mlp_new(config, seed)
    for _ in range(epochs):
        model.partial_fit(train, y)
    return model, encode


def publish(value: float) -> float:
    return round(max(float(value), 0.0), 6)


# ---------- данные ----------

def read_pairs(path: Path) -> list[tuple[int, int]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)]


def pairs_of(config: dict) -> tuple[list, list, dict]:
    spec = config["training_pairs"]
    if sha256(ROOT / spec["file"]) != spec["sha256"]:
        raise SystemExit("обучающие пары изменены")
    training = read_pairs(ROOT / spec["file"])
    held = config["heldout_pairs"]
    lock = json.loads((ROOT / held["lock"]).read_text(encoding="utf-8"))
    if sha256(ROOT / held["file"]) != lock["sha256"] or lock["config_sha256"] != sha256(HERE / "config.json"):
        raise SystemExit("отложенные пары или протокол изменены после выбора пар")
    heldout = read_pairs(ROOT / held["file"])
    for other in held["disjoint_from"]:
        if set(read_pairs(ROOT / other)) & set(heldout):
            raise SystemExit(f"отложенные пары пересекаются с {other}")
    if len(training) != 1000 or len(heldout) != 1000:
        raise SystemExit("не то число пар")
    return training, heldout, lock


def days(first: str, last: str) -> list[date]:
    return pt.days(first, last)


def missing_counts(stock: dict) -> int:
    return sum(v is None or v[0] is None for history in stock.values() for v in history.values())


# ---------- обучение и прогноз ----------

def variant_flags(config: dict, name: str) -> tuple[str, bool]:
    spec = config["variants"][name]
    return spec["model"], spec["features"] == "base+availability"


def tune(config: dict, sales: dict, stock: dict, pairs: list, timings: list) -> dict:
    w = config["windows"]["tuning"]
    fit_days, stop_days = days(*w["fit_targets"]), days(*w["early_stopping_targets"])
    seed, result = config["seeds"]["main"], {}
    for name in config["variants_order"]:
        kind, avail = variant_flags(config, name)
        x, y, _ = build(sales, stock, pairs, fit_days, avail)
        sx, sy, _ = build(sales, stock, pairs, stop_days, avail)
        started = time.perf_counter()
        if kind == "catboost":
            model = catboost_fit(config, x, y, seed, stop=(sx, sy))
            evals = model.get_evals_result()["validation"]["RMSE"]
            result[name] = {"trees": model.tree_count_, "iterations_run": len(evals),
                            "best_rmse": min(evals), "rows": len(y), "stop_rows": len(sy)}
        else:
            result[name] = mlp_tune(config, x, y, sx, sy, seed) | {"rows": len(y), "stop_rows": len(sy)}
        # Время — только в timings.csv: в файлах с контрольными суммами его быть не должно.
        timings.append(dict(step=f"tune:{name}", seconds=f"{time.perf_counter() - started:.4f}"))
    return result


def fit_predict(config: dict, name: str, size: dict, seed: int, sales, stock, train_pairs, fit_days,
                target_sales, target_stock, target_pairs, targets):
    kind, avail = variant_flags(config, name)
    x, y, _ = build(sales, stock, train_pairs, fit_days, avail)
    tx, _, keys = build(target_sales, target_stock, target_pairs, targets, avail)
    if kind == "catboost":
        model = catboost_fit(config, x, y, seed, iterations=size["trees"])
        raw = catboost_predict(model, tx)
    else:
        model, encode = mlp_fit(config, x, y, seed, size["epochs"])
        raw = model.predict(encode(tx))
    return {k: publish(v) for k, v in zip(keys, raw)}, model


def columns(config: dict) -> list[str]:
    names = config["variants_order"]
    return names + [f"{n}@{s}" for s in config["seeds"]["spread"] for n in names]


def forecast_window(config, sizes, sales, stock, train_pairs, fit_days, target_sales, target_stock, target_pairs,
                    targets, timings, label) -> dict:
    result = {}
    for seed in [config["seeds"]["main"], *config["seeds"]["spread"]]:
        for name in config["variants_order"]:
            started = time.perf_counter()
            column = name if seed == config["seeds"]["main"] else f"{name}@{seed}"
            result[column], _ = fit_predict(config, name, sizes[name], seed, sales, stock, train_pairs, fit_days,
                                            target_sales, target_stock, target_pairs, targets)
            timings.append(dict(step=f"{label}:{column}", seconds=f"{time.perf_counter() - started:.4f}"))
    return result


def frame(config, forecasts: dict, sales: dict, stock: dict, pairs: list, targets: list[date], fixed: list[date],
          week: str) -> list[dict]:
    rows = []
    for pair in pairs:
        cnt = {d: v[0] for d, v in stock[pair].items()}
        mean_fixed = math.fsum(sales[pair][d] for d in fixed) / len(fixed)
        for target in targets:
            x = base_features(sales[pair], target) + availability_features(cnt, target)
            rows.append(dict(
                week=week, store_id=pair[0], product_id=pair[1], as_of=(target - timedelta(days=1)).isoformat(),
                date=target.isoformat(), actual=round(sales[pair][target], 6),
                **{c: forecasts[c][(pair, target)] for c in columns(config)},
                lag_1=round(x[0], 6), lag_7=round(x[1], 6), mean_7=round(x[2], 9), zero_rate_7=round(x[3], 6),
                weekday=x[4], oos_hours_lag_1=x[5], oos_share_7=round(x[6], 6), full_days_7=x[7],
                mean_fixed=round(mean_fixed, 9),
                # Наличие дня D — только для оценки:
                stock_hour6_22_cnt=stock[pair][target][0], out_of_stock_hours_24=stock[pair][target][1],
            ))
    return rows


def forecasts(config: dict, paths: dict):
    training, heldout, lock = pairs_of(config)
    eval_config = tm.week_config(config, "official_eval_week")
    coverage = check.coverage(paths["train"], paths["eval"], heldout, eval_config)
    if coverage["problems"]:
        raise SystemExit("ОСТАНОВКА до расчёта: " + "; ".join(coverage["problems"]))
    timings: list[dict] = []
    sales, stock = tm.load_week(paths, training, eval_config, "official_eval_week")
    missing = {"training_pairs": missing_counts(stock)}
    sizes = tune(config, sales, stock, training, timings)
    if sizes["C2"]["trees"] != 303:
        raise SystemExit(f"ОСТАНОВКА: подбор C2 дал {sizes['C2']['trees']} деревьев, ожидалось 303")

    # C2 обязан воспроизвести сохранённые прогнозы исходных пар обеих недель.
    reproduction, seed = {}, config["seeds"]["main"]
    for week, spec in config["windows"]["test"].items():
        if week == "pairs":
            continue
        targets = days(*spec["targets"])
        got, _ = fit_predict(config, "C2", sizes["C2"], seed, sales, stock, training, days(*spec["fit_targets"]),
                             sales, stock, training, targets)
        reproduction[week] = tm.reproduce(config, week, [
            dict(store_id=p[0], product_id=p[1], date=d.isoformat(), C2=v) for (p, d), v in got.items()])

    v = config["windows"]["validation"]
    v_targets = days(*v["targets"])
    v_fixed = days("2024-05-08", "2024-06-04")
    val = forecast_window(config, sizes, sales, stock, training, days(*v["fit_targets"]), sales, stock, training,
                          v_targets, timings, "validation")
    validation = frame(config, val, sales, stock, training, v_targets, v_fixed, "validation")

    # Продажи отложенных пар читаются только после подбора, validation и воспроизведения C2.
    h_sales, h_stock = tm.load_week(paths, heldout, eval_config, "official_eval_week")
    missing["heldout_pairs"] = missing_counts(h_stock)
    test, t_fixed = [], days("2024-05-22", "2024-06-18")
    for week in WEEKS:
        spec = config["windows"]["test"][week]
        targets = days(*spec["targets"])
        got = forecast_window(config, sizes, sales, stock, training, days(*spec["fit_targets"]), h_sales, h_stock,
                              heldout, targets, timings, week)
        test += frame(config, got, h_sales, h_stock, heldout, targets, t_fixed, week)
    return {"validation": validation, "test": test, "sizes": sizes, "reproduction": reproduction,
            "coverage": coverage, "missing": missing, "timings": timings, "lock": lock}


# ---------- точность ----------

def metrics(rows: list[dict], m: str) -> dict:
    n = len(rows)
    absolute = math.fsum(abs(r[m] - r["actual"]) for r in rows)
    actual = math.fsum(r["actual"] for r in rows)
    return {
        "predictions": n, "mae": absolute / n, "wape": absolute / actual if actual else None,
        "bias": math.fsum(r[m] - r["actual"] for r in rows) / n,
        "under_share": sum(r[m] < r["actual"] for r in rows) / n,
        "mean_underforecast": math.fsum(max(r["actual"] - r[m], 0.0) for r in rows) / n,
    }


def by_pair(rows: list[dict]) -> dict:
    found: dict = {}
    for r in rows:
        found.setdefault((r["store_id"], r["product_id"]), []).append(r)
    return found


def bootstrap_rows(groups: list[list[dict]], statistic, spec: dict) -> dict:
    """statistic(выбранные группы с повторами) -> число; перевыборка пар."""
    rng = np.random.default_rng(spec["seed"])
    index = rng.integers(0, len(groups), size=(spec["replicates"], len(groups)))
    values = np.array([statistic(i) for i in index])
    low, high = np.percentile(values, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "replicates": spec["replicates"]}


def mae_compare(rows: list[dict], a: str, b: str, spec: dict) -> dict:
    groups = list(by_pair(rows).values())
    sums = np.array([[math.fsum(abs(r[m] - r["actual"]) for r in g) for m in (a, b)] for g in groups])
    sizes = np.array([len(g) for g in groups])
    ci = bootstrap_rows(groups, lambda i: (sums[i, 0].sum() - sums[i, 1].sum()) / sizes[i].sum(), spec)
    ma, mb = metrics(rows, a)["mae"], metrics(rows, b)["mae"]
    weeks = {w: [r for r in rows if r["week"] == w] for w in WEEKS}
    return {"mae_difference": ma - mb, "relative_percent": 100 * (ma - mb) / mb, "ci95": ci,
            "weeks_better": sum(metrics(g, a)["mae"] < metrics(g, b)["mae"] for g in weeks.values()),
            "by_week": {w: metrics(g, a)["mae"] - metrics(g, b)["mae"] for w, g in weeks.items()}}


def accuracy(config: dict, rows: list[dict]) -> dict:
    names, spec = config["variants_order"], config["metrics"]["bootstrap"]
    seeds = config["seeds"]["spread"]
    full = [r for r in rows if r["stock_hour6_22_cnt"] == 0]
    result = {
        "overall": {m: metrics(rows, m) for m in names},
        "by_week": {w: {m: metrics([r for r in rows if r["week"] == w], m) for m in names} for w in WEEKS},
        "full": {m: metrics(full, m) for m in names},
        "absent": {m: metrics([r for r in rows if r["stock_hour6_22_cnt"] > 0], m) for m in names},
        "seeds": {m: {str(config["seeds"]["main"]): metrics(rows, m)["mae"],
                      **{str(s): metrics(rows, f"{m}@{s}")["mae"] for s in seeds}} for m in names},
    }
    pairs = {"C2+avail_vs_C2": ("C2+avail", "C2"), "MLP+avail_vs_MLP": ("MLP+avail", "MLP"),
             "MLP_vs_C2": ("MLP", "C2"), "MLP+avail_vs_C2+avail": ("MLP+avail", "C2+avail")}
    result["comparisons"] = {}
    for key, (a, b) in pairs.items():
        c = mae_compare(rows, a, b, spec)
        c["seed_differences"] = {str(config["seeds"]["main"]): c["mae_difference"],
                                 **{str(s): metrics(rows, f"{a}@{s}")["mae"] - metrics(rows, f"{b}@{s}")["mae"] for s in seeds}}
        c["criterion"] = (c["mae_difference"] < 0 and c["ci95"]["high"] < 0 and c["weeks_better"] == len(WEEKS)
                          and all(d < 0 for d in c["seed_differences"].values()))
        result["comparisons"][key] = c
    ranked = sorted(names, key=lambda m: result["overall"][m]["mae"])
    lead = mae_compare(rows, ranked[0], ranked[1], spec)
    result["leader"] = {"variant": ranked[0], "runner_up": ranked[1], "versus_runner_up": lead,
                        "stable": lead["ci95"]["high"] < 0 and lead["weeks_better"] == len(WEEKS)}
    return result


# ---------- передача ----------

def stock_of(r: dict, mode: str, k: float) -> float:
    return tm.stock_level(r, mode, k)


def vector_outcomes(stock: np.ndarray, forecast: np.ndarray, actual: np.ndarray, q: float) -> dict:
    """Те же формулы, что transfer_margin.transfer/margin и transfer_h1.outcome, для массивов."""
    reserve = max(q, 0.0) * forecast
    transfer = np.maximum(stock - forecast - reserve, 0.0)
    needed = np.minimum(actual, stock) - np.minimum(actual, stock - transfer)
    return {"transfer": transfer, "needed_for_sales": needed, "transferred_spare": transfer - needed,
            "spare": np.maximum(stock - actual, 0.0)}


def share(out: dict) -> float | None:
    spare = out["spare"].sum()
    return float(out["transferred_spare"].sum() / spare) if spare > 1e-6 else None


def quantiles(rows: list[dict], column: str, grid: list[float]) -> dict:
    errors = [(r["actual"] - r[column]) / r[column] for r in rows if r["stock_hour6_22_cnt"] == 0 and r[column] > 1e-6]
    return {f"{t:.2f}": tm.quantile(errors, t) for t in grid}


def tau_grid() -> list[float]:
    return [round(0.50 + 0.01 * i, 2) for i in range(50)]


def scenarios(config: dict) -> list[tuple[str, float]]:
    spec = config["simulation"]["stock_scenarios"]
    return [(mode, k) for mode in ("rolling_7d", "fixed_period") for k in spec["multipliers"]]


def scenario_key(mode: str, k: float) -> str:
    return f"{mode}×{k:g}"


def arrays(rows: list[dict], column: str, mode: str, k: float):
    return (np.array([stock_of(r, mode, k) for r in rows]), np.array([r[column] for r in rows]),
            np.array([r["actual"] for r in rows]))


def operating_points(config: dict, validation: list[dict]) -> dict:
    """Калибровка буфера и выбор τ на validation, основной срез; отложенные пары не участвуют."""
    full = [r for r in validation if r["stock_hour6_22_cnt"] == 0]
    grid = tau_grid()
    q = {c: quantiles(validation, c, grid) for c in columns(config)}
    result = {"quantiles": q, "points": {}}
    for mode, k in scenarios(config):
        key = scenario_key(mode, k)
        s, f, a = arrays(full, "C2", mode, k)
        target = share(vector_outcomes(s, f, a, q["C2"]["0.70"]))
        points = {}
        for c in columns(config):
            s, f, a = arrays(full, c, mode, k)
            shares = {t: share(vector_outcomes(s, f, a, q[c][f"{t:.2f}"])) for t in grid}
            r1 = share(vector_outcomes(s, f, a, -1.0))  # q < 0 → без буфера
            if target is None or any(v is None for v in shares.values()):
                points[c] = {"tau": None, "validation_share": None, "r1_validation_share": r1}
                continue
            tau = min(grid, key=lambda t: (abs(shares[t] - target), t))
            points[c] = {"tau": tau, "q": q[c][f"{tau:.2f}"], "validation_share": shares[tau], "r1_validation_share": r1}
        result["points"][key] = {"target_share": target, "variants": points}
    return result


def totals(rows: list[dict], column: str, mode: str, k: float, q: float) -> dict:
    """Скалярные формулы transfer_margin/transfer_h1 по строкам — для отчёта на отложенных парах."""
    sums = dict.fromkeys(("transfer", "needed_for_sales", "transferred_spare", "spare"), 0.0)
    transfer_days = 0
    for r in rows:
        stock = stock_of(r, mode, k)
        proposed = tm.transfer(stock, r[column], tm.margin(r[column], q, "relative"))
        o = outcome(stock, proposed, r["actual"])
        for key in sums:
            sums[key] += o[key]
        transfer_days += proposed > 1e-6
    spare = sums["spare"]
    return sums | {"pair_days": len(rows), "transfer_day_share": transfer_days / len(rows) if rows else None,
                   "captured_share": sums["transferred_spare"] / spare if spare > 1e-6 else None}


def transfer_compare(rows: list[dict], a: tuple, b: tuple, mode: str, k: float, spec: dict) -> dict:
    """a, b = (колонка, q). Разница ΣL и доли переданного излишка, бутстреп по парам."""
    groups = list(by_pair(rows).values())
    stats = []
    for g in groups:
        line = []
        for column, q in (a, b):
            s, f, act = arrays(g, column, mode, k)
            o = vector_outcomes(s, f, act, q)
            line += [o["needed_for_sales"].sum(), o["transferred_spare"].sum()]
        line.append(np.maximum(s - act, 0.0).sum())
        stats.append(line)
    stats = np.array(stats)
    point = stats.sum(axis=0)

    def shares(t):
        return t[1] / t[4] - t[3] / t[4]

    needed_ci = bootstrap_rows(groups, lambda i: stats[i, 0].sum() - stats[i, 2].sum(), spec)
    share_ci = bootstrap_rows(groups, lambda i: shares(stats[i].sum(axis=0)), spec)
    d_needed, d_spare = point[0] - point[2], point[1] - point[3]
    return {
        "needed_difference": float(d_needed), "needed_relative_percent": float(100 * d_needed / point[2]) if point[2] else None,
        "needed_ci95": needed_ci, "share_difference_pp": float(100 * shares(point)),
        "share_ci95_pp": {k_: 100 * v for k_, v in share_ci.items() if k_ != "replicates"},
        "spare_difference": float(d_spare),
        "spare_per_unit_needed_reduced": float(-d_spare / -d_needed) if d_needed < -1e-6 else None,
    }


def transfer_results(config: dict, test: list[dict], calibration: dict) -> dict:
    spec, sim = config["metrics"]["bootstrap"], config["simulation"]
    slices = {"full": [r for r in test if r["stock_hour6_22_cnt"] == 0],
              "absent": [r for r in test if r["stock_hour6_22_cnt"] > 0]}
    names = config["variants_order"]
    result = {}
    for mode, k in scenarios(config):
        key = scenario_key(mode, k)
        points = calibration["points"][key]["variants"]
        cell = {"tables": {}, "comparisons": {}, "seeds": {}}
        for slice_name, chosen in slices.items():
            for week in ("both", *WEEKS):
                part = chosen if week == "both" else [r for r in chosen if r["week"] == week]
                for c in names:
                    cell["tables"][f"{slice_name}|{week}|{c}|R1"] = totals(part, c, mode, k, -1.0)
                    if points[c]["tau"] is not None:
                        cell["tables"][f"{slice_name}|{week}|{c}|R2"] = totals(part, c, mode, k, points[c]["q"])
        if all(points[c]["tau"] is not None for c in names):
            full = slices["full"]
            for label, (a, b) in {"C2+avail_vs_C2": ("C2+avail", "C2"), "MLP+avail_vs_MLP": ("MLP+avail", "MLP"),
                                  "MLP_vs_C2": ("MLP", "C2"), "MLP+avail_vs_C2+avail": ("MLP+avail", "C2+avail"),
                                  "C2+avail_vs_MLP": ("C2+avail", "MLP"), "MLP+avail_vs_C2": ("MLP+avail", "C2")}.items():
                c = transfer_compare(full, (a, points[a]["q"]), (b, points[b]["q"]), mode, k, spec)
                c["comparable"] = abs(c["share_difference_pp"]) <= 2.0
                c["risk_reduced"] = c["comparable"] and c["needed_ci95"]["high"] < 0
                cell["comparisons"][label] = c
            for s in config["seeds"]["spread"]:
                cell["seeds"][str(s)] = {}
                for a, b in (("C2+avail", "C2"), ("MLP+avail", "MLP")):
                    ta = totals(full, f"{a}@{s}", mode, k, points[f"{a}@{s}"]["q"])
                    tb = totals(full, f"{b}@{s}", mode, k, points[f"{b}@{s}"]["q"])
                    cell["seeds"][str(s)][f"{a}_vs_{b}"] = {
                        "needed_difference": ta["needed_for_sales"] - tb["needed_for_sales"],
                        "share_difference_pp": 100 * (ta["captured_share"] - tb["captured_share"])}
        result[key] = cell
    return result


def transfer_verdicts(config: dict, sim: dict) -> dict:
    main, alt = "rolling_7d×1.5", "fixed_period×1"
    out = {}
    for label in ("C2+avail_vs_C2", "MLP+avail_vs_MLP"):
        m, a = sim[main]["comparisons"].get(label), sim[alt]["comparisons"].get(label)

        def category(c):
            if c is None:
                return "нет рабочих точек"
            if not c["comparable"]:
                return "доли разошлись"
            return "риск снижен" if c["risk_reduced"] else "снижение не доказано"

        out[label] = {"main": category(m), "alternative": category(a),
                      # bool(): при равных категориях итог — numpy.bool_ из np.sign, его не пишет json.
                      "changes": bool(category(m) != category(a)
                                      or (m is not None and a is not None
                                          and np.sign(m["needed_difference"]) != np.sign(a["needed_difference"])))}
    comps = sim[main]["comparisons"]
    table_ = {c: sim[main]["tables"][f"full|both|{c}|R2"]["needed_for_sales"] for c in config["variants_order"]}
    leader = min(table_, key=table_.get)
    stable = True
    for other in config["variants_order"]:
        if other == leader:
            continue
        key = next((k for k in comps if k in (f"{leader}_vs_{other}", f"{other}_vs_{leader}")), None)
        c = comps[key]
        # Ключ «a_vs_b» хранит разницу a − b; лидер лучше, если его ΣL ниже с интервалом по ту же сторону от 0.
        high = c["needed_ci95"]["high"] if key == f"{leader}_vs_{other}" else -c["needed_ci95"]["low"]
        stable &= c["comparable"] and high < 0
    out["transfer_leader"] = {"variant": leader, "needed": table_, "stable": bool(stable)}
    return out


# ---------- отчёт ----------

def f4(v):
    return "н/д" if v is None else f"{v:.4f}"


def pct(v):
    return "н/д" if v is None else f"{100 * v:.1f} %"


def render(config: dict, res: dict, acc: dict, calibration: dict, sim: dict, verdicts: dict, inputs: dict) -> str:
    names = config["variants_order"]
    lead = acc["leader"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"**{config['result_label'].capitalize()}.** Продажи и наличие реальные: FreshRetailNet-50K (Dingdong-Inc, "
        f"CC BY 4.0, ревизия `{config['dataset']['revision'][:12]}…`), продажи нормализованы авторами. "
        "**Остатки и передачи смоделированы.**\n",
        f"Протокол зафиксирован {config['protocol_fixed_at']} (sha256 `{inputs['config_sha256'][:8]}…`), отложенные пары "
        f"(ранги 3001–4000) сохранены {inputs['saved_at']} (sha256 `{inputs['pairs_sha256'][:8]}…`) до чтения их продаж. "
        "Обучение — на исходных 1000 парах; размер моделей — на раннем окне, буфер и рабочие точки — на validation тех же пар.\n",
        "## Ответы\n",
    ]
    comp = acc["comparisons"]

    def yes(v):
        return "да" if v else "нет"

    parts.append(table(["Вопрос", "Ответ", "Разница MAE", "95 % интервал", "Недели", "Разница по трём seed"],
        [[q, yes(comp[k]["criterion"]), f"{comp[k]['mae_difference']:+.4f} ({comp[k]['relative_percent']:+.2f} %)",
          f"{comp[k]['ci95']['low']:+.4f} … {comp[k]['ci95']['high']:+.4f}", f"{comp[k]['weeks_better']} из 2",
          " / ".join(f"{v:+.4f}" for v in comp[k]["seed_differences"].values())]
         for q, k in [("Наличие помогло C2", "C2+avail_vs_C2"), ("Наличие помогло MLP", "MLP+avail_vs_MLP"),
                      ("MLP обошла C2 (текущие признаки)", "MLP_vs_C2"),
                      ("MLP обошла C2 (с наличием)", "MLP+avail_vs_C2+avail")]]))
    tv = verdicts["transfer_leader"]
    parts.append(
        f"Лидер по MAE: **{lead['variant']}** ({'устойчиво' if lead['stable'] else 'неустойчиво'}: против "
        f"{lead['runner_up']} {lead['versus_runner_up']['mae_difference']:+.4f}, интервал "
        f"{lead['versus_runner_up']['ci95']['low']:+.4f} … {lead['versus_runner_up']['ci95']['high']:+.4f}, недель лучше "
        f"{lead['versus_runner_up']['weeks_better']} из 2). Меньше всего нужного магазину товара в рабочих точках основного "
        f"сценария передаёт **{tv['variant']}** ({'устойчиво' if tv['stable'] else 'преимущество неустойчиво'}).\n")
    parts.append(table(["Передача: наличие снижает риск?", "Основной сценарий (скользящий × 1,5)",
                        "Другой сценарий (фиксированный × 1)", "Вывод меняется"],
                       [[k.replace("_vs_", " против "), v["main"], v["alternative"], yes(v["changes"])]
                        for k, v in verdicts.items() if k != "transfer_leader"]))

    header = ["Вариант", "MAE", "WAPE", "Смещение", "Ниже факта", "Средний недопрогноз", "Прогнозов"]

    def mrows(block):
        return [[m, f4(b["mae"]), f"{b['wape']:.3f}", f"{b['bias']:+.4f}", f"{b['under_share']:.1%}",
                 f4(b["mean_underforecast"]), b["predictions"]] for m, b in block.items()]

    parts += ["## Точность: 1000 отложенных пар × 14 дней, основной seed\n",
              "Смещение = прогноз − факт; средний недопрогноз = среднее max(факт − прогноз, 0).\n",
              table(header, mrows(acc["overall"])),
              "### Полное наличие с 6 до 22 в день D\n", table(header, mrows(acc["full"])),
              "### Хотя бы час отсутствия в день D\n", table(header, mrows(acc["absent"]))]
    for w, t in WEEKS.items():
        parts += [f"### Неделя {t}\n", table(header, mrows(acc["by_week"][w]))]
    parts += ["### Разница MAE (бутстреп по парам) и разброс по seed\n",
              table(["Сравнение", "Разница", "95 % интервал", "19–25.06", "26.06–02.07"],
                    [[k.replace("_vs_", " − "), f"{c['mae_difference']:+.4f}",
                      f"{c['ci95']['low']:+.4f} … {c['ci95']['high']:+.4f}",
                      *[f"{c['by_week'][w]:+.4f}" for w in WEEKS]] for k, c in comp.items()]),
              table(["Вариант", *[f"MAE, seed {s}" for s in acc["seeds"]["C2"]]],
                    [[m, *[f4(v) for v in acc["seeds"][m].values()]] for m in names]),
              f"Размер моделей с раннего окна: C2 {res['sizes']['C2']['trees']} деревьев, C2+avail "
              f"{res['sizes']['C2+avail']['trees']}, MLP {res['sizes']['MLP']['epochs']} эпох, MLP+avail "
              f"{res['sizes']['MLP+avail']['epochs']}. C2 воспроизвёл сохранённые прогнозы исходных пар: расхождение "
              f"{max(r['max_abs_difference'] for r in res['reproduction'].values()):.1e}. Пропусков наличия: "
              f"{res['missing']}.\n"]

    main = "rolling_7d×1.5"
    pts = calibration["points"][main]
    parts += [
        "## Передача фонду: основной сценарий — остаток 1,5 × среднее продаж за 7 дней\n",
        f"Рабочие точки выбраны на validation: целевая доля переданного излишка {pct(pts['target_share'])} (C2, τ = 0,70). "
        "Ниже — отложенные пары, полное наличие, обе недели. ΣT — предложено, ΣL — понадобилось бы магазину, "
        "Σ(T − L) — действительно свободное у фонда, доля — от доступного излишка Σ max(S − A, 0).\n",
    ]

    def trow(cell, slice_name, week, c, rule):
        t = cell["tables"].get(f"{slice_name}|{week}|{c}|{rule}")
        if t is None:
            return [c, rule, "н/д", "", "", "", "", ""]
        tau = pts["variants"][c]["tau"] if rule == "R2" else None
        return [c, "без буфера" if rule == "R1" else f"буфер τ = {tau:.2f}", number(t["transfer"], 1),
                number(t["needed_for_sales"], 1), number(t["transferred_spare"], 1), pct(t["captured_share"]),
                pct(pts["variants"][c]["validation_share"]) if rule == "R2" else pct(pts["variants"][c]["r1_validation_share"]),
                pct(t["transfer_day_share"])]

    th = ["Вариант", "Правило", "ΣT", "ΣL", "Σ(T − L)", "Доля излишка", "Доля на validation", "Дней с передачей"]
    cell = sim[main]
    parts.append(table(th, [trow(cell, "full", "both", c, r) for r in ("R1", "R2") for c in names]))
    parts.append(table(["Сравнение в рабочих точках", "Разница ΣL", "95 % интервал ΣL", "Разница доли, п.п.",
                        "95 % интервал доли", "Доли сопоставимы", "Фонд теряет свободного на 1 ед. снижения L (минус — получает больше)"],
                       [[k.replace("_vs_", " − "), f"{c['needed_difference']:+.1f} ({c['needed_relative_percent']:+.1f} %)",
                         f"{c['needed_ci95']['low']:+.1f} … {c['needed_ci95']['high']:+.1f}",
                         f"{c['share_difference_pp']:+.2f}",
                         f"{c['share_ci95_pp']['low']:+.2f} … {c['share_ci95_pp']['high']:+.2f}", yes(c["comparable"]),
                         number(c["spare_per_unit_needed_reduced"], 2)] for k, c in cell["comparisons"].items()]))
    parts.append(table(["Seed", "C2+avail − C2: ΣL / доля, п.п.", "MLP+avail − MLP: ΣL / доля, п.п."],
                       [[s, *[f"{v['needed_difference']:+.1f} / {v['share_difference_pp']:+.2f}" for v in d.values()]]
                        for s, d in cell["seeds"].items()]))
    for w, t in WEEKS.items():
        parts += [f"### Неделя {t}, полное наличие\n", table(th, [trow(cell, "full", w, c, "R2") for c in names])]
    parts += ["### Дни с отсутствием товара (продажи могут занижать спрос)\n",
              table(th, [trow(cell, "absent", "both", c, r) for r in ("R1", "R2") for c in names])]

    rows = []
    for mode, k in scenarios(config):
        key = scenario_key(mode, k)
        c = sim[key]["comparisons"]
        target = calibration["points"][key]["target_share"]
        if not c:
            rows.append([key, pct(target), "нет рабочих точек", ""])
            continue
        rows.append([key, pct(target)] + [
            f"{c[l]['needed_difference']:+.1f} [{c[l]['needed_ci95']['low']:+.1f} … {c[l]['needed_ci95']['high']:+.1f}], "
            f"доля {c[l]['share_difference_pp']:+.2f} п.п." for l in ("C2+avail_vs_C2", "MLP+avail_vs_MLP")])
    parts += ["## Другие сценарии остатков (полное наличие, рабочие точки своего сценария)\n",
              table(["Сценарий", "Целевая доля", "C2+avail − C2: ΣL", "MLP+avail − MLP: ΣL"], rows)]
    parts.append(
        "## Ограничения\n\n"
        "- Недели 19.06–02.07 уже использовались на других парах: это перенос на новые пары, не на новое время; две недели.\n"
        "- Остатки, передачи и буфер смоделированы; спрос не восстанавливался — продажи в часы отсутствия занижены.\n"
        "- Рабочие точки подобраны по доле на validation; на проверке доли могут разойтись — это показано явно.\n"
        "- Архитектура MLP и параметры CatBoost не перебирались; подбирались только число деревьев и эпох.\n"
        "- Демо и его база не менялись.\n")
    return "\n".join(parts)


def run(config_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = {"train": DATA / config["dataset"]["revision"] / "train.parquet",
             "eval": DATA / config["dataset"]["revision"] / "eval" / "eval.parquet"}
    for key, path in paths.items():
        if sha256(path) != config["dataset"][f"{key}_sha256"]:
            raise SystemExit(f"{path} отличается от зафиксированной ревизии")
    res = forecasts(config, paths)
    acc = accuracy(config, res["test"])
    calibration = operating_points(config, res["validation"])
    sim = transfer_results(config, res["test"], calibration)
    verdicts = transfer_verdicts(config, sim)
    inputs = {"config_sha256": res["lock"]["config_sha256"], "saved_at": res["lock"]["saved_at"],
              "pairs_sha256": res["lock"]["sha256"]}

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "coverage.json", res["coverage"])
    write_json(out / "tuning.json", {"sizes": res["sizes"], "missing_availability_values": res["missing"]})
    write_json(out / "reproduction.json", res["reproduction"])
    write_csv(out / "validation_predictions.csv", res["validation"])
    write_csv(out / "predictions.csv", res["test"])
    write_json(out / "calibration.json", calibration)
    write_json(out / "simulation.json", sim)
    write_json(out / "summary.json", {"label": config["result_label"], "accuracy": acc, "transfer": verdicts})
    (out / "report.md").write_text(render(config, res, acc, calibration, sim, verdicts, inputs), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), ROOT / "experiments" / "forecast_h1" / "model.py",
                      ROOT / "experiments" / "transfer_margin" / "run.py", ROOT / "experiments" / "transfer_h1" / "run.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/availability/run.py",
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
    write_csv(out / "timings.csv", res["timings"] + [dict(step="whole_run", seconds=f"{total:.4f}")])
    print(f"готово за {total:.0f} с; лидер MAE {acc['leader']}; передача {verdicts}; {out}")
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
