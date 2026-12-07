"""Прогноз продаж на завтра: FourWeekMean, Ridge, CatBoost C2 и Ridge + CatBoost на остатках.

    uv run python -I experiments/forecast_hybrid/select.py               # один раз, до расчёта
    uv run python -I experiments/forecast_hybrid/run.py --out КАТАЛОГ    # повтор для сверки
    uv run python -I experiments/forecast_hybrid/verify.py

Все модели обучаются на исходных 1000 парах и прогнозируют 1000 отложенных пар в недели
19–25.06 и 26.06–02.07.2024. Эти недели уже использовались на других парах, поэтому результат —
проверка переноса на новые пары. Гибрид: Ridge даёт основной прогноз, CatBoost — поправку
«факт − Ridge», обученную на прогнозах Ridge из последовательных временных окон (Ridge каждого
окна видит только более ранние даты). Протокол — config.json. Без --out результаты пишутся в
experiments/results/forecast-hybrid-pass1 и повторно не перезаписываются. Все файлы, кроме
timings.csv, детерминированы.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import time
from datetime import date, timedelta
from importlib.metadata import version

import numpy as np
from catboost import CatBoostRegressor, Pool

from experiments.forecast_h1.model import FEATURES, features, rows as feature_rows
from experiments.forecast_h1.run import cpu_name
from experiments.freshretail.fetch import sha256
from experiments.freshretail_eval import check
from experiments.freshretail_test import run as pt
from experiments.report import number, table
from experiments.run import write_csv, write_json
from experiments.transfer_margin import run as tm

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "results" / "forecast-hybrid-pass1"
DATA = ROOT / "data" / "freshretailnet"
WEEKS = {"public_test_week": "19–25.06", "official_eval_week": "26.06–02.07"}
NUMERIC = 4  # lag_1, lag_7, mean_7, zero_rate_7; пятый признак — weekday


# ---------- формулы ----------

def design(x: list[list], stats: dict | None = None) -> tuple[np.ndarray, dict]:
    """Стандартизованные числовые признаки и 6 индикаторов дня недели (понедельник — базовый)."""
    values = np.asarray(x, dtype=float)
    numeric, weekday = values[:, :NUMERIC], values[:, NUMERIC].astype(int)
    if stats is None:
        std = numeric.std(axis=0)
        stats = {"mean": numeric.mean(axis=0).tolist(), "std": np.where(std > 0, std, 1.0).tolist()}
    scaled = (numeric - np.asarray(stats["mean"])) / np.asarray(stats["std"])
    days = np.zeros((len(values), 6))
    for k in range(1, 7):
        days[:, k - 1] = weekday == k
    return np.hstack([scaled, days]), stats


def fit_ridge(x: list[list], y: list[float], alpha: float) -> dict:
    """Точное решение гребневой регрессии; свободный член не штрафуется (центрирование)."""
    matrix, stats = design(x)
    target = np.asarray(y, dtype=float)
    centre_x, centre_y = matrix.mean(axis=0), target.mean()
    centred = matrix - centre_x
    beta = np.linalg.solve(centred.T @ centred + alpha * np.eye(matrix.shape[1]), centred.T @ (target - centre_y))
    return {"stats": stats, "beta": beta.tolist(), "intercept": float(centre_y - centre_x @ beta), "alpha": alpha}


def predict_ridge(model: dict, x: list[list]) -> np.ndarray:
    matrix, _ = design(x, model["stats"])
    return matrix @ np.asarray(model["beta"]) + model["intercept"]


def publish(value: float) -> float:
    """Общее правило для всех кандидатов: не меньше 0, 6 знаков."""
    return round(max(float(value), 0.0), 6)


def hybrid(ridge: float, correction: float) -> float:
    return publish(ridge + correction)


def oof_blocks(train_days: list[date], block_days: int, blocks: int) -> list[list[date]]:
    """Последние blocks × block_days целевых дней обучения, подряд, по блокам."""
    span = block_days * blocks
    if len(train_days) <= span:
        raise ValueError("до первого блока нет дней для обучения Ridge")
    tail = train_days[-span:]
    return [tail[i * block_days:(i + 1) * block_days] for i in range(blocks)]


def ridge_train_days(train_days: list[date], block: list[date]) -> list[date]:
    """Ridge окна видит только целевые дни раньше начала блока."""
    return [d for d in train_days if d < block[0]]


# ---------- данные и модели ----------

def read_pairs(spec: dict, key: str = "sha256") -> list[tuple[int, int]]:
    path = ROOT / spec["file"]
    if sha256(path) != spec[key]:
        raise SystemExit(f"список пар отличается от зафиксированного: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        pairs = [(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)]
    if len(pairs) != spec["count"] or len(set(pairs)) != len(pairs):
        raise SystemExit(f"в {path} не то число пар")
    return pairs


def heldout_pairs(config: dict) -> list[tuple[int, int]]:
    spec = config["heldout_pairs"]
    lock = json.loads((ROOT / spec["lock"]).read_text(encoding="utf-8"))
    pairs = read_pairs(spec | {"sha256": lock["sha256"]})
    for other in spec["disjoint_from"]:
        with (ROOT / other).open(encoding="utf-8", newline="") as f:
            if {(int(r["store_id"]), int(r["product_id"])) for r in csv.DictReader(f)} & set(pairs):
                raise SystemExit(f"отложенные пары пересекаются с {other}")
    return pairs


def week_config(config: dict, week: str) -> dict:
    c2config = tm.week_config(config, week)
    if c2config["calendar"]["train_targets"] != config["check_weeks"][week]["train_targets"]:
        raise SystemExit(f"{week}: целевые дни обучения отличаются от протокола")
    if tuple(config["features"]) != FEATURES or tuple(c2config["features"]) != FEATURES:
        raise SystemExit("состав признаков отличается от кода")
    return c2config


def fit_residual(c2config: dict, x: list[list], residual: list[float]):
    params = c2config["c2_params"]
    if "early_stopping_rounds" in params or params["use_best_model"]:
        raise ValueError("ранняя остановка должна быть отключена")
    pool = Pool(x, residual, cat_features=[FEATURES.index(f) for f in c2config["categorical_features"]],
                feature_names=list(FEATURES))
    model = CatBoostRegressor(**params, verbose=False, allow_writing_files=False)
    started = time.perf_counter()
    model.fit(pool)
    if model.tree_count_ != params["iterations"]:
        raise RuntimeError(f"деревьев {model.tree_count_}, ожидалось {params['iterations']}")
    return model, time.perf_counter() - started


def predict_catboost(c2config: dict, model, x: list[list]) -> np.ndarray:
    pool = Pool(x, cat_features=[FEATURES.index(f) for f in c2config["categorical_features"]],
                feature_names=list(FEATURES))
    return model.predict(pool)


def train_week(config: dict, c2config: dict, sales: dict) -> tuple[dict, list[dict], dict]:
    """Ridge на всех целевых днях и поправка CatBoost на прогнозах Ridge из прошлых окон."""
    p = pt.periods(c2config)
    known = pt.visible(sales, p["test_targets"][0])  # дни недели проверки отрезаны до обучения
    train_days, alpha = p["train_targets"], config["ridge"]["alpha"]
    ridge = fit_ridge(*feature_rows(known, train_days), alpha)

    spec = config["hybrid"]["oof"]
    oof_rows, blocks_info, x_all, residual_all = [], [], [], []
    order = list(known)
    for number_, block in enumerate(oof_blocks(train_days, spec["block_days"], spec["blocks"]), 1):
        earlier = ridge_train_days(train_days, block)
        window = fit_ridge(*feature_rows(known, earlier), alpha)
        x, y = feature_rows(known, block)
        oof = [publish(v) for v in predict_ridge(window, x)]
        residual = [actual - f for actual, f in zip(y, oof)]
        x_all += x
        residual_all += residual
        blocks_info.append({
            "block": number_, "targets": [block[0].isoformat(), block[-1].isoformat()],
            "ridge_train_targets": [earlier[0].isoformat(), earlier[-1].isoformat()],
            "rows": len(y), "ridge_oof_mae": math.fsum(abs(r) for r in residual) / len(y),
        })
        # feature_rows идёт по парам, внутри пары — по дням блока.
        keys = [(pair, d) for pair in order for d in block]
        oof_rows += [dict(store_id=pair[0], product_id=pair[1], date=d.isoformat(), block=number_,
                          actual=round(a, 6), ridge_oof=f, residual=round(a - f, 6))
                     for (pair, d), a, f in zip(keys, y, oof)]
    model, seconds = fit_residual(c2config, x_all, residual_all)
    info = {
        "ridge": {"train_targets": [train_days[0].isoformat(), train_days[-1].isoformat()],
                  "rows": len(train_days) * len(known), **ridge},
        "oof_blocks": blocks_info,
        "residual_model": {
            "rows": len(residual_all), "trees_used": model.tree_count_,
            "residual_mean": math.fsum(residual_all) / len(residual_all),
            "feature_importance": {f: round(float(v), 4) for f, v in zip(FEATURES, model.get_feature_importance())},
        },
    }
    return {"ridge": ridge, "residual": model, "fit_seconds": seconds}, oof_rows, info


def forecast_week(config: dict, c2config: dict, c2, models: dict, sales: dict, stock: dict) -> list[dict]:
    """C2 и FourWeekMean — прежней функцией; Ridge и поправка — по тем же признакам до D-1."""
    targets = pt.periods(c2config)["test_targets"]
    rows = pt.forecast(c2config, c2, sales, stock, targets)
    x = []
    for r in rows:
        target = date.fromisoformat(r["date"])
        history = {d: v for d, v in sales[(r["store_id"], r["product_id"])].items() if d < target}
        x.append(features(history, target))
    ridge = predict_ridge(models["ridge"], x)
    correction = predict_catboost(c2config, models["residual"], x)
    order = ("week", "store_id", "product_id", "as_of", "date", "actual", *config["candidates_order"],
             "Hybrid_correction", *FEATURES, "stock_hour6_22_cnt", "out_of_stock_hours_24")
    result = []
    for r, raw, fix in zip(rows, ridge, correction):
        r = dict(r, Ridge=publish(raw), Hybrid_correction=round(float(fix), 6))
        r["Hybrid"] = hybrid(r["Ridge"], float(fix))
        result.append({k: r[k] for k in order if k in r})
    return result


def forecasts(config: dict, paths: dict):
    original = read_pairs(config["training_pairs"])
    pairs = heldout_pairs(config)
    rows, oof, reproduction, training, timings = [], [], {}, {}, []
    eval_config = week_config(config, "official_eval_week")
    coverage = check.coverage(paths["train"], paths["eval"], pairs, eval_config)
    if coverage["problems"]:
        raise SystemExit("ОСТАНОВКА до расчёта: " + "; ".join(coverage["problems"]))
    for week in WEEKS:
        c2config = week_config(config, week)
        targets = pt.periods(c2config)["test_targets"]
        sales, stock = tm.load_week(paths, original, c2config, week)
        c2, c2_training, seconds = pt.train(c2config, sales)  # дни недели отрезаются внутри
        timings.append(dict(step=f"fit_C2_{week}", seconds=f"{seconds:.4f}"))
        reproduction[week] = tm.reproduce(config, week, pt.forecast(c2config, c2, sales, stock, targets))
        models, oof_rows, info = train_week(config, c2config, sales)
        timings.append(dict(step=f"fit_residual_{week}", seconds=f"{models['fit_seconds']:.4f}"))
        training[week] = {"C2": c2_training, **info}
        oof += [dict(week=week, **r) for r in oof_rows]
        # Продажи отложенных пар читаются только после обучения и успешного воспроизведения.
        sales, stock = tm.load_week(paths, pairs, c2config, week)
        rows += [dict(week=week, **r) for r in forecast_week(config, c2config, c2, models, sales, stock)]
    return rows, oof, reproduction, training, timings, coverage


def load_predictions(path: Path) -> list[dict]:
    numeric = ("actual", "FourWeekMean", "Ridge", "C2", "Hybrid", "Hybrid_correction")
    with path.open(encoding="utf-8", newline="") as f:
        return [dict(r, store_id=int(r["store_id"]), product_id=int(r["product_id"]),
                     stock_hour6_22_cnt=int(r["stock_hour6_22_cnt"]), **{k: float(r[k]) for k in numeric})
                for r in csv.DictReader(f)]


# ---------- оценка ----------

def metrics(rows: list[dict], method: str) -> dict:
    n = len(rows)
    absolute = math.fsum(abs(r[method] - r["actual"]) for r in rows)
    actual = math.fsum(r["actual"] for r in rows)
    return {
        "predictions": n,
        "mae": absolute / n,
        "wape": absolute / actual if actual else None,
        "bias": math.fsum(r[method] - r["actual"] for r in rows) / n,
        "under_share": sum(r[method] < r["actual"] for r in rows) / n,
        "mean_underforecast": math.fsum(max(r["actual"] - r[method], 0.0) for r in rows) / n,
    }


def group(rows: list[dict], key) -> dict:
    found: dict = {}
    for r in rows:
        found.setdefault(key(r), []).append(r)
    return found


def wins(groups: dict, a: str, b: str) -> dict:
    """Число групп, где a точнее b по сумме абсолютных ошибок."""
    deltas = [math.fsum(abs(r[a] - r["actual"]) - abs(r[b] - r["actual"]) for r in g) for g in groups.values()]
    return {"better": sum(d < -1e-9 for d in deltas), "equal": sum(abs(d) <= 1e-9 for d in deltas),
            "worse": sum(d > 1e-9 for d in deltas), "total": len(deltas)}


def bootstrap(rows: list[dict], a: str, b: str, spec: dict) -> dict:
    """Перевыборка пар: разница MAE (a − b), все пары имеют одинаковое число прогнозов."""
    pairs = group(rows, lambda r: (r["store_id"], r["product_id"]))
    sizes = {len(g) for g in pairs.values()}
    if len(sizes) != 1:
        raise ValueError("у пар разное число прогнозов")
    per_pair = np.array([[math.fsum(abs(r[m] - r["actual"]) for r in g) for m in (a, b)] for g in pairs.values()])
    rng = np.random.default_rng(spec["seed"])
    index = rng.integers(0, len(per_pair), size=(spec["replicates"], len(per_pair)))
    sums = per_pair[index].sum(axis=1)
    diff = (sums[:, 0] - sums[:, 1]) / (len(per_pair) * sizes.pop())
    low, high = np.percentile(diff, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "replicates": spec["replicates"]}


def compare(rows: list[dict], a: str, b: str, spec: dict) -> dict:
    ma, mb = metrics(rows, a)["mae"], metrics(rows, b)["mae"]
    weeks = group(rows, lambda r: r["week"])
    return {
        "mae_difference": ma - mb,
        "mae_reduction_percent": 100 * (mb - ma) / mb,
        "ci95": bootstrap(rows, a, b, spec),
        "pairs": wins(group(rows, lambda r: (r["store_id"], r["product_id"])), a, b),
        "days": wins(group(rows, lambda r: r["date"]), a, b),
        "weeks_better": sum(metrics(g, a)["mae"] < metrics(g, b)["mae"] for g in weeks.values()),
        "weeks": len(weeks),
    }


def decide(config: dict, summary: dict) -> dict:
    overall = summary["overall"]
    r6 = {m: round(overall[m]["mae"], 6) for m in overall}
    best = min(("Ridge", "C2"), key=lambda m: (r6[m], m != "Ridge"))  # при равенстве — более простой Ridge
    beats_both = r6["Hybrid"] < r6["Ridge"] and r6["Hybrid"] < r6["C2"]
    versus = summary["comparisons"]
    full = summary["availability"]["full"]
    checks = {
        "ci_below_zero_vs_ridge_and_c2": all(versus[f"Hybrid_vs_{m}"]["ci95"]["high"] < 0 for m in ("Ridge", "C2")),
        "reduction_vs_best_at_least_1_percent": versus[f"Hybrid_vs_{best}"]["mae_reduction_percent"] >= 1.0,
        "better_than_best_in_both_weeks": versus[f"Hybrid_vs_{best}"]["weeks_better"] == versus[f"Hybrid_vs_{best}"]["weeks"],
        "better_than_best_on_10_of_14_days": versus[f"Hybrid_vs_{best}"]["days"]["better"] >= 10,
        "full_availability_underforecast_within_5_percent":
            full["Hybrid"]["mean_underforecast"] <= 1.05 * full[best]["mean_underforecast"],
    }
    if beats_both and all(checks.values()):
        verdict = "выигрыш устойчив и оправдывает сложность"
    elif beats_both:
        verdict = "гибрид точнее, но выигрыш не прошёл критерии"
    else:
        verdict = "гибрид не обходит обоих"
    return {"best_single": best, "beats_both": beats_both, "checks": checks, "verdict": verdict}


def evaluate(config: dict, rows: list[dict]) -> dict:
    names, spec = config["candidates_order"], config["bootstrap"]

    def block(chosen):
        return {m: metrics(chosen, m) for m in names}

    pairs_compared = [("Hybrid", "Ridge"), ("Hybrid", "C2"), ("Hybrid", "FourWeekMean"), ("C2", "Ridge"),
                      ("Ridge", "FourWeekMean"), ("C2", "FourWeekMean")]
    summary = {
        "label": config["result_label"],
        "pairs": len({(r["store_id"], r["product_id"]) for r in rows}),
        "days": len({r["date"] for r in rows}),
        "overall": block(rows),
        "by_week": {w: block(g) for w, g in group(rows, lambda r: r["week"]).items()},
        "by_date": {d: block(g) for d, g in sorted(group(rows, lambda r: r["date"]).items())},
        "availability": {
            "full": block([r for r in rows if r["stock_hour6_22_cnt"] == 0]),
            "absent": block([r for r in rows if r["stock_hour6_22_cnt"] > 0]),
        },
        "comparisons": {f"{a}_vs_{b}": compare(rows, a, b, spec) for a, b in pairs_compared},
    }
    summary["decision"] = decide(config, summary)
    return summary


# ---------- отчёт ----------

HEADER = ["Прогноз", "MAE", "WAPE", "Смещение", "Ниже факта, доля", "Средний недопрогноз", "Прогнозов"]


def metric_rows(block: dict) -> list[list]:
    return [[m, number(b["mae"], 4), number(b["wape"]), f"{b['bias']:+.4f}", f"{b['under_share']:.1%}",
             number(b["mean_underforecast"], 4), b["predictions"]] for m, b in block.items()]


TITLES = {
    "Hybrid_vs_Ridge": "Hybrid − Ridge", "Hybrid_vs_C2": "Hybrid − C2", "Hybrid_vs_FourWeekMean": "Hybrid − FourWeekMean",
    "C2_vs_Ridge": "C2 − Ridge", "Ridge_vs_FourWeekMean": "Ridge − FourWeekMean", "C2_vs_FourWeekMean": "C2 − FourWeekMean",
}
CHECKS = {
    "ci_below_zero_vs_ridge_and_c2": "95 % интервал разницы MAE ниже 0 против Ridge и против C2",
    "reduction_vs_best_at_least_1_percent": "Снижение MAE против лучшего одиночного ≥ 1 %",
    "better_than_best_in_both_weeks": "Точнее лучшего одиночного в обеих неделях",
    "better_than_best_on_10_of_14_days": "Точнее лучшего одиночного не менее чем в 10 из 14 дней",
    "full_availability_underforecast_within_5_percent": "Средний недопрогноз при полном наличии не хуже лучшего одиночного более чем на 5 %",
}


def render(config: dict, summary: dict, reproduction: dict, training: dict, inputs: dict) -> str:
    d, decision = config["dataset"], summary["decision"]
    names = config["candidates_order"]
    best = decision["best_single"]
    vs = summary["comparisons"]
    parts = [
        f"# Отчёт {config['name']} (генерируется командой, вручную не править)\n",
        f"**{config['result_label'].capitalize()}.** Данные: [{d['id']}](https://huggingface.co/datasets/{d['id']}), "
        f"Dingdong-Inc, {d['license']}, ревизия `{d['revision']}`. Продажи реальные и нормализованы авторами; "
        "ошибки — в нормализованных единицах.\n",
        f"Протокол зафиксирован {config['protocol_fixed_at']} (`config.json`, sha256 `{inputs['config_sha256'][:8]}…`); "
        f"отложенные пары сохранены {inputs['heldout_saved_at']} (ранги 2001–3000, sha256 `{inputs['heldout_sha256'][:8]}…`) "
        "до чтения их продаж. Модели обучены на исходных 1000 парах; на отложенных парах для даты D признаки "
        "строятся из их продаж до D−1.\n",
        "## Главный вывод\n",
        f"**{decision['verdict'].capitalize()}.** Лучший одиночный по MAE — {best}. "
        f"Hybrid против Ridge: {vs['Hybrid_vs_Ridge']['mae_reduction_percent']:+.2f} % MAE "
        f"(95 % интервал разницы {vs['Hybrid_vs_Ridge']['ci95']['low']:+.4f} … {vs['Hybrid_vs_Ridge']['ci95']['high']:+.4f}); "
        f"против C2: {vs['Hybrid_vs_C2']['mae_reduction_percent']:+.2f} % "
        f"({vs['Hybrid_vs_C2']['ci95']['low']:+.4f} … {vs['Hybrid_vs_C2']['ci95']['high']:+.4f}). "
        "Положительный процент — гибрид точнее.\n",
        table(["Критерий (заданы до расчёта)", "Выполнен"],
              [["MAE Hybrid ниже и Ridge, и C2", "да" if decision["beats_both"] else "нет"]]
              + [[CHECKS[k], "да" if v else "нет"] for k, v in decision["checks"].items()]),
        f"## Обе недели, {summary['pairs']} отложенных пар, {summary['days']} дней\n",
        "Смещение = прогноз − факт. Средний недопрогноз = среднее max(факт − прогноз, 0) по всем строкам среза.\n",
        table(HEADER, metric_rows(summary["overall"])),
        "## Сравнения (разница MAE, бутстреп по парам)\n",
        table(["Сравнение", "Разница MAE", "Снижение MAE, %", "95 % интервал", "Пар лучше / равно / хуже",
               "Дней лучше", "Недель лучше"],
              [[TITLES[k], f"{v['mae_difference']:+.4f}", f"{v['mae_reduction_percent']:+.2f}",
                f"{v['ci95']['low']:+.4f} … {v['ci95']['high']:+.4f}",
                f"{v['pairs']['better']} / {v['pairs']['equal']} / {v['pairs']['worse']}",
                f"{v['days']['better']} из {v['days']['total']}", f"{v['weeks_better']} из {v['weeks']}"]
               for k, v in vs.items()]),
        "## Полное наличие с 6 до 22 (только разбор)\n",
        table(HEADER, metric_rows(summary["availability"]["full"])),
        "### Хотя бы час отсутствия с 6 до 22\n",
        table(HEADER, metric_rows(summary["availability"]["absent"])),
    ]
    for week, title in WEEKS.items():
        parts += [f"## Неделя {title}\n", table(HEADER, metric_rows(summary["by_week"][week]))]
    parts += ["## MAE по дням\n",
              table(["Дата", *names, "Hybrid − Ridge", "Hybrid − C2"],
                    [[day, *[number(b[m]["mae"], 4) for m in names],
                      f"{b['Hybrid']['mae'] - b['Ridge']['mae']:+.4f}", f"{b['Hybrid']['mae'] - b['C2']['mae']:+.4f}"]
                     for day, b in summary["by_date"].items()])]
    rows = []
    for week, t in training.items():
        rows.append([WEEKS[week], " … ".join(t["ridge"]["train_targets"]),
                     f"{t['oof_blocks'][0]['targets'][0]} … {t['oof_blocks'][-1]['targets'][1]}",
                     f"{t['oof_blocks'][0]['ridge_train_targets'][1]} … {t['oof_blocks'][-1]['ridge_train_targets'][1]}",
                     t["residual_model"]["rows"], f"{t['residual_model']['residual_mean']:+.4f}",
                     f"{reproduction[week]['max_abs_difference']:.1e}"])
    first_window = " / ".join(
        f"{(date.fromisoformat(t['oof_blocks'][0]['ridge_train_targets'][1]) - date.fromisoformat(t['oof_blocks'][0]['ridge_train_targets'][0])).days + 1} дн."
        for t in training.values())
    parts += [
        "## Обучение\n",
        "Ridge (alpha = 1, без подбора) и C2 обучены на одних и тех же целевых днях исходных пар. Поправка гибрида "
        "обучена на остатках Ridge в 7 последовательных недельных блоках; Ridge каждого блока обучен только на днях "
        "до его начала. C2 переобучен и воспроизвёл сохранённые прогнозы исходных пар (последний столбец).\n",
        table(["Неделя", "Целевые дни Ridge и C2", "Блоки остатков", "Ridge блоков обучен до",
               "Строк для поправки", "Средний остаток", "Расхождение C2"], rows),
        "## Ограничения\n",
        "- Недели 19.06–02.07 уже использовались на исходных и проверочных парах: это проверка переноса на новые пары, "
        "а не на новое время. Две недели — мало для вывода об устойчивости во времени.\n"
        "- Все модели обучены на исходных парах; отложенные пары в обучении не участвуют. Признаки — только прошлые "
        "продажи и день недели; наличие, цены, акции и праздники не используются.\n"
        f"- Поправка обучена на прогнозах Ridge из окон с меньшей историей (у первого блока {first_window}), "
        "а применяется к Ridge, обученному на всех днях; так устроено честное по времени обучение остатков.\n"
        "- Параметры Ridge и CatBoost не подбирались; другой alpha или число деревьев могли бы дать другой результат.\n"
        "- Продажи в часы отсутствия занижают спрос; оценка идёт по продажам, не по восстановленному спросу.\n"
        "- Влияние на излишек, передачу и план распределения не измерялось; демо не менялось.\n",
    ]
    return "\n".join(parts)


def write_gzip_csv(path: Path, rows: list[dict]) -> None:
    """Детерминированный gzip: без имени файла и времени в заголовке."""
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        f.write(text.getvalue().encode("utf-8"))


def run(config_path: Path, out: Path) -> dict:
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = {"train": DATA / config["dataset"]["revision"] / "train.parquet",
             "eval": DATA / config["dataset"]["revision"] / "eval" / "eval.parquet"}
    for key, path in paths.items():
        if sha256(path) != config["dataset"][f"{key}_sha256"]:
            raise SystemExit(f"{path} отличается от зафиксированной ревизии")
    lock = json.loads((ROOT / config["heldout_pairs"]["lock"]).read_text(encoding="utf-8"))
    if lock["config_sha256"] != sha256(config_path):
        raise SystemExit("config.json изменён после сохранения отложенных пар")
    rows, oof, reproduction, training, timings, coverage = forecasts(config, paths)
    summary = evaluate(config, rows)
    inputs = {"config_sha256": lock["config_sha256"], "heldout_saved_at": lock["saved_at"], "heldout_sha256": lock["sha256"]}

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "coverage.json", coverage)
    write_json(out / "reproduction.json", reproduction)
    write_json(out / "training.json", training)
    write_csv(out / "predictions.csv", rows)
    write_gzip_csv(out / "oof_residuals.csv.gz", oof)
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(render(config, summary, reproduction, training, inputs), encoding="utf-8")
    sources = sorted([*HERE.glob("*.py"), ROOT / "experiments" / "forecast_h1" / "model.py",
                      ROOT / "experiments" / "freshretail_test" / "run.py", ROOT / "experiments" / "transfer_margin" / "run.py"])
    write_json(out / "manifest.json", {
        "command": "uv run python -I experiments/forecast_hybrid/run.py",
        "inputs": inputs,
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
    write_csv(out / "timings.csv", timings + [dict(step="whole_run", seconds=f"{total:.4f}")])
    print(f"прогнозов {len(rows)}; {summary['decision']}; {total:.1f} с; результаты: {out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="каталог для повтора; по умолчанию сохранённый результат")
    args = parser.parse_args()
    out = args.out or OUT
    if args.out is None and OUT.exists():
        raise SystemExit(f"результат уже сохранён: {OUT}; для повтора укажите --out")
    run(HERE / "config.json", out)


if __name__ == "__main__":
    main()
