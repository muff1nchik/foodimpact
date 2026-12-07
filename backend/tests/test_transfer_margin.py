"""Страховой запас при передаче: формулы, монотонность, выбор пар и повторяемость сохранённого результата."""

import json
import math
import random

import numpy as np
import pytest

from experiments.transfer_margin import run as tm, select as ts

CONFIG = json.loads((tm.HERE / "config.json").read_text(encoding="utf-8"))
CALIBRATION = {"relative": {"0.6": -0.1, "0.9": 0.5}, "absolute": {"0.6": -0.2, "0.9": 0.4}}


def test_quantile_matches_numpy_default():
    rng = random.Random(7)
    for n in (1, 2, 5, 101):
        values = [rng.uniform(-3, 3) for _ in range(n)]
        for q in (0.0, 0.05, 0.6, 0.9, 0.95, 1.0):
            assert tm.quantile(values, q) == pytest.approx(float(np.quantile(values, q)), abs=1e-12)


@pytest.mark.parametrize("q, forecast, scale, expected", [
    (0.5, 2.0, "relative", 1.0),    # половина прогноза
    (-0.3, 2.0, "relative", 0.0),   # отрицательный квантиль: нижняя граница в нуле
    (0.5, 0.0, "relative", 0.0),    # нулевой прогноз — нулевой запас
    (0.4, 2.0, "absolute", 0.4),    # абсолютный запас не зависит от прогноза
    (-0.2, 9.0, "absolute", 0.0),
])
def test_margin_scale_and_floor(q, forecast, scale, expected):
    assert tm.margin(forecast, q, scale) == pytest.approx(expected)


#      запас, прогноз, запас-резерв, факт -> передача, пригодилось бы, действительно свободно из переданного
@pytest.mark.parametrize("given, expected", [
    ((10, 6, 0, 5), (4, 0, 4)),   # R1, прогноз выше факта
    ((10, 6, 0, 8), (4, 2, 2)),   # R1, прогноз ниже факта
    ((10, 6, 2, 8), (2, 0, 2)),   # запас 2 закрыл недопрогноз: нужное не изъято, свободное сохранилось
    ((10, 6, 3, 5), (1, 0, 1)),   # запас лишний: фонд недополучил 3 свободного без пользы магазину
    ((10, 6, 5, 9), (0, 0, 0)),   # запас перекрыл весь излишек: передачи нет
    ((5, 7, 1, 8), (0, 0, 0)),    # прогноз выше остатка
])
def test_rule_outcomes_on_simple_cases(given, expected):
    stock, forecast, reserve, actual = given
    o = tm.outcome(stock, tm.transfer(stock, forecast, reserve), actual)
    assert (o["transfer"], o["needed_for_sales"], o["transferred_spare"]) == pytest.approx(expected)


def test_price_on_simple_case():
    # Две строки: запас 2 на каждой; R1 передаёт 4 и 4, R2 — 2 и 2.
    rows = [(10, 6, 8), (10, 6, 5)]
    r1 = tm.aggregate([tm.outcome(s, tm.transfer(s, f), a) for s, f, a in rows], 1e-6)
    r2 = tm.aggregate([tm.outcome(s, tm.transfer(s, f, 2), a) for s, f, a in rows], 1e-6)
    assert (r1["needed_for_sales"], r1["transferred_spare"]) == (2, 6)
    assert (r2["needed_for_sales"], r2["transferred_spare"]) == (0, 4)
    p = tm.price(r1, r2, 1e-6)
    assert p["saved_for_sales"] == 2 and p["lost_spare"] == 2 and p["spare_per_saved_unit"] == 1
    assert p["saved_share_of_r1_needed"] == 1 and p["kept_share_of_r1_spare"] == pytest.approx(4 / 6)
    assert tm.price(r1, r1, 1e-6)["spare_per_saved_unit"] is None  # нечего сохранять — цена н/д


def test_larger_margin_never_moves_more_needed_or_more_spare():
    rng = random.Random(11)
    for _ in range(2000):
        stock, forecast, actual = rng.uniform(0, 5), rng.uniform(0, 5), rng.uniform(0, 5)
        small, large = sorted(rng.uniform(0, 3) for _ in range(2))
        a = tm.outcome(stock, tm.transfer(stock, forecast, small), actual)
        b = tm.outcome(stock, tm.transfer(stock, forecast, large), actual)
        assert b["transfer"] <= a["transfer"] + 1e-12
        assert b["needed_for_sales"] <= a["needed_for_sales"] + 1e-12
        assert b["transferred_spare"] <= a["transferred_spare"] + 1e-12
        assert a["transferred_spare"] <= a["spare"] + 1e-12 and a["transfer"] <= stock + 1e-12


def row(**kw):
    base = dict(week="public_test_week", store_id=1, product_id=1, date="2024-06-19", actual=1.0, C2=1.0,
                mean_7=2.0, mean_fixed=4.0, stock_hour6_22_cnt=0)
    return base | kw


def test_stock_modes_and_decision_ignore_actual_sales():
    assert tm.stock_level(row(), "rolling_7d", 1.5) == 3.0
    assert tm.stock_level(row(), "fixed_period", 0.75) == 3.0
    for rule in ("R0", "R1", "R2@0.6", "R2@0.9", "Abs@0.9"):
        decisions = {tm.decide(rule, 3.0, r["C2"], CALIBRATION) for r in (row(actual=0.0), row(actual=9.0))}
        assert len(decisions) == 1
    assert tm.decide("R2@0.9", 3.0, 1.0, CALIBRATION) == pytest.approx(1.5)   # 3 − 1 − 0.5 × 1
    assert tm.decide("R2@0.6", 3.0, 1.0, CALIBRATION) == tm.decide("R1", 3.0, 1.0, CALIBRATION)  # квантиль < 0
    assert tm.decide("Abs@0.9", 3.0, 1.0, CALIBRATION) == pytest.approx(1.6)


def test_almost_stops_flag():
    r1 = {"transfer": 100.0, "day_share_with_transfer": 0.5}
    assert tm.almost_stops({"transfer": 10.0, "day_share_with_transfer": 0.3}, r1, CONFIG)       # ≤ 10 % объёма
    assert not tm.almost_stops({"transfer": 11.0, "day_share_with_transfer": 0.3}, r1, CONFIG)
    assert tm.almost_stops({"transfer": 50.0, "day_share_with_transfer": 0.05}, r1, CONFIG)      # ≤ 5 % дней
    assert not tm.almost_stops({"transfer": 1.0, "day_share_with_transfer": 0.2}, None, CONFIG)  # R1: только дни


def test_check_pairs_continue_the_original_ranking():
    pairs = [(s, p) for s in range(1, 40) for p in range(1, 60)]
    ranked = ts.data.sample_pairs(pairs, len(pairs), ts.SEED)
    original = [(s, p) for s, p, _ in ranked[:ts.ORIGINAL]]
    chosen = ts.check_pairs(pairs, original, 300)
    assert [(s, p) for s, p, _ in chosen] == [(s, p) for s, p, _ in ranked[1000:1300]]
    assert not {(s, p) for s, p, _ in chosen} & set(original)
    with pytest.raises(SystemExit):
        ts.check_pairs(pairs, original[::-1], 300)


def test_evaluate_runs_on_synthetic_rows():
    rng = random.Random(3)
    config = json.loads(json.dumps(CONFIG))
    config["margin"]["tau_levels"] = [0.6, 0.9]
    config["bootstrap"]["replicates"] = 50
    rows = [row(week=w, store_id=s, date=f"d{d}", actual=rng.uniform(0, 3), C2=rng.uniform(0.2, 2),
                mean_7=rng.uniform(0, 3), mean_fixed=rng.uniform(0, 3), stock_hour6_22_cnt=rng.choice([0, 0, 3]))
            for w in tm.WEEKS for s in range(30) for d in range(7)]
    calibration = CALIBRATION | {"low_sales_edge_mean_7": 0.5}
    summary = tm.evaluate(config, rows, calibration)
    block = summary["cells"]["rolling_7d|1.0"]["full"]["pooled"]
    r1, r2 = block["rules"]["R1"], block["rules"]["R2@0.9"]
    assert r2["needed_for_sales"] <= r1["needed_for_sales"] and r2["transferred_spare"] <= r1["transferred_spare"]
    assert block["rules"]["R2@0.6"]["transfer"] == r1["transfer"]
    assert block["rules"]["R0"]["transfer"] == 0 and block["rules"]["R0"]["spare"] == r1["spare"]
    weeks = [summary["cells"]["rolling_7d|1.0"]["full"][w]["rules"]["R1"]["transfer"] for w in tm.WEEKS]
    assert math.fsum(weeks) == pytest.approx(r1["transfer"])
    assert isinstance(summary["dependence"]["depends"], bool)


def test_saved_result_is_reproducible_from_forecasts():
    folder = tm.OUT
    if not (folder / "summary.json").exists():
        pytest.skip("результаты ещё не сохранены")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    recomputed = json.loads(json.dumps(tm.evaluate(config, tm.load_forecasts(folder / "forecasts.csv"), calibration)))
    assert recomputed == saved
    assert tm.calibrate(config) == calibration
