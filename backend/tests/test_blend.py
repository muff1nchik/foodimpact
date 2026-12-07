"""Смесь MLP и гибрида: формула и выбор веса, окна гибрида без будущих дат, признаки без дня D, сборка отчёта."""

import json
import random
from datetime import date, timedelta

import pytest

from experiments.availability import run as av
from experiments.blend import run as bl
from experiments.forecast_hybrid import run as fh
from experiments.transfer_margin import run as tm

CONFIG = json.loads((bl.HERE / "config.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("first, second, w, expected", [
    (2.0, 4.0, 0.0, 2.0), (2.0, 4.0, 1.0, 4.0), (2.0, 4.0, 0.3, 2.6), (0.0, 0.0, 0.5, 0.0), (1.0, 2.0, 0.1, 1.1)])
def test_blend_formula(first, second, w, expected):
    assert bl.blend(first, second, w) == pytest.approx(expected, abs=1e-12)
    assert bl.blend(-1.0, -1.0, 0.5) == 0.0


def test_weight_is_minimum_mae_and_ties_go_to_smaller_weight():
    grid = CONFIG["weights"]["grid"]
    rows = [dict(actual=a, MLP=a + 1.0, C2=a - 1.0) for a in (2.0, 3.0, 5.0)]
    w, scores = bl.choose_weight(rows, "C2", grid)
    assert w == 0.5 and scores["0.5"] == 0.0
    same = [dict(actual=1.0, MLP=2.0, C2=2.0)]  # все веса дают одну MAE
    assert bl.choose_weight(same, "C2", grid)[0] == 0.0
    # Равенство после округления MAE до 6 знаков тоже уходит к меньшему весу.
    near = [dict(actual=0.0, MLP=1.0, C2=1.0 + 1e-9)]
    assert bl.choose_weight(near, "C2", grid)[0] == 0.0
    assert grid == [round(0.1 * i, 1) for i in range(11)]


@pytest.mark.parametrize("fit, targets, first_ridge_days", [
    (("2024-04-04", "2024-06-04"), ("2024-06-05", "2024-06-18"), 13),
    (("2024-04-04", "2024-06-18"), ("2024-06-19", "2024-06-25"), 27),
    (("2024-04-04", "2024-06-25"), ("2024-06-26", "2024-07-02"), 34)])
def test_hybrid_windows_use_only_earlier_dates(fit, targets, first_ridge_days):
    hc = json.loads((bl.ROOT / CONFIG["components"]["Hybrid"]["config"]).read_text(encoding="utf-8"))
    c2config = bl.window_config(tm.week_config(hc, "public_test_week"), av.days(*fit), av.days(*targets))
    p = fh.pt.periods(c2config)  # согласованность границ проверяется внутри
    assert p["test_targets"][0] == p["train_targets"][-1] + timedelta(days=1)
    blocks = fh.oof_blocks(p["train_targets"], 7, 7)
    for block in blocks:
        earlier = fh.ridge_train_days(p["train_targets"], block)
        assert max(earlier) < block[0] and block[-1] < p["test_targets"][0]
    assert len(fh.ridge_train_days(p["train_targets"], blocks[0])) == first_ridge_days
    assert c2config["c2_params"]["iterations"] == 303 and c2config["c2_params"]["random_seed"] == 42


def histories(pairs, seed=0):
    rng = random.Random(seed)
    first, last = date(2024, 3, 28), date(2024, 7, 2)
    span = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    sales = {p: {d: rng.choice([0.0, rng.uniform(0, 4)]) for d in span} for p in pairs}
    stock = {p: {d: (c, c) for d in span for c in [rng.choice([0, 0, 2, 16])]} for p in pairs}
    return sales, stock


def test_predictions_ignore_day_d_and_later():
    """Изменение продаж и наличия дня D и после него не меняет ни одного прогноза дня D."""
    pairs = [(1, 1), (1, 2), (2, 1)]
    sales, stock = histories(pairs, 1)
    hc = json.loads((bl.ROOT / CONFIG["components"]["Hybrid"]["config"]).read_text(encoding="utf-8"))
    avc = json.loads((bl.ROOT / CONFIG["components"]["MLP"]["config"]).read_text(encoding="utf-8"))
    fit, targets = av.days("2024-04-04", "2024-06-04"), av.days("2024-06-05", "2024-06-07")
    models, _ = bl.fit_components(CONFIG, avc, hc, {"epochs": 2, "trees": 303}, sales, stock, pairs, fit, targets, [], "t")
    before = bl.predict(CONFIG, models, sales, stock, pairs, targets[:1])
    changed_sales = {p: dict(h) for p, h in sales.items()}
    changed_stock = {p: dict(h) for p, h in stock.items()}
    for p in pairs:
        for d in targets:
            changed_sales[p][d] = 99.0
            changed_stock[p][d] = (16 - changed_stock[p][d][0], 24)
    after = bl.predict(CONFIG, models, changed_sales, changed_stock, pairs, targets[:1])
    assert after == before
    changed_stock[(1, 1)][targets[0] - timedelta(days=1)] = (7, 7)  # а вчерашнее наличие — меняет MLP
    moved = bl.predict(CONFIG, models, changed_sales, changed_stock, pairs, targets[:1])
    assert moved["MLP"] != before["MLP"] and moved["Hybrid"] == before["Hybrid"]


def synthetic(pairs=30, seed=0):
    rng = random.Random(seed)
    rows = []
    for p in range(pairs):
        level = rng.uniform(0.5, 3)
        for i in range(14):
            actual = max(level + rng.gauss(0, 0.7), 0.0)
            r = dict(week="public_test_week" if i < 7 else "official_eval_week", store_id=p, product_id=1,
                     date=(date(2024, 6, 19) + timedelta(days=i)).isoformat(), actual=round(actual, 6), mean_7=level,
                     mean_fixed=level, stock_hour6_22_cnt=rng.choice([0, 0, 0, 5]))
            for c in bl.component_columns(CONFIG):
                r[c] = round(max(level + rng.gauss(0, 0.5), 0.0), 6)
            rows.append(r)
    return rows


def test_whole_evaluation_and_report_on_synthetic_rows():
    validation, test = synthetic(40, 1), synthetic(30, 2)
    weights = {n: bl.choose_weight(validation, s, CONFIG["weights"]["grid"])[0] for n, s in bl.SECOND.items()}
    bl.add_blends(CONFIG, validation, weights)
    bl.add_blends(CONFIG, test, weights)
    for r in test:
        assert r["Blend_Hybrid"] == bl.blend(r["MLP"], r["Hybrid"], weights["Blend_Hybrid"])
        assert r["Blend_C2@7"] == bl.blend(r["MLP@7"], r["C2"], weights["Blend_C2"])
    acc = bl.accuracy(CONFIG, test)
    cal = bl.operating_points(CONFIG, validation)
    sim = bl.transfer_results(CONFIG, test, cal)
    verdicts = bl.transfer_verdicts(sim)
    main = cal["points"][bl.MAIN]
    assert main["variants"]["MLP"]["tau"] == 0.70 or main["variants"]["MLP"]["validation_share"] == pytest.approx(main["target_share"])
    d = acc["decision"]
    assert d["add_hybrid"] == (acc["comparisons"]["Blend_Hybrid_vs_MLP"]["practical_gain"]
                               and acc["comparisons"]["Blend_Hybrid_vs_Blend_C2"]["practical_gain"])
    res = {"weights": {"chosen": weights, "validation_mae": {n: {"0.0": 0.4} for n in bl.SECOND}},
           "reproduction": {"C2:public_test_week": {"max_abs_difference": 0.0}, "C2:official_eval_week": {"max_abs_difference": 0.0},
                            "Hybrid": {"max_abs_difference": 0.0}, "MLP": {"max_abs_difference": 0.0}},
           "missing": {"training_pairs": 0, "heldout_pairs": 0}}
    text = bl.render(CONFIG, res, acc, cal, sim, verdicts, {"config_sha256": "0" * 64, "saved_at": "t", "pairs_sha256": "1" * 64})
    assert "Остатки и передачи смоделированы" in text and "Добавлять гибрид" in text
    full = [r for r in test if r["stock_hour6_22_cnt"] == 0]
    point = main["variants"]["Blend_Hybrid"]
    assert sim[bl.MAIN]["tables"]["full|both|Blend_Hybrid|R2"]["needed_for_sales"] == pytest.approx(
        av.totals(full, "Blend_Hybrid", "rolling_7d", 1.5, point["q"])["needed_for_sales"])


def test_practical_gain_rules():
    rows = []
    for p in range(20):
        for i in range(14):
            rows.append(dict(week="public_test_week" if i < 7 else "official_eval_week", store_id=p, product_id=1,
                             date=str(i), actual=1.0, stock_hour6_22_cnt=0 if i % 3 else 5,
                             **{c: 1.2 for c in ("MLP", "MLP@7", "MLP@2024", "C2", "Ridge")},
                             **{c: 1.1 for c in ("Hybrid", "Blend_C2", "Blend_C2@7", "Blend_C2@2024")},
                             **{c: 1.05 for c in ("Blend_Hybrid", "Blend_Hybrid@7", "Blend_Hybrid@2024")}))
    acc = bl.accuracy(CONFIG, rows)
    assert acc["comparisons"]["Blend_Hybrid_vs_MLP"]["practical_gain"]
    assert acc["comparisons"]["Blend_Hybrid_vs_Blend_C2"]["practical_gain"] and acc["decision"]["add_hybrid"]
    for r in rows:  # недопрогноз смеси при полном наличии стал больше — практического выигрыша нет
        r["Blend_Hybrid"] = 0.97
    acc = bl.accuracy(CONFIG, rows)
    assert acc["comparisons"]["Blend_Hybrid_vs_MLP"]["checks"]["beats"]
    assert not acc["comparisons"]["Blend_Hybrid_vs_MLP"]["checks"]["full_underforecast_within_5_percent"]
    assert not acc["decision"]["add_hybrid"]


def test_protocol_locked_before_pairs_and_pairs_are_new():
    lock = json.loads((bl.ROOT / CONFIG["heldout_pairs"]["lock"]).read_text(encoding="utf-8"))
    assert lock["config_sha256"] == bl.sha256(bl.HERE / "config.json")
    assert lock["columns_read"] == ["store_id", "product_id"]
    training, heldout, _ = bl.pairs_of(CONFIG)
    assert len(set(heldout)) == 1000 and not set(heldout) & set(training)
    assert len(CONFIG["heldout_pairs"]["disjoint_from"]) == 4
    assert CONFIG["variants_order"] == list(bl.VARIANTS)
    assert CONFIG["weights"]["grid"] == [round(0.1 * i, 1) for i in range(11)]


def test_saved_result_passes_independent_check(monkeypatch, capsys):
    from experiments.blend import verify

    monkeypatch.setattr(verify.sys, "argv", ["verify.py"])
    assert verify.main() == 0
    assert "расхождений 0" in capsys.readouterr().out
    summary = json.loads((bl.OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["weights"] == {"Blend_C2": 0.4, "Blend_Hybrid": 0.4}
    reproduction = json.loads((bl.OUT / "reproduction.json").read_text(encoding="utf-8"))
    assert all(r["passed"] and r["max_abs_difference"] == 0.0 for r in reproduction.values())
