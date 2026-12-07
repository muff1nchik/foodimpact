"""Ridge + CatBoost на остатках: формулы, окна без утечки, метрики, критерии и выбор пар."""

import json
import random
from datetime import date, timedelta

import numpy as np
import pytest

from experiments.forecast_hybrid import run as fh, select as fs

CONFIG = json.loads((fh.HERE / "config.json").read_text(encoding="utf-8"))


def toy_rows(n=400, seed=3):
    rng = random.Random(seed)
    x = [[rng.uniform(0, 5), rng.uniform(0, 5), rng.uniform(0, 5), rng.choice([0, 1 / 7, 3 / 7]), rng.randrange(7)]
         for _ in range(n)]
    return x


def test_ridge_matches_explicit_penalized_least_squares():
    x = toy_rows()
    y = [2 + 0.5 * a - 0.2 * b + c + (r[4] == 5) * 1.5 for r in x for a, b, c in [r[:3]]]
    model = fh.fit_ridge(x, y, 3.0)
    matrix, _ = fh.design(x, model["stats"])
    # Та же задача решается явно: штраф только на коэффициентах, свободный член свободен.
    full = np.hstack([np.ones((len(x), 1)), matrix])
    penalty = 3.0 * np.diag([0.0] + [1.0] * matrix.shape[1])
    expected = np.linalg.solve(full.T @ full + penalty, full.T @ np.asarray(y))
    assert model["intercept"] == pytest.approx(expected[0], abs=1e-9)
    assert model["beta"] == pytest.approx(expected[1:].tolist(), abs=1e-9)
    assert fh.predict_ridge(model, x) == pytest.approx(full @ expected, abs=1e-9)


def test_ridge_intercept_is_not_penalized():
    x = toy_rows()
    y = [7.0 + r[0] for r in x]
    huge = fh.fit_ridge(x, y, 1e12)
    assert fh.predict_ridge(huge, x) == pytest.approx([float(np.mean(y))] * len(x), abs=1e-4)
    exact = fh.fit_ridge(x, y, 1e-9)
    assert fh.predict_ridge(exact, x) == pytest.approx(y, abs=1e-6)


def test_design_uses_training_statistics_and_monday_baseline():
    train = [[1, 2, 3, 0, 0], [3, 2, 5, 1, 6]]
    matrix, stats = fh.design(train)
    assert stats["std"][1] == 1.0  # постоянный признак не делится на ноль
    later, _ = fh.design([[5, 2, 3, 0, 3]], stats)
    assert later[0, 0] == pytest.approx((5 - 2) / 1)
    assert later[0, 4:].tolist() == [0, 0, 1, 0, 0, 0]
    assert matrix[0, 4:].tolist() == [0] * 6


@pytest.mark.parametrize("ridge, correction, expected", [
    (2.0, 0.5, 2.5), (2.0, -3.0, 0.0), (0.0, 0.1234567, 0.123457), (1.0000004, 0.0, 1.0)])
def test_hybrid_postprocessing(ridge, correction, expected):
    assert fh.hybrid(ridge, correction) == expected
    assert fh.publish(-1e-9) == 0.0


def days(first: str, last: str) -> list[date]:
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]


@pytest.mark.parametrize("last, first_block, first_ridge_days", [("2024-06-18", "2024-05-01", 27),
                                                                 ("2024-06-25", "2024-05-08", 34)])
def test_oof_blocks_see_only_earlier_dates(last, first_block, first_ridge_days):
    train = days("2024-04-04", last)
    blocks = fh.oof_blocks(train, 7, 7)
    flat = [d for b in blocks for d in b]
    assert flat == train[-49:] and len(set(flat)) == 49
    assert blocks[0][0] == date.fromisoformat(first_block)
    for block in blocks:
        earlier = fh.ridge_train_days(train, block)
        assert earlier and max(earlier) < block[0] and earlier[0] == train[0]
        assert earlier == train[: train.index(block[0])]
    assert len(fh.ridge_train_days(train, blocks[0])) == first_ridge_days
    with pytest.raises(ValueError):
        fh.oof_blocks(train[:49], 7, 7)


def rows_for(values: dict, actual: list[float], week="w", pair=(1, 1), start="2024-06-19"):
    first = date.fromisoformat(start)
    return [dict(week=week, store_id=pair[0], product_id=pair[1], date=(first + timedelta(days=i)).isoformat(),
                 actual=a, stock_hour6_22_cnt=0, **{m: v[i] for m, v in values.items()}) for i, a in enumerate(actual)]


def test_metrics_formulas():
    rows = rows_for({"A": [1.0, 4.0, 0.0, 2.0]}, [2.0, 3.0, 0.0, 4.0])
    m = fh.metrics(rows, "A")
    assert m["mae"] == pytest.approx((1 + 1 + 0 + 2) / 4)
    assert m["wape"] == pytest.approx(4 / 9)
    assert m["bias"] == pytest.approx((-1 + 1 + 0 - 2) / 4)
    assert m["under_share"] == pytest.approx(2 / 4)
    assert m["mean_underforecast"] == pytest.approx((1 + 0 + 0 + 2) / 4)


def test_bootstrap_and_wins_on_known_difference():
    rows = []
    for p in range(30):
        rows += rows_for({"A": [1.0] * 14, "B": [1.5] * 14}, [1.0] * 14, pair=(p, 0))
    result = fh.compare(rows, "A", "B", {"seed": 1, "replicates": 200})
    assert result["mae_difference"] == pytest.approx(-0.5)
    assert result["ci95"]["low"] == pytest.approx(-0.5) and result["ci95"]["high"] == pytest.approx(-0.5)
    assert result["pairs"] == {"better": 30, "equal": 0, "worse": 0, "total": 30}
    assert result["days"]["better"] == 14 and result["weeks_better"] == 1


def summary_with(mae: dict, ci_high: dict, reduction: float, weeks: int, days_better: int, under: dict) -> dict:
    return {
        "overall": {m: {"mae": v} for m, v in mae.items()},
        "availability": {"full": {m: {"mean_underforecast": v} for m, v in under.items()}},
        "comparisons": {f"Hybrid_vs_{m}": {"ci95": {"high": ci_high[m]}, "mae_reduction_percent": reduction,
                                           "weeks_better": weeks, "weeks": 2, "days": {"better": days_better}}
                        for m in ("Ridge", "C2")},
    }


def test_decision_rules():
    mae = {"FourWeekMean": 0.5, "Ridge": 0.41, "C2": 0.40, "Hybrid": 0.39}
    good = summary_with(mae, {"Ridge": -0.01, "C2": -0.002}, 2.5, 2, 11, {"Ridge": 0.2, "C2": 0.2, "Hybrid": 0.205})
    d = fh.decide(CONFIG, good)
    assert d["best_single"] == "C2" and d["beats_both"] and d["verdict"] == "выигрыш устойчив и оправдывает сложность"

    weak = summary_with(mae, {"Ridge": -0.01, "C2": 0.001}, 0.5, 1, 8, {"Ridge": 0.2, "C2": 0.2, "Hybrid": 0.25})
    d = fh.decide(CONFIG, weak)
    assert d["verdict"] == "гибрид точнее, но выигрыш не прошёл критерии"
    assert not any(d["checks"].values())

    worse = summary_with(mae | {"Hybrid": 0.405}, {"Ridge": -0.01, "C2": 0.01}, -1, 0, 3, {"Ridge": 0.2, "C2": 0.2, "Hybrid": 0.2})
    assert fh.decide(CONFIG, worse)["verdict"] == "гибрид не обходит обоих"
    tie = summary_with(mae | {"Ridge": 0.4}, {"Ridge": -1, "C2": -1}, 5, 2, 14, {"Ridge": 0.2, "C2": 0.2, "Hybrid": 0.2})
    assert fh.decide(CONFIG, tie)["best_single"] == "Ridge"  # при равенстве — более простой


def test_heldout_selection_is_disjoint_and_continues_ranks():
    pairs = [(s, p) for s in range(1, 30) for p in range(1, 20)]
    ranked = [(s, p) for s, p, _ in fs.data.sample_pairs(pairs, 30, fs.SEED)]
    chosen = fs.heldout(pairs, [ranked[:10], ranked[10:20]], 21, 10)
    assert [(s, p) for s, p, _ in chosen] == ranked[20:30]
    with pytest.raises(SystemExit):
        fs.heldout(pairs, [ranked[10:20], ranked[:10]], 21, 10)  # не тот порядок прежних выборок


def test_protocol_is_locked_before_heldout_pairs():
    lock = json.loads((fh.ROOT / CONFIG["heldout_pairs"]["lock"]).read_text(encoding="utf-8"))
    assert lock["config_sha256"] == fh.sha256(fh.HERE / "config.json")
    assert lock["columns_read"] == ["store_id", "product_id"]
    pairs = fh.heldout_pairs(CONFIG)
    assert len(pairs) == 1000
    assert CONFIG["candidates_order"] == ["FourWeekMean", "Ridge", "C2", "Hybrid"]
    assert tuple(CONFIG["features"]) == fh.FEATURES


def test_saved_result_passes_independent_check(monkeypatch, capsys):
    from experiments.forecast_hybrid import verify

    monkeypatch.setattr(verify.sys, "argv", ["verify.py"])
    assert verify.main() == 0
    assert "расхождений 0" in capsys.readouterr().out
    summary = json.loads((fh.OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["decision"]["verdict"] == "гибрид точнее, но выигрыш не прошёл критерии"
