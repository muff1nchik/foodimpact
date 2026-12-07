"""История наличия: признаки без дня D, пропуски, кодирование MLP, формулы передачи, рабочие точки, сквозная сборка."""

import json
import math
import random
from datetime import date, timedelta

import numpy as np
import pytest

from experiments.availability import run as av
from experiments.transfer_h1.run import outcome
from experiments.transfer_margin import run as tm

CONFIG = json.loads((av.HERE / "config.json").read_text(encoding="utf-8"))
D = date(2024, 6, 19)


class Recorder(dict):
    """Запоминает, какие дни читались."""

    def __init__(self, *a):
        super().__init__(*a)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)


def history(first=date(2024, 6, 1), last=date(2024, 6, 25), seed=1):
    rng = random.Random(seed)
    n = (last - first).days + 1
    sales = {first + timedelta(days=i): rng.uniform(0, 3) for i in range(n)}
    cnt = {first + timedelta(days=i): rng.choice([0, 0, 3, 16]) for i in range(n)}
    return sales, cnt


def test_features_read_only_days_before_target():
    sales, cnt = history()
    s, c = Recorder(sales), Recorder(cnt)
    av.row(s, c, D, True)
    assert s.read and c.read
    assert max(s.read | c.read) == D - timedelta(days=1)
    assert min(s.read | c.read) == D - timedelta(days=7)


def test_availability_of_day_d_does_not_change_features():
    sales, cnt = history()
    before = av.row(sales, cnt, D, True)
    for later in range(0, 7):  # день D и всё после него
        changed_sales, changed_cnt = dict(sales), dict(cnt)
        changed_sales[D + timedelta(days=later)] = 99.0
        changed_cnt[D + timedelta(days=later)] = 16 - (cnt[D + timedelta(days=later)] or 0)
        assert av.row(changed_sales, changed_cnt, D, True) == before
    changed = dict(cnt)
    changed[D - timedelta(days=1)] = 7
    assert av.row(sales, changed, D, True)[5] == 7.0


def test_build_uses_day_d_only_as_target():
    sales, cnt = history()
    stock = {(1, 2): {d: (v, v) for d, v in cnt.items()}}
    x, y, keys = av.build({(1, 2): sales}, stock, [(1, 2)], [D, D + timedelta(days=1)], True)
    assert y == [sales[D], sales[D + timedelta(days=1)]] and keys == [((1, 2), D), ((1, 2), D + timedelta(days=1))]
    stock[(1, 2)][D] = (16, 24)
    sales2 = dict(sales, **{})
    sales2[D] = 50.0
    x2, y2, _ = av.build({(1, 2): sales2}, stock, [(1, 2)], [D], True)
    assert x2[0] == x[0] and y2 == [50.0]


def test_availability_definitions():
    cnt = {D - timedelta(days=i): v for i, v in zip(range(1, 8), [4, 0, 16, 0, 0, 2, 0])}
    lag, share, full = av.availability_features(cnt, D)
    assert lag == 4.0
    assert share == pytest.approx((4 + 16 + 2) / (16 * 7))
    assert full == 4.0


def test_missing_availability_is_explicit():
    cnt = {D - timedelta(days=i): v for i, v in zip(range(1, 8), [None, 0, 16, None, 0, None, None])}
    lag, share, full = av.availability_features(cnt, D)
    assert math.isnan(lag)
    assert share == pytest.approx(16 / (16 * 3))  # только известные дни
    assert full == 2.0
    lag, share, full = av.availability_features({}, D)
    assert math.isnan(lag) and math.isnan(share) and full == 0.0


def test_encoder_uses_training_statistics_and_imputes():
    train = [[1, 2, 3, 0.1, 0, math.nan, 0.5, 7], [3, 2, 5, 0.3, 6, 2.0, 0.1, 5]]
    encode = av.Encoder(train)
    out = encode(train)
    assert out.shape == (2, 7 + 7)
    assert out[0, 4] == pytest.approx(0.0)  # NaN → среднее обучающих (2,0) → 0 после стандартизации
    later = encode([[5, 2, 3, 0.1, 3, math.nan, 0.5, 7]])
    assert later[0, 0] == pytest.approx((5 - 2) / 1)
    assert later[0, 7:].tolist() == [0, 0, 0, 1, 0, 0, 0]


def test_mlp_is_deterministic_for_a_seed():
    rng = random.Random(3)
    x = [[rng.uniform(0, 3) for _ in range(4)] + [rng.randrange(7)] for _ in range(300)]
    y = [r[0] + 0.5 * r[1] for r in x]
    a, ea = av.mlp_fit(CONFIG, x, y, 42, 3)
    b, eb = av.mlp_fit(CONFIG, x, y, 42, 3)
    c, ec = av.mlp_fit(CONFIG, x, y, 7, 3)
    assert np.array_equal(a.predict(ea(x)), b.predict(eb(x)))
    assert not np.array_equal(a.predict(ea(x)), c.predict(ec(x)))


def test_vector_formulas_match_transfer_margin_and_transfer_h1():
    rng = random.Random(5)
    for q in (-0.2, 0.0, 0.3, 0.9):
        s = np.array([rng.uniform(0, 5) for _ in range(200)])
        f = np.array([rng.uniform(0, 4) for _ in range(200)])
        a = np.array([rng.choice([0.0, rng.uniform(0, 6)]) for _ in range(200)])
        got = av.vector_outcomes(s, f, a, q)
        for i in range(200):
            proposed = tm.transfer(s[i], f[i], tm.margin(f[i], q, "relative"))
            ref = outcome(s[i], proposed, a[i])
            for key in ("transfer", "needed_for_sales", "transferred_spare", "spare"):
                assert got[key][i] == pytest.approx(ref[key], abs=1e-12)


@pytest.mark.parametrize("stock, forecast, q, actual, expected", [
    (10, 6, -1.0, 5, (4, 0, 4, 5)),     # без буфера, прогноз выше факта
    (10, 6, -1.0, 8, (4, 2, 2, 2)),     # без буфера, недопрогноз: 2 нужных изъято
    (10, 6, 1 / 3, 8, (2, 0, 2, 2)),    # буфер 2 закрыл недопрогноз
    (5, 6, 0.0, 3, (0, 0, 0, 2)),       # прогноз выше остатка — передачи нет
])
def test_totals_formulas(stock, forecast, q, actual, expected):
    r = {"mean_7": stock, "mean_fixed": stock, "F": forecast, "actual": actual}
    t = av.totals([r], "F", "rolling_7d", 1.0, q)
    assert (t["transfer"], t["needed_for_sales"], t["transferred_spare"], t["spare"]) == pytest.approx(expected)
    assert t["captured_share"] == (pytest.approx(expected[2] / expected[3]) if expected[3] else None)


def synthetic(columns, pairs=12, seed=0):
    rng = random.Random(seed)
    rows = []
    for p in range(pairs):
        level = rng.uniform(0.5, 3)
        for i in range(14):
            d = date(2024, 6, 19) + timedelta(days=i)
            actual = max(level + rng.gauss(0, 0.7), 0.0)
            r = dict(week="public_test_week" if i < 7 else "official_eval_week", store_id=p, product_id=1,
                     date=d.isoformat(), actual=round(actual, 6), mean_7=level, mean_fixed=level,
                     stock_hour6_22_cnt=rng.choice([0, 0, 0, 5]))
            for j, c in enumerate(columns):
                r[c] = round(max(level + rng.gauss(0, 0.4 + 0.05 * (j % 4)), 0.0), 6)
            rows.append(r)
    return rows


def test_operating_point_is_closest_share_on_validation():
    validation = synthetic(av.columns(CONFIG), pairs=40, seed=1)
    cal = av.operating_points(CONFIG, validation)
    main = cal["points"]["rolling_7d×1.5"]
    full = [r for r in validation if r["stock_hour6_22_cnt"] == 0]
    for c, point in main["variants"].items():
        s, f, a = av.arrays(full, c, "rolling_7d", 1.5)
        shares = {t: av.share(av.vector_outcomes(s, f, a, cal["quantiles"][c][f"{t:.2f}"])) for t in av.tau_grid()}
        best = min(abs(v - main["target_share"]) for v in shares.values())
        assert abs(point["validation_share"] - main["target_share"]) == pytest.approx(best)
        assert point["tau"] == min(t for t, v in shares.items() if abs(abs(v - main["target_share"]) - best) < 1e-15)
    assert main["variants"]["C2"]["tau"] == pytest.approx(0.70) or main["variants"]["C2"]["validation_share"] == pytest.approx(main["target_share"])


def test_quantiles_use_only_full_availability_rows_and_positive_forecasts():
    rows = [dict(actual=2.0, F=1.0, stock_hour6_22_cnt=0), dict(actual=0.0, F=0.0, stock_hour6_22_cnt=0),
            dict(actual=9.0, F=1.0, stock_hour6_22_cnt=3), dict(actual=1.0, F=2.0, stock_hour6_22_cnt=0)]
    q = av.quantiles(rows, "F", [0.5])
    assert q["0.50"] == pytest.approx((1.0 + -0.5) / 2)


def test_whole_evaluation_and_report_on_synthetic_rows():
    cols = av.columns(CONFIG)
    validation, test = synthetic(cols, 40, 1), synthetic(cols, 30, 2)
    acc = av.accuracy(CONFIG, test)
    cal = av.operating_points(CONFIG, validation)
    sim = av.transfer_results(CONFIG, test, cal)
    verdicts = av.transfer_verdicts(CONFIG, sim)
    res = {"sizes": {"C2": {"trees": 303}, "C2+avail": {"trees": 290}, "MLP": {"epochs": 20}, "MLP+avail": {"epochs": 25}},
           "reproduction": {"w": {"max_abs_difference": 0.0}}, "missing": {"training_pairs": 0, "heldout_pairs": 0}}
    text = av.render(CONFIG, res, acc, cal, sim, verdicts, {"config_sha256": "0" * 64, "saved_at": "t", "pairs_sha256": "1" * 64})
    assert "Остатки и передачи смоделированы" in text and "Лидер по MAE" in text
    assert set(verdicts) == {"C2+avail_vs_C2", "MLP+avail_vs_MLP", "transfer_leader"}
    # Сводные суммы передачи совпадают с суммой по строкам.
    main = sim["rolling_7d×1.5"]["tables"]
    full = [r for r in test if r["stock_hour6_22_cnt"] == 0]
    point = cal["points"]["rolling_7d×1.5"]["variants"]["C2"]
    assert main["full|both|C2|R2"]["needed_for_sales"] == pytest.approx(
        sum(outcome(1.5 * r["mean_7"], tm.transfer(1.5 * r["mean_7"], r["C2"], tm.margin(r["C2"], point["q"], "relative")),
                    r["actual"])["needed_for_sales"] for r in full))
    comps = sim["rolling_7d×1.5"]["comparisons"]
    assert len(comps) == 6  # все пары из четырёх вариантов


def test_protocol_locked_before_pairs_and_pairs_are_new():
    lock = json.loads((av.ROOT / CONFIG["heldout_pairs"]["lock"]).read_text(encoding="utf-8"))
    assert lock["config_sha256"] == av.sha256(av.HERE / "config.json")
    training, heldout, _ = av.pairs_of(CONFIG)
    assert len(set(heldout)) == 1000 and not set(heldout) & set(training)
    assert CONFIG["features"]["availability"] == ["oos_hours_lag_1", "oos_share_7", "full_days_7"]
    assert CONFIG["seeds"] == {"main": 42, "spread": [7, 2024], "use": CONFIG["seeds"]["use"]}


def test_saved_result_passes_independent_check(monkeypatch, capsys):
    from experiments.availability import verify

    monkeypatch.setattr(verify.sys, "argv", ["verify.py"])
    assert verify.main() == 0
    assert "расхождений 0" in capsys.readouterr().out
    tuning = json.loads((av.OUT / "tuning.json").read_text(encoding="utf-8"))
    assert all("seconds" not in v for v in tuning["sizes"].values())  # время не попадает в файлы с контрольными суммами
    assert tuning["sizes"]["C2"]["trees"] == 303


def test_scenario_change_flag_is_builtin_bool_when_categories_match():
    """Регрессия: при одинаковых категориях «changes» был numpy.bool_, и запись JSON падала."""
    labels = ["C2+avail_vs_C2", "MLP+avail_vs_MLP", "MLP_vs_C2", "MLP+avail_vs_C2+avail", "C2+avail_vs_MLP", "MLP+avail_vs_C2"]
    same = {"comparable": True, "risk_reduced": False, "needed_difference": -1.0,
            "needed_ci95": {"low": -2.0, "high": 1.0}}
    needed = {"C2": 10.0, "C2+avail": 9.0, "MLP": 8.0, "MLP+avail": 7.0}
    tables = {f"full|both|{c}|R2": {"needed_for_sales": v} for c, v in needed.items()}
    sim = {key: {"comparisons": {label: dict(same) for label in labels}, "tables": tables}
           for key in ("rolling_7d×1.5", "fixed_period×1")}
    verdicts = av.transfer_verdicts(CONFIG, sim)
    for label in ("C2+avail_vs_C2", "MLP+avail_vs_MLP"):
        assert verdicts[label]["main"] == verdicts[label]["alternative"] == "снижение не доказано"
        assert type(verdicts[label]["changes"]) is bool and verdicts[label]["changes"] is False
    assert type(verdicts["transfer_leader"]["stable"]) is bool
    json.dumps(verdicts)  # падало: Object of type bool is not JSON serializable
