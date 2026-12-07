"""Формулы передачи излишка на простых примерах и повторяемость расчёта."""

import filecmp
import json

import pytest

from experiments.transfer_h1 import run as tr, verify as tv

CONFIG = json.loads((tr.HERE / "config.json").read_text(encoding="utf-8"))


def case(stock, forecast, actual):
    return tr.outcome(stock, tr.transfer(stock, forecast), actual)


#      запас, прогноз, факт -> передача, пригодилось бы, передано свободного, оставлено, дефицит и без передачи
@pytest.mark.parametrize("given, expected", [
    ((10, 6, 5), (4, 0, 4, 1, 0)),   # прогноз выше факта: передача безопасна, часть свободного осталась
    ((10, 6, 8), (4, 2, 2, 0, 0)),   # прогноз ниже факта: часть переданного пригодилась бы
    ((10, 6, 0), (4, 0, 4, 6, 0)),   # нулевые продажи
    ((10, 0, 0), (10, 0, 10, 0, 0)), # нулевые продажи и нулевой прогноз
    ((5, 3, 8), (2, 2, 0, 0, 3)),    # запас ниже продаж: всё переданное нужно, дефицит 3 был бы и так
    ((5, 7, 8), (0, 0, 0, 0, 3)),    # прогноз выше запаса: передачи нет
    ((5, 0, 5), (5, 5, 0, 0, 0)),    # запас равен продажам
    ((0, 2, 1), (0, 0, 0, 0, 1)),    # пустой запас
    ((10, 4, 4), (6, 0, 6, 0, 0)),   # точный прогноз
])
def test_formulas_on_simple_cases(given, expected):
    o = case(*given)
    keys = ("transfer", "needed_for_sales", "transferred_spare", "spare_left", "shortage_anyway")
    assert tuple(o[k] for k in keys) == pytest.approx(expected)
    stock, forecast, actual = given
    total_shortage = max(actual - (stock - o["transfer"]), 0)
    assert total_shortage == pytest.approx(o["shortage_anyway"] + o["needed_for_sales"])
    assert o["transferred_spare"] + o["spare_left"] == pytest.approx(max(stock - actual, 0))


def row(actual, mean_7, base, model):
    return dict(store_id=1, product_id=1, date="d", actual=actual, mean_7=mean_7, FourWeekMean=base, C2=model,
                full=True, full_24h=True)


def test_same_stock_and_decision_ignores_actual_sales():
    first = tr.simulate([row(0.0, 2.0, 1.0, 1.5)], 1.5)[0]
    other = tr.simulate([row(9.0, 2.0, 1.0, 1.5)], 1.5)[0]
    for method, expected in (("FourWeekMean", 2.0), ("C2", 1.5)):
        assert first[method + "_outcome"]["transfer"] == other[method + "_outcome"]["transfer"] == expected
    assert first["stock"] == other["stock"] == 3.0


def test_aggregate_counts_excess_days_and_verdicts():
    rows = tr.simulate([row(8, 10, 6, 9), row(0, 10, 6, 9), row(5, 0, 1, 1)], 1.0)
    base, model = tr.aggregate(rows, "FourWeekMean", 1e-6), tr.aggregate(rows, "C2", 1e-6)
    assert (base["transfer"], base["needed_for_sales"], base["excess_days"], base["transfer_days"]) == (8, 2, 1, 2)
    assert base["excess_share"] == pytest.approx(1 / 3) and base["excess_share_of_transfer_days"] == 0.5
    assert base["shortage_anyway"] == 5 and base["zero_stock_days"] == 1
    result = tr.compare(base, model)  # C2 передаёт 1 + 1: нужного 0 вместо 2, свободного 2 вместо 6
    assert result["verdict"].startswith("компромисс: C2 меньше")
    assert result["spare_per_needed"] == pytest.approx(2.0)
    assert tr.compare(base, base)["verdict"] == "равно"
    better = dict(base, needed_for_sales=1, transferred_spare=7)
    assert tr.compare(base, better)["verdict"] == "C2 лучше по обоим"
    assert tr.compare(better, base)["verdict"] == "C2 хуже по обоим"


def test_volume_matching_uses_no_actuals():
    data = [row(8, 10, 6, 9), row(1, 10, 4, 5), row(3, 4, 2, 1)]
    one = tr.volume_matched(tr.simulate(data, 1.0), 1e-6)
    two = tr.volume_matched(tr.simulate([dict(r, actual=r["actual"] + 3) for r in data], 1.0), 1e-6)
    assert one["multiplier"] == two["multiplier"] and one["transfer"] == pytest.approx(1 + 5 + 3)
    # при нулевом прогнозе передачу нельзя уменьшить масштабированием
    assert tr.volume_matched(tr.simulate([row(1, 10, 0, 9)], 1.0), 1e-6) is None


def test_scenarios_fixed_runs_repeat_and_verify(tmp_path):
    assert CONFIG["stock_scenarios"] == [0.75, 1.0, 1.5]
    summary = tr.run(tr.HERE / "config.json", tmp_path / "one")
    tr.run(tr.HERE / "config.json", tmp_path / "two")
    names = sorted(f.name for f in (tmp_path / "one").iterdir())
    match, mismatch, failed = filecmp.cmpfiles(tmp_path / "one", tmp_path / "two", names, shallow=False)
    assert match == names and not mismatch and not failed
    assert [summary[p]["input_rows"] for p in tr.PERIODS] == [7000, 7000]
    assert tv.verify(tmp_path / "one") == []
    saved = json.loads((tmp_path / "two" / "summary.json").read_text())
    saved["public_test"]["scenarios"]["1.0"]["full"]["methods"]["C2"]["needed_for_sales"] += 1
    (tmp_path / "two" / "summary.json").write_text(json.dumps(saved))
    assert tv.verify(tmp_path / "two")


def test_changed_predictions_are_refused(tmp_path):
    config = json.loads(json.dumps(CONFIG))
    config["periods"]["public_test"]["sha256"] = "0" * 64
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SystemExit):
        tr.run(path, tmp_path / "out")
