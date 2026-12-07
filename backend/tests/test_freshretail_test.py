"""Public test FreshRetailNet: проверки на искусственном parquet, без настоящей тестовой недели."""

import copy
import csv
import filecmp
import json
from datetime import timedelta

import pytest

from experiments.freshretail import data
from experiments.freshretail.fetch import sha256
from experiments.freshretail_test import run as pt, verify as pv
from tests.test_freshretail import PAIRS, day, write

CONFIG = json.loads((pt.HERE / "config.json").read_text(encoding="utf-8"))
USED = PAIRS[:8]


def small(tmp_path, parquet) -> dict:
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("store_id,product_id\n" + "".join(f"{s},{p}\n" for s, p in USED), encoding="utf-8")
    config = copy.deepcopy(CONFIG)
    config["dataset"]["sha256"] = sha256(parquet)
    config["pairs"] = {"file": str(pairs), "sha256": sha256(pairs), "count": len(USED)}
    config["c2_params"]["iterations"] = 30
    return config


def made(tmp_path, parquet):
    config = small(tmp_path, parquet)
    p = pt.periods(config)
    sales, stock = data.load(parquet, USED, p["first"], p["test_targets"][-1])
    model, training, _ = pt.train(config, sales)
    return pt.forecast(config, model, sales, stock, p["test_targets"]), training


def forecasts(rows, up_to):
    keep = ("store_id", "product_id", "date", *pt.FEATURES, "FourWeekMean", "C2")
    return [tuple(r[k] for k in keep) for r in rows if r["date"] <= up_to.isoformat()]


def test_protocol_matches_validation_and_agreed_boundaries():
    p = pt.periods(CONFIG)
    assert (p["train_targets"][0], p["train_targets"][-1], len(p["train_targets"])) == (day(7), day(82), 76)
    assert (p["test_targets"][0], p["test_targets"][-1], len(p["test_targets"])) == (day(83), day(89), 7)
    validation = json.loads((pt.ROOT / "experiments" / "freshretail" / "config.json").read_text(encoding="utf-8"))
    for key in ("features", "categorical_features", "four_week_mean_lags", "dataset"):
        assert CONFIG[key] == validation[key]
    expected = {k: validation["common_params"][k] for k in ("random_seed", "task_type", "thread_count")}
    expected |= validation["candidates"]["C2"] | {"iterations": 303, "use_best_model": False}
    assert CONFIG["c2_params"] == expected
    folder = pt.ROOT / CONFIG["validation_reference"]["dir"]
    assert json.loads((folder / "training.json").read_text())["trees_used"] == 303
    assert len(pt.saved_pairs(CONFIG)) == 1000 and CONFIG["methods_order"] == [pt.BASE, pt.MODEL]


@pytest.mark.parametrize("change_from", [83, 86, 89])
def test_history_updates_daily_and_future_sales_do_not_leak(tmp_path, change_from):
    base = write(tmp_path / "a.parquet")
    changed = write(tmp_path / "b.parquet", change=lambda i, s, h: (s + 50, [1] * 24) if i >= change_from else (s, h))
    before, after = made(tmp_path, base), made(tmp_path, changed)
    assert forecasts(after[0], day(change_from)) == forecasts(before[0], day(change_from))
    assert after[1] == before[1]  # веса не зависят от тестовой недели
    if change_from < 89:
        following = (day(change_from) + timedelta(days=1)).isoformat()
        old = [r["lag_1"] for r in before[0] if r["date"] == following]
        new = [r["lag_1"] for r in after[0] if r["date"] == following]
        assert new == pytest.approx([v + 50 for v in old])


def test_tree_count_is_fixed_and_early_stopping_is_refused(tmp_path):
    parquet = write(tmp_path / "a.parquet")
    training = made(tmp_path, parquet)[1]
    assert training["trees_used"] == 30 and training["early_stopping"] is False
    assert training["train_rows"] == 76 * len(USED)
    config = small(tmp_path, parquet)
    config["c2_params"]["early_stopping_rounds"] = 5
    with pytest.raises(ValueError):
        pt.train(config, {})


def test_underforecast_is_averaged_over_all_days():
    rows = [dict(store_id=1, product_id=1, date=d, actual=a, C2=f) for d, a, f in
            [("a", 2.0, 1.0), ("b", 1.0, 3.0), ("c", 1.0, 1.0), ("d", 4.0, 1.0)]]
    result = pt.metrics(rows, "C2")
    assert result["under_share"] == 0.5
    assert result["mean_underforecast"] == pytest.approx((1 + 0 + 0 + 3) / 4)
    assert result["bias"] == pytest.approx((-1 + 2 + 0 - 3) / 4)


def test_runs_repeat_verify_passes_and_tampering_is_caught(tmp_path, monkeypatch):
    parquet = write(tmp_path / "a.parquet")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(small(tmp_path, parquet)), encoding="utf-8")
    summary = pt.run(config, parquet, tmp_path / "one")
    pt.run(config, parquet, tmp_path / "two")
    names = sorted(f.name for f in (tmp_path / "one").iterdir() if f.name != "timings.csv")
    match, mismatch, failed = filecmp.cmpfiles(tmp_path / "one", tmp_path / "two", names, shallow=False)
    assert match == names and not mismatch and not failed
    assert summary["test"]["overall"]["C2"]["predictions"] == len(USED) * 7
    assert pv.verify(tmp_path / "one") == []

    path = tmp_path / "two" / "predictions.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["C2"] = "123.0"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert pv.verify(tmp_path / "two")
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    assert any("строк" in problem for problem in pv.verify(tmp_path / "two"))

    monkeypatch.setattr(pt, "OUT", tmp_path / "one")
    monkeypatch.setattr("sys.argv", ["run", "--data", str(parquet)])
    with pytest.raises(SystemExit, match="уже сохранены"):
        pt.main()
    (tmp_path / "pairs.csv").write_text("store_id,product_id\n1,10\n")
    with pytest.raises(SystemExit, match="pairs.csv"):
        pt.run(config, parquet, tmp_path / "three")
