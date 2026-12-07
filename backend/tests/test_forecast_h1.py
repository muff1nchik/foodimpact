import copy
import filecmp
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from app.forecast import SeasonalNaive
from experiments.forecast_h1 import model as h1
from experiments.forecast_h1.run import HERE, run, select, summarize

CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
START = date.fromisoformat(CONFIG["data"]["start_date"])


def day(index: int) -> date:
    return START + timedelta(days=index)


def small() -> dict:
    config = copy.deepcopy(CONFIG)
    config["data"]["seeds"] = [101, 102]
    config["common_params"]["iterations"] = 60
    return config


def test_data_spec_matches_first_pass_generator():
    base = json.loads((HERE.parent / "config.json").read_text(encoding="utf-8"))["forecast"]
    assert CONFIG["data"] == {k: base[k] for k in CONFIG["data"]}


def test_features_use_only_days_before_target():
    history = {day(i): i for i in range(30)}
    target = day(20)
    expected = [19, 13, 16.0, 0.0, target.weekday()]
    assert h1.features(history, target) == expected
    changed = {d: (v if d < target else 999) for d, v in history.items()}
    assert h1.features(changed, target) == expected
    assert h1.features({day(i): (0 if i % 2 else 5) for i in range(30)}, target)[3] == pytest.approx(4 / 7)


@pytest.mark.parametrize("change_from", [84, 90, 126])
def test_changing_future_sales_keeps_existing_forecasts(change_from):
    """Прогноз на день T строится по данным до T-1: факты с дня T и позже его не меняют."""
    config = small()
    histories = h1.build_histories(config["data"])
    changed = {k: {d: (v if d < day(change_from) else v + 500) for d, v in h.items()} for k, h in histories.items()}
    before, windows_before, _ = h1.evaluate(config, histories)
    after, windows_after, _ = h1.evaluate(config, changed)

    def forecasts(rows):
        return [(r["seed"], r["series"], r["date"], r["SeasonalNaive"], r["C1"], r["C2"])
                for r in rows if r["date"] <= day(change_from).isoformat()]

    assert forecasts(before) == forecasts(after) and forecasts(before)
    if change_from == 126:  # изменение внутри последнего окна не трогает ни одну модель
        assert windows_before == windows_after


def test_final_period_stays_closed(monkeypatch):
    config = small()
    expected = h1.evaluate(config, h1.build_histories(config["data"]))[:2]
    closed = day(config["data"]["final_period_start_day"])
    original = h1.generate_series
    monkeypatch.setattr(h1, "generate_series",
                        lambda *a: {d: (v if d < closed else 10_000) for d, v in original(*a).items()})
    histories = h1.build_histories(config["data"])
    assert max(max(h) for h in histories.values()) < closed
    assert h1.evaluate(config, histories)[:2] == expected
    config["validation"]["window_starts_day"] = [130]
    with pytest.raises(ValueError):
        h1.evaluate(config, histories)


def test_windows_are_chronological_and_baseline_is_one_step():
    config = small()
    histories = h1.build_histories(config["data"])
    predictions, windows, _ = h1.evaluate(config, histories)
    for w in windows:
        assert w["train_targets"][1] < w["early_stopping_targets"][0]
        assert w["early_stopping_targets"][1] < w["evaluation_targets"][0]
    assert len(predictions) == len(histories) * 4 * 14
    for r in predictions[::37]:
        history, target = histories[(r["seed"], r["series"])], date.fromisoformat(r["date"])
        assert r["SeasonalNaive"] == history[target - timedelta(days=7)] == SeasonalNaive().predict(history, target, target)
        assert r["lag_1"] == history[target - timedelta(days=1)]
    summary = summarize(config, predictions)
    assert summary["overall"]["C1"]["n"] == len(predictions)
    assert summary["by_series"]["no-demand"]["C2"]["wape"] is None
    assert not set(h1.FEATURES) & {"series", "seed", "store_id", "sku_id"}


def test_selection_rule():
    def overall(naive, c1, c2):
        return {"SeasonalNaive": {"mae": naive}, "C1": {"mae": c1}, "C2": {"mae": c2}}

    assert select(overall(2, 1.0, 1.0000001))["selected_catboost"] == "C2"
    assert select(overall(2, 0.9, 1.0))["validation_winner"] == "C1"
    assert select(overall(0.5, 0.9, 1.0))["validation_winner"] == "SeasonalNaive"


def test_two_runs_are_identical(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(small()), encoding="utf-8")
    run(path, tmp_path / "a")
    run(path, tmp_path / "b")
    names = sorted(p.name for p in (tmp_path / "a").iterdir() if p.name != "timings.csv")
    match, mismatch, errors = filecmp.cmpfiles(tmp_path / "a", tmp_path / "b", names, shallow=False)
    assert match == names and not mismatch and not errors
