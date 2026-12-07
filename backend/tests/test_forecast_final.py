"""Проверки финального эксперимента. Прогоны идут на других seed (901, 902):
тесты не обучают и не оценивают модели на финальном периоде рядов протокола."""

import copy
import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from experiments.forecast_final import run as final
from experiments.forecast_h1 import model as h1

CONFIG = json.loads((final.HERE / "config.json").read_text(encoding="utf-8"))
VALIDATION = json.loads((Path(h1.__file__).parent / "config.json").read_text(encoding="utf-8"))
START = date.fromisoformat(CONFIG["data"]["start_date"])


def day(index: int) -> date:
    return START + timedelta(days=index)


def dry() -> dict:
    config = copy.deepcopy(CONFIG)
    config["data"]["seeds"] = [901, 902]
    config["common_params"]["iterations"] = 60
    return config


def test_model_and_data_are_frozen_from_validation():
    assert CONFIG["candidates"] == {"C2": VALIDATION["candidates"]["C2"]}
    for key in ("data", "features", "categorical_features", "common_params", "analysis_slices"):
        assert CONFIG[key] == VALIDATION[key], key
    assert CONFIG["controls"]["FourWeekMean"]["lags_days"] == [7, 14, 21, 28]


def test_four_week_mean_reproduces_reviewed_validation_value():
    """Цифра из ревью Codex на 1400 точках проверки; финальный период здесь обрезан."""
    histories = h1.build_histories(VALIDATION["data"])
    errors = [
        abs(final.four_week_mean(history, day(i), [7, 14, 21, 28]) - history[day(i)])
        for history in histories.values()
        for i in range(84, 140)
    ]
    assert len(errors) == 1400 and round(sum(errors) / len(errors), 4) == 1.3987


def test_windows_cover_final_period_and_second_uses_first():
    predictions, windows, _ = final.predict(dry())
    assert [w["evaluation_targets"] for w in windows] == [
        [day(140).isoformat(), day(153).isoformat()], [day(154).isoformat(), day(167).isoformat()]]
    assert windows[0]["early_stopping_targets"] == [day(126).isoformat(), day(139).isoformat()]
    assert windows[1]["early_stopping_targets"] == [day(140).isoformat(), day(153).isoformat()]
    assert windows[1]["train_targets"][1] == day(139).isoformat()
    assert len(predictions) == 2 * 5 * 28


@pytest.mark.parametrize("change_from", [140, 147, 154, 160])
def test_future_sales_do_not_change_earlier_forecasts(monkeypatch, change_from):
    expected = final.predict(dry())[0]
    original = h1.generate_series
    monkeypatch.setattr(h1, "generate_series", lambda *a: {
        d: (v if d < day(change_from) else v + 500) for d, v in original(*a).items()})
    changed = final.predict(dry())[0]

    def forecasts(rows):
        return [(r["seed"], r["series"], r["date"], *[r[m] for m in final.MODELS])
                for r in rows if r["date"] <= day(change_from).isoformat()]

    assert forecasts(changed) == forecasts(expected) and forecasts(expected)


def test_incomplete_windows_are_rejected():
    config = dry()
    config["validation"]["window_starts_day"] = [140]
    with pytest.raises(ValueError):
        final.open_final_period(config)


def test_diagnostics_and_comparison():
    predictions = final.predict(dry())[0]
    summary = final.summarize(dry(), predictions)
    rare = summary["slices"]["rare_series"]["positive_actual_days"]["all_windows"]
    assert rare["AlwaysZero"]["bias"] < 0 and rare["AlwaysZero"]["wape"] == 1.0
    assert "AlwaysZero" not in summary["overall"]
    zero = summary["slices"]["zero_series"]["all_days"]["all_windows"]
    assert zero["C2"]["wape"] is None
    for baseline, c in summary["c2_versus"].items():
        expected = summary["overall"]["C2"]["mae"] - summary["overall"][baseline]["mae"]
        assert c["mae_delta"] == pytest.approx(expected, abs=2e-6)
        assert sum(c["cells"].values()) == 2 * 5 * 2


def test_saved_results_are_never_overwritten(monkeypatch, tmp_path):
    (tmp_path / "predictions.csv").write_text("x", encoding="utf-8")
    monkeypatch.setattr(final, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run"])
    monkeypatch.setattr(final, "run", lambda *_: pytest.fail("не должен запускаться"))
    with pytest.raises(SystemExit):
        final.main()
