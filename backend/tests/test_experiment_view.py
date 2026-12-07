import csv
import json
import statistics

from conftest import FUND, STORE, family

from app.experiment import DEFAULT_DIR


def test_values_match_raw_runs(client):
    data = client.get("/fund/experiment", headers=FUND).json()
    assert data["data_origin"] == "synthetic" and data["seeds"] == 30
    assert [s["id"] for s in data["scenarios"]] == [
        "normal", "low_budget", "zero_budget", "perishable_surplus", "more_households"]
    with (DEFAULT_DIR / "allocation_runs.csv").open(encoding="utf-8") as f:
        raw = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    for scenario in data["scenarios"]:
        assert [s["id"] for s in scenario["strategies"]] == ["even", "greedy", "fefo", "current"]
        for s in scenario["strategies"]:
            rows = [r for r in raw if (r["scenario"], r["strategy"]) == (scenario["id"], s["id"])]
            assert s["runs"] == len(rows) == 30
            assert {int(r["budget_kopecks"]) for r in rows} == {scenario["budget_kopecks"]}
            mean = lambda key: statistics.fmean(float(r[key]) for r in rows)
            assert abs(s["coverage_mean"] - mean("coverage_mean")) < 1e-5
            assert abs(s["coverage_min_mean"] - mean("coverage_min")) < 1e-5
            assert abs(s["spent_kopecks_mean"] - mean("spent_kopecks")) <= 0.5
            assert s["violations"] == sum(int(r["violations"]) for r in rows)


def test_missing_or_broken_results(client, monkeypatch, tmp_path):
    monkeypatch.setenv("EXPERIMENT_DIR", str(tmp_path))
    response = client.get("/fund/experiment", headers=FUND)
    assert response.status_code == 404 and response.json()["error"] == "experiment_unavailable"
    (tmp_path / "summary.json").write_text("{", encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({}), encoding="utf-8")
    assert client.get("/fund/experiment", headers=FUND).status_code == 404


def test_fund_only(client):
    for headers in (STORE, family(1)):
        assert client.get("/fund/experiment", headers=headers).status_code == 403
