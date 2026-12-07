"""Чтение сохранённой сводки эксперимента. Ничего не пересчитывает и не смешивает с планами."""

import json
import os
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "results" / "block2-pass1"
# Ключи в сохранённом config.json отсортированы, поэтому порядок показа задан здесь.
ORDER = ("normal", "low_budget", "zero_budget", "perishable_surplus", "more_households")


def load_comparison() -> dict | None:
    """None, если результатов нет или они неполные."""
    directory = Path(os.getenv("EXPERIMENT_DIR", DEFAULT_DIR))
    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        allocation, setup = summary["allocation"], config["allocation"]
        base = setup["households"] * setup["budget_kopecks_per_base_household"]
        scenarios = []
        applicable = [n for n, p in setup["scenarios"].items() if "not_applicable" not in p]
        for name in sorted(applicable, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n)):
            params = setup["scenarios"][name]
            rows = [r for r in allocation["table"] if r["scenario"] == name]
            if not rows:
                return None
            scenarios.append({
                "id": name,
                # Та же формула, что в experiments.scenarios.build_world.
                "budget_kopecks": base * params.get("budget_percent", 100) // 100,
                "strategies": [
                    {
                        "id": r["strategy"],
                        "runs": r["runs"],
                        "coverage_mean": r["coverage_mean"]["mean"],
                        "coverage_min_mean": r["coverage_min"]["mean"],
                        "spent_kopecks_mean": round(r["spent_kopecks"]["mean"]),
                        "violations": round(r["violations"]["mean"] * r["runs"]),
                    }
                    for r in rows
                ],
            })
        return {
            "name": config["name"],
            "data_origin": config["data_origin"],
            "seeds": len(setup["seeds"]),
            "scenarios": scenarios,
            "not_applicable": allocation["not_applicable"],
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None
