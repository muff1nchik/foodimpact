"""Extract the fund screen data from the archived official FreshRetailNet evaluation."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "backend/experiments/results/freshretail-official-eval"
OUTPUT = ROOT / "frontend/src/data/freshretail-eval.json"
METHODS = ("FourWeekMean", "C2")
SERIES = ("actual", *METHODS)
EXAMPLE_COUNT = 5


def build_payload():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))["test"]
    groups = defaultdict(list)
    with (RESULTS / "predictions.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            groups[int(row["store_id"]), int(row["product_id"])].append(row)

    dates = sorted({row["date"] for rows in groups.values() for row in rows})
    if len(dates) != 7 or dates != sorted(summary["by_date"]):
        raise ValueError("Prediction dates differ from the seven days of the official test")

    methods = {}
    for method in METHODS:
        overall = summary["overall"][method]
        if overall["pairs"] != len(groups) or overall["predictions"] != sum(map(len, groups.values())):
            raise ValueError(f"{method} totals in summary.json differ from predictions.csv")
        methods[method] = {key: overall[key] for key in ("mae", "wape")}

    examples = []
    for (store_id, product_id), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["date"])
        if [row["date"] for row in rows] != dates or len({Decimal(row["actual"]) for row in rows}) < 2:
            continue
        examples.append({
            "storeId": store_id,
            "productId": product_id,
            "series": {key: [float(row[key]) for row in rows] for key in SERIES},
        })
        if len(examples) == EXAMPLE_COUNT:
            break

    if len(examples) != EXAMPLE_COUNT:
        raise ValueError(f"Expected {EXAMPLE_COUNT} complete pairs with varying actual sales")

    return {
        "dates": dates,
        "pairs": summary["overall"]["C2"]["pairs"],
        "predictionsPerMethod": summary["overall"]["C2"]["predictions"],
        "methods": methods,
        "maeRelativeDifferencePercent": summary["mae_relative_difference_percent"],
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the existing artifact without rewriting it")
    args = parser.parse_args()
    artifact = json.dumps(build_payload(), separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != artifact:
            parser.exit(1, f"{OUTPUT.relative_to(ROOT)} is outdated. Run python3 scripts/build_freshretail_screen.py.\n")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(artifact, encoding="utf-8")
    print(f"{OUTPUT.relative_to(ROOT)}: {len(artifact.encode('utf-8'))} bytes")


if __name__ == "__main__":
    main()
