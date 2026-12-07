"""Скачивание официального eval FreshRetailNet-50K на зафиксированной ревизии с проверкой sha256.

    uv run python -I experiments/freshretail/fetch.py          # train
    uv run python -I experiments/freshretail_eval/fetch.py     # eval

Датасет: Dingdong-Inc, лицензия CC BY 4.0.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import urllib.request

from experiments.freshretail.fetch import sha256

HERE = Path(__file__).resolve().parent


def eval_path(config: dict) -> Path:
    return ROOT / "data" / "freshretailnet" / config["dataset"]["revision"] / "eval" / "eval.parquet"


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    dataset, target = config["dataset"], eval_path(config)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/{dataset['eval_file']}"
        request = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                out.write(chunk)
        partial.rename(target)
    found = sha256(target)
    if found != dataset["eval_sha256"]:
        sys.exit(f"sha256 не совпал: {found}")
    print(f"OK {target}")


if __name__ == "__main__":
    main()
