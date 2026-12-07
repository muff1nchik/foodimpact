"""Скачивание train-части FreshRetailNet-50K на зафиксированной ревизии с проверкой sha256.

    uv run python -I experiments/freshretail/fetch.py

Официальный eval не скачивается. Датасет: Dingdong-Inc, лицензия CC BY 4.0.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def data_path(config: dict) -> Path:
    return ROOT / "data" / "freshretailnet" / config["dataset"]["revision"] / "train.parquet"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    dataset, target = config["dataset"], data_path(config)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/{dataset['file']}"
        request = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                out.write(chunk)
        partial.rename(target)
    found = sha256(target)
    if found != dataset["sha256"]:
        sys.exit(f"sha256 не совпал: {found}")
    print(f"OK {target}")


if __name__ == "__main__":
    main()
