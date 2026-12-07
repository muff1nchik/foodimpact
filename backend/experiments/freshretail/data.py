"""Чтение FreshRetailNet-50K: проверка календаря, выборка пар, загрузка без резервных дней."""

import hashlib
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

IDS = ["store_id", "product_id", "dt"]
VALUES = ["sale_amount", "stock_hour6_22_cnt", "hours_stock_status"]


class CalendarError(ValueError):
    pass


def check_calendar(path: Path, expected_days: int) -> dict:
    """Читает только идентификаторы и даты всех строк."""
    frame = pq.read_table(path, columns=IDS).to_pandas()
    nulls = int(frame.isna().sum().sum())
    dates = sorted(date.fromisoformat(d) for d in frame.dt.unique())
    gaps = sum((b - a).days != 1 for a, b in zip(dates, dates[1:]))
    duplicates = int(frame.duplicated(IDS).sum())
    sizes = frame.groupby(["store_id", "product_id"]).size()
    info = {
        "rows": len(frame),
        "pairs": len(sizes),
        "first_date": dates[0].isoformat(),
        "last_date": dates[-1].isoformat(),
        "unique_dates": len(dates),
        "calendar_gaps": gaps,
        "duplicate_pair_dates": duplicates,
        "pairs_without_all_dates": int((sizes != expected_days).sum()),
        "null_ids_or_dates": nulls,
    }
    if (len(dates) != expected_days or gaps or duplicates or nulls or info["pairs_without_all_dates"]):
        raise CalendarError(f"календарь отличается от ожидаемого: {info}")
    return info


def all_pairs(path: Path) -> list[tuple[int, int]]:
    frame = pq.read_table(path, columns=["store_id", "product_id"]).to_pandas().drop_duplicates()
    return [(int(s), int(p)) for s, p in zip(frame.store_id, frame.product_id)]


def pair_hash(seed: int, store: int, product: int) -> str:
    return hashlib.sha256(f"{seed}:{store}:{product}".encode()).hexdigest()


def sample_pairs(pairs: list[tuple[int, int]], size: int, seed: int) -> list[tuple[int, int, str]]:
    if size > len(pairs):
        raise ValueError("в данных меньше пар, чем требуется")
    ranked = sorted((pair_hash(seed, s, p), s, p) for s, p in set(pairs))
    return [(s, p, h) for h, s, p in ranked[:size]]


def load(path: Path, pairs: list[tuple[int, int]], first: date, last: date):
    """Продажи и наличие выбранных пар за first … last. Дни после last отбрасываются
    до преобразования в значения Python и в эксперимент не попадают."""
    keys = pa.array([s * 1_000_000 + p for s, p in pairs], pa.int64())
    sales = {pair: {} for pair in pairs}
    stock = {pair: {} for pair in pairs}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65_536, columns=IDS + VALUES):
        table = pa.Table.from_batches([batch])
        key = pc.add(pc.multiply(table["store_id"], 1_000_000), table["product_id"])
        table = table.filter(pc.and_(pc.is_in(key, value_set=keys),
                                     pc.less_equal(table["dt"], last.isoformat())))
        if not table.num_rows:
            continue
        for store, product, dt, sale, count, hours in zip(*(table[c].to_pylist() for c in IDS + VALUES)):
            day = date.fromisoformat(dt)
            if day < first:
                continue
            if day in sales[(store, product)]:
                raise CalendarError(f"повтор даты у пары {(store, product)}: {dt}")
            sales[(store, product)][day] = sale
            stock[(store, product)][day] = (count, int(sum(hours)))
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    for pair in pairs:
        if sorted(sales[pair]) != days:
            raise CalendarError(f"у пары {pair} не все дни периода")
        sales[pair] = {d: sales[pair][d] for d in days}
    return sales, stock
