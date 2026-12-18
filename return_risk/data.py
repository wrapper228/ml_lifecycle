import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

from .features import PredictionInput


DATA_VERSION = "orders-sample-v1"
EVAL_VERSION = "may-2015-v1"
TRAIN_START = date(2014, 5, 1)
TEST_START = date(2015, 5, 1)
TEST_END = date(2015, 6, 1)
SAMPLE_MODULUS = 50
SEED = 0
SOURCE_FIELDS = {"orderID", "orderDate", "returnQuantity", "price", "rrp", "colorCode", "sizeCode", "productGroup"}
MISSING = {"", "na", "n/a", "nan", "none", "null"}


def _optional(value: str) -> str | None:
    cleaned = value.strip()
    return cleaned if cleaned.casefold() not in MISSING else None


def load_sample(path: Path) -> dict:
    train = []
    test = []
    rejected = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        orders = csv.DictReader(handle, delimiter=";")
        missing = SOURCE_FIELDS.difference(orders.fieldnames or [])
        if missing:
            raise ValueError(f"Missing data columns: {', '.join(sorted(missing))}")
        for source in orders:
            order_id = source["orderID"]
            if not order_id:
                rejected += 1
                continue
            sample_key = hashlib.sha256(order_id.encode()).digest()[:8]
            if int.from_bytes(sample_key, "big") % SAMPLE_MODULUS:
                continue
            try:
                order_date = date.fromisoformat(source["orderDate"])
                if not TRAIN_START <= order_date < TEST_END:
                    continue
                retail_price = _optional(source["rrp"])
                item = PredictionInput(
                    price=float(source["price"]),
                    rrp=float(retail_price) if retail_price is not None else None,
                    color_code=source["colorCode"],
                    size_code=source["sizeCode"],
                    product_group=_optional(source["productGroup"]),
                )
                target = int(int(source["returnQuantity"]) > 0)
            except (ValueError, TypeError, AttributeError):
                rejected += 1
                continue

            split = "train" if order_date < TEST_START else "test"
            rows = train if split == "train" else test
            rows.append({
                "id": f"{split}-{len(rows) + 1:05d}",
                "input": item.model_dump(),
                "target": target,
            })

    if len({row["target"] for row in train}) != 2:
        raise ValueError("Training sample must contain both classes")
    counts = Counter(row["target"] for row in test)
    if any(counts[label] < 6 for label in (0, 1)):
        raise ValueError("Test sample must contain at least six rows of each class")
    return {"train": train, "test": test, "rejected_rows": rejected}


def load_contract(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    if not 8 <= len(cases) <= 20 or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Contract must have 8–20 cases with unique IDs")
    if {case["expected_status"] for case in cases} != {200, 422}:
        raise ValueError("Contract must cover suitable and invalid inputs")
    return cases
