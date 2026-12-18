from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


FEATURE_VERSION = "purchase-features-v1"
CLASS_THRESHOLD = 0.5
NUMERIC_FEATURES = ["price", "discount", "rrp_available"]
CATEGORICAL_FEATURES = ["color_code", "size_code", "product_group"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

Price = Annotated[float, Field(ge=0, le=10_000, allow_inf_nan=False)]
Code = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, max_length=32,
    pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._,+/-]*$",
)]


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    price: Price
    rrp: Price | None = None
    color_code: Code
    size_code: Code
    product_group: Code | None = None


def feature_row(item: PredictionInput) -> dict:
    return {
        "price": item.price,
        "discount": item.rrp - item.price if item.rrp is not None else 0.0,
        "rrp_available": int(item.rrp is not None),
        "color_code": item.color_code,
        "size_code": item.size_code,
        "product_group": item.product_group or "",
    }
