from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_SALES_DAYS = 14
MAX_PRODUCTS = 500
MAX_SUMMARY_ITEMS = 200

Status = Literal["kritis", "waspada", "aman"]
MovementCategory = Literal[
    "Fast Moving",
    "Medium Moving",
    "Slow Moving",
    "Tidak bergerak",
    "Data belum cukup",
]
ClassifyMethod = Literal["kmeans", "threshold"]
ProductId = int | str
Quantity = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Number = int | float


class ProductIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: ProductId
    name: str = Field(min_length=1, max_length=120)
    stock: Quantity
    daily_sales: list[Quantity] = Field(default_factory=list, max_length=MAX_SALES_DAYS)
    expiry_date: date | None = None
    expiring_qty: Quantity | None = None

    @model_validator(mode="after")
    def _check_expiry_fields(self) -> "ProductIn":
        if self.expiring_qty is not None:
            if self.expiry_date is None:
                raise ValueError("expiring_qty hanya boleh diisi bersama expiry_date")
            if self.expiring_qty > self.stock:
                raise ValueError("expiring_qty tidak boleh lebih besar dari stock")
        return self


class RestockRequest(BaseModel):
    products: list[ProductIn] = Field(min_length=1, max_length=MAX_PRODUCTS)
    as_of_date: date | None = None

    @field_validator("products")
    @classmethod
    def _unique_ids(cls, products: list[ProductIn]) -> list[ProductIn]:
        seen: set[str] = set()
        duplicates: list[str] = []
        for product in products:
            key = str(product.id)
            if key in seen and key not in duplicates:
                duplicates.append(key)
            seen.add(key)
        if duplicates:
            raise ValueError(f"id produk duplikat: {', '.join(duplicates)}")
        return products


class RestockItem(BaseModel):
    id: ProductId
    name: str
    stock: Number
    avg_daily_sales: Number
    days_left: Number | None
    status: Status
    recommended_order: int
    days_to_expiry: int | None
    at_risk_qty: int
    expiry_risk: bool
    note: str | None = None


class StatusCounts(BaseModel):
    kritis: int
    waspada: int
    aman: int


class RestockRules(BaseModel):
    critical_days: Number
    warning_days: Number
    order_cover_days: Number
    safety_days: Number


class RestockResponse(BaseModel):
    as_of_date: date
    counts: StatusCounts
    rules: RestockRules
    items: list[RestockItem]


class SummaryItem(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    id: ProductId
    name: str = Field(min_length=1, max_length=120)
    status: Status
    stock: Quantity
    days_left: Quantity | None = None
    recommended_order: int = Field(ge=0)
    expiry_risk: bool = False
    at_risk_qty: Quantity = 0
    days_to_expiry: int | None = None


class SummaryRequest(BaseModel):
    items: list[SummaryItem] = Field(max_length=MAX_SUMMARY_ITEMS)
    allow_fallback: bool = True


class SummaryResponse(BaseModel):
    summary: str
    source: Literal["ai", "template"]
    cached: bool = False
    fallback_reason: str | None = None


class ClassifyRequest(BaseModel):
    products: list[ProductIn] = Field(min_length=1, max_length=MAX_PRODUCTS)
    method: ClassifyMethod = "kmeans"

    @field_validator("products")
    @classmethod
    def _unique_ids(cls, products: list[ProductIn]) -> list[ProductIn]:
        seen: set[str] = set()
        duplicates: list[str] = []
        for product in products:
            key = str(product.id)
            if key in seen and key not in duplicates:
                duplicates.append(key)
            seen.add(key)
        if duplicates:
            raise ValueError(f"id produk duplikat: {', '.join(duplicates)}")
        return products


class ClassifyItem(BaseModel):
    id: ProductId
    name: str
    stock: Number
    total_sold: Number
    avg_daily_sales: Number
    avg_weekly_sales: Number
    active_sales_days: int
    sales_day_ratio: Number
    sales_cv: Number
    stock_turnover: Number
    category: MovementCategory
    reason: str


class ClassifyCounts(BaseModel):
    fast_moving: int
    medium_moving: int
    slow_moving: int
    non_moving: int
    insufficient_data: int


class ClassifyResponse(BaseModel):
    method: ClassifyMethod
    counts: ClassifyCounts
    items: list[ClassifyItem]


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str
    type: str | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody
