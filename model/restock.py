"""Logika rekomendasi restock. Fungsi murni tanpa FastAPI, jadi mudah diuji.

Rumus (semua angka bisa diubah lewat .env, lihat config.py):

    rata2_harian = jumlah penjualan / banyak hari yang dikirim (maks. 14)
    sisa_hari    = stok / rata2_harian               (tanpa penjualan -> tidak dihitung)
    status       = kritis (<= 3 hari) | waspada (<= 7 hari) | aman

    Risiko kedaluwarsa (barang yang memakai tanggal terdekat dianggap dijual
    habis lebih dulu, dan harus terjual SEBELUM hari kedaluwarsa):
        berisiko = max(0, barang_kedaluwarsa - rata2_harian * hari_menuju_ED)
    Stok yang bisa dipakai = stok - berisiko

    pesan = max(0, ceil(rata2_harian * (7 + 2) - stok_yang_bisa_dipakai))
"""

import math
from datetime import date, datetime, timedelta, timezone
from typing import Sequence

from api.config import RestockConfig, get_restock_config
from api.schemas import (
    ProductIn,
    RestockItem,
    RestockResponse,
    RestockRules,
    Status,
    StatusCounts,
)

WIB = timezone(timedelta(hours=7))
_SEVERITY = {"kritis": 0, "waspada": 1, "aman": 2}


def today_wib() -> date:
    return datetime.now(WIB).date()


def tidy(value: float) -> int | float:
    """12.0 -> 12, 3.456 -> 3.46 (biar JSON rapi)."""
    rounded = round(value, 2)
    return int(rounded) if float(rounded).is_integer() else rounded


def ceil_safe(value: float) -> int:
    """ceil yang kebal galat floating point (3.0000000000000004 -> 3)."""
    return math.ceil(round(value, 6))


def floor_safe(value: float) -> int:
    return math.floor(round(value, 6))


def average_daily_sales(daily_sales: Sequence[float]) -> float:
    if not daily_sales:
        return 0.0
    return sum(daily_sales) / len(daily_sales)


def classify(days_left: float | None, cfg: RestockConfig) -> Status:
    if days_left is None:  # tidak ada penjualan -> stok tidak sedang menipis
        return "aman"
    if days_left <= cfg.critical_days:
        return "kritis"
    if days_left <= cfg.warning_days:
        return "waspada"
    return "aman"


def _expiry_note(days_to_expiry: int, at_risk: int) -> str | None:
    if at_risk <= 0:
        return None
    if days_to_expiry < 0:
        return f"Tanggal kedaluwarsa sudah lewat; {at_risk} unit perlu diperiksa dan disisihkan."
    if days_to_expiry == 0:
        return f"{at_risk} unit kedaluwarsa hari ini dan diperkirakan tidak terjual."
    return (
        f"{at_risk} unit diperkirakan tidak terjual sebelum kedaluwarsa "
        f"({days_to_expiry} hari lagi)."
    )


def evaluate_product(product: ProductIn, today: date, cfg: RestockConfig) -> RestockItem:
    notes: list[str] = []

    avg = average_daily_sales(product.daily_sales)
    if avg > 0:
        days_left: float | None = round(product.stock / avg, 1)
    else:
        days_left = None
        notes.append("Tidak ada penjualan pada periode ini, sehingga saran pesan 0.")

    days_to_expiry: int | None = None
    at_risk = 0
    if product.expiry_date is not None:
        days_to_expiry = (product.expiry_date - today).days
        expiring = product.stock if product.expiring_qty is None else product.expiring_qty
        sellable_before_expiry = avg * max(days_to_expiry, 0)
        at_risk = floor_safe(max(0.0, expiring - sellable_before_expiry))
        expiry_note = _expiry_note(days_to_expiry, at_risk)
        if expiry_note:
            notes.append(expiry_note)

    usable_stock = max(0.0, product.stock - at_risk)
    target_stock = avg * (cfg.order_cover_days + cfg.safety_days)
    recommended_order = max(0, ceil_safe(target_stock - usable_stock))

    return RestockItem(
        id=product.id,
        name=product.name,
        stock=tidy(product.stock),
        avg_daily_sales=tidy(avg),
        days_left=None if days_left is None else tidy(days_left),
        status=classify(days_left, cfg),
        recommended_order=recommended_order,
        days_to_expiry=days_to_expiry,
        at_risk_qty=at_risk,
        expiry_risk=at_risk > 0,
        note=" ".join(notes) or None,
    )


def compute_restock(
    products: Sequence[ProductIn],
    as_of_date: date | None = None,
    cfg: RestockConfig | None = None,
) -> RestockResponse:
    cfg = cfg or get_restock_config()
    today = as_of_date or today_wib()

    items = [evaluate_product(p, today, cfg) for p in products]
    # sorted() stabil: produk dengan prioritas sama tetap berurutan seperti input.
    items.sort(
        key=lambda i: (_SEVERITY[i.status], math.inf if i.days_left is None else i.days_left)
    )

    counts = StatusCounts(
        kritis=sum(i.status == "kritis" for i in items),
        waspada=sum(i.status == "waspada" for i in items),
        aman=sum(i.status == "aman" for i in items),
    )
    rules = RestockRules(
        critical_days=tidy(cfg.critical_days),
        warning_days=tidy(cfg.warning_days),
        order_cover_days=tidy(cfg.order_cover_days),
        safety_days=tidy(cfg.safety_days),
    )
    return RestockResponse(as_of_date=today, counts=counts, rules=rules, items=items)
