"""Tes logika restock. Angka yang diharapkan dihitung manual, bukan dari rumus yang sama."""

from datetime import date

import pytest

from api.config import RestockConfig, get_restock_config
from model.restock import (
    average_daily_sales,
    ceil_safe,
    compute_restock,
    evaluate_product,
    floor_safe,
    tidy,
    today_wib,
)
from api.schemas import ProductIn

TODAY = date(2026, 11, 23)


def make(**overrides) -> ProductIn:
    data = {"id": 1, "name": "Produk Uji", "stock": 0, "daily_sales": []}
    data.update(overrides)
    return ProductIn(**data)


def run(cfg=None, **overrides):
    return evaluate_product(make(**overrides), TODAY, cfg or RestockConfig())


# ----------------------------------------------------------------- data normal
def test_normal_product():
    item = run(stock=12, daily_sales=[4] * 14)
    assert item.avg_daily_sales == 4
    assert item.days_left == 3
    assert item.status == "kritis"
    assert item.recommended_order == 24  # 4 * (7 + 2) - 12
    assert item.expiry_risk is False
    assert item.note is None


def test_stock_far_above_target_needs_no_order():
    item = run(stock=100, daily_sales=[4] * 14)
    assert item.days_left == 25
    assert item.status == "aman"
    assert item.recommended_order == 0


def test_aman_product_below_weekly_target_still_gets_small_order():
    item = run(stock=16, daily_sales=[2] * 14)  # 8 hari, target 18 unit
    assert item.status == "aman"
    assert item.recommended_order == 2


# ------------------------------------------------------------- batas status
@pytest.mark.parametrize(
    ("stock", "days_left", "status"),
    [
        (0, 0, "kritis"),
        (12, 3, "kritis"),  # tepat 3 hari
        (12.4, 3.1, "waspada"),
        (28, 7, "waspada"),  # tepat 7 hari
        (28.4, 7.1, "aman"),
    ],
)
def test_status_boundaries(stock, days_left, status):
    item = run(stock=stock, daily_sales=[4] * 14)
    assert item.days_left == days_left
    assert item.status == status


# -------------------------------------------------------------- kasus tepi
def test_zero_stock_with_sales_is_critical_and_orders_full_target():
    item = run(stock=0, daily_sales=[4] * 14)
    assert item.days_left == 0
    assert item.status == "kritis"
    assert item.recommended_order == 36


@pytest.mark.parametrize("sales", [[0] * 14, []])
def test_no_sales_means_no_days_left_and_no_order(sales):
    item = run(stock=20, daily_sales=sales)
    assert item.days_left is None
    assert item.status == "aman"
    assert item.recommended_order == 0
    assert "Tidak ada penjualan" in item.note


def test_short_history_averages_over_days_given():
    assert average_daily_sales([6, 6]) == 6
    assert average_daily_sales([10]) == 10
    assert average_daily_sales([]) == 0


def test_fractional_quantities_are_supported():
    item = run(stock=2.5, daily_sales=[0.5] * 14)  # 5 hari, target 4.5
    assert item.days_left == 5
    assert item.status == "waspada"
    assert item.recommended_order == 2  # ceil(4.5 - 2.5) = 2


# ------------------------------------------------------------- kedaluwarsa
def test_expiry_risk_reduces_usable_stock_and_raises_order():
    # stok 40, jual 4/hari, kedaluwarsa 5 hari lagi -> hanya 20 yang sempat terjual
    item = run(stock=40, daily_sales=[4] * 14, expiry_date=date(2026, 11, 28))
    assert item.days_to_expiry == 5
    assert item.at_risk_qty == 20
    assert item.expiry_risk is True
    assert item.recommended_order == 16  # 36 - (40 - 20)
    assert "20 unit" in item.note
    assert "5 hari lagi" in item.note


def test_expiring_qty_limits_the_risk_to_that_batch():
    item = run(
        stock=100,
        daily_sales=[4] * 14,
        expiry_date=date(2026, 11, 28),
        expiring_qty=30,
    )
    assert item.at_risk_qty == 10  # 30 - 4 * 5
    assert item.recommended_order == 0  # 36 - 90 < 0


def test_far_expiry_means_no_risk():
    item = run(stock=20, daily_sales=[4] * 14, expiry_date=date(2026, 12, 3))
    assert item.days_to_expiry == 10
    assert item.at_risk_qty == 0
    assert item.expiry_risk is False
    assert item.note is None


def test_already_expired_flags_everything():
    item = run(stock=10, daily_sales=[4] * 14, expiry_date=date(2026, 11, 22))
    assert item.days_to_expiry == -1
    assert item.at_risk_qty == 10
    assert item.expiry_risk is True
    assert item.recommended_order == 36
    assert "sudah lewat" in item.note


def test_expires_today_flags_everything():
    item = run(stock=10, daily_sales=[4] * 14, expiry_date=TODAY)
    assert item.days_to_expiry == 0
    assert item.at_risk_qty == 10
    assert "hari ini" in item.note


def test_expiry_with_no_sales_flags_all_expiring_stock():
    item = run(stock=20, daily_sales=[0] * 14, expiry_date=date(2026, 12, 23))
    assert item.at_risk_qty == 20
    assert item.recommended_order == 0


# ------------------------------------------------------------- pembulatan
def test_ceil_and_floor_ignore_floating_point_noise():
    assert ceil_safe(3.0000000000000004) == 3
    assert ceil_safe(3.2) == 4
    assert ceil_safe(-0.4) == 0
    assert floor_safe(2.9999999999) == 3
    assert floor_safe(2.4) == 2


def test_float_noise_does_not_inflate_the_order():
    # Rata-rata 0,6/hari x 10 hari = tepat 6 unit. Di komputer hasilnya 6.000000000000001,
    # dan ceil biasa akan membulatkannya menjadi 7.
    cfg = RestockConfig(order_cover_days=10, safety_days=0)
    item = run(cfg=cfg, stock=0, daily_sales=[0.1, 1.1])
    assert item.recommended_order == 6


def test_tidy_numbers():
    assert tidy(12.0) == 12 and isinstance(tidy(12.0), int)
    assert tidy(3.456) == 3.46


# ----------------------------------------------------------- konfigurasi
def test_custom_rules_change_the_result():
    cfg = RestockConfig(critical_days=2, warning_days=5, order_cover_days=10, safety_days=0)
    assert run(cfg=cfg, stock=0, daily_sales=[3] * 14).recommended_order == 30
    # 6 hari: waspada dengan aturan bawaan (<= 7), tetapi aman dengan aturan kustom (> 5).
    assert run(stock=18, daily_sales=[3] * 14).status == "waspada"
    assert run(cfg=cfg, stock=18, daily_sales=[3] * 14).status == "aman"


def test_invalid_rules_are_rejected():
    with pytest.raises(ValueError):
        RestockConfig(critical_days=7, warning_days=3)
    with pytest.raises(ValueError):
        RestockConfig(order_cover_days=0)
    with pytest.raises(ValueError):
        RestockConfig(safety_days=-1)


def test_rules_can_be_overridden_by_environment(monkeypatch):
    monkeypatch.setenv("RESTOCK_CRITICAL_DAYS", "2")
    monkeypatch.setenv("RESTOCK_SAFETY_DAYS", "1.5")
    cfg = get_restock_config()
    assert cfg.critical_days == 2
    assert cfg.safety_days == 1.5
    assert cfg.warning_days == 7  # tidak diubah


def test_typo_in_environment_fails_with_clear_message(monkeypatch):
    monkeypatch.setenv("RESTOCK_WARNING_DAYS", "tujuh")
    with pytest.raises(ValueError, match="RESTOCK_WARNING_DAYS"):
        get_restock_config()


# ------------------------------------------------------------ gabungan
def test_compute_restock_sorts_by_urgency_and_counts():
    products = [
        make(id="a", name="Aman Jauh", stock=100, daily_sales=[1] * 14),
        make(id="b", name="Waspada", stock=20, daily_sales=[4] * 14),
        make(id="c", name="Kritis Kosong", stock=0, daily_sales=[2] * 14),
        make(id="d", name="Tanpa Penjualan", stock=5, daily_sales=[0] * 14),
        make(id="e", name="Kritis Tipis", stock=4, daily_sales=[2] * 14),
    ]
    result = compute_restock(products, TODAY)
    assert [i.id for i in result.items] == ["c", "e", "b", "a", "d"]
    assert result.counts.model_dump() == {"kritis": 2, "waspada": 1, "aman": 2}
    assert result.as_of_date == TODAY
    assert result.rules.critical_days == 3


def test_compute_restock_defaults_to_today_in_wib():
    result = compute_restock([make(stock=1, daily_sales=[1] * 14)])
    assert result.as_of_date == today_wib()
