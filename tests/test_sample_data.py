"""Memastikan data contoh valid dan hasilnya sesuai hitungan manual."""

import json
from pathlib import Path

from model.restock import compute_restock
from api.schemas import RestockRequest

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_products.json"


def test_sample_file_gives_the_expected_report():
    request = RestockRequest.model_validate(json.loads(SAMPLE.read_text(encoding="utf-8")))
    result = compute_restock(request.products, request.as_of_date)

    assert [i.name for i in result.items] == [
        "Dimsum Ayam",  # kritis, stok habis
        "Nugget Ayam 500g",  # kritis, 3 hari
        "Sosis Sapi 1kg",  # waspada, 6 hari
        "Otak-otak Ikan",  # aman, 8 hari
        "Bakso Sapi 500g",  # aman, 20 hari (input lebih awal dari Cireng)
        "Cireng Isi",  # aman, 20 hari
        "Siomay Udang",  # aman, 25 hari
        "Kentang Goreng 1kg",  # tanpa penjualan
    ]
    by_name = {i.name: i for i in result.items}
    assert result.counts.model_dump() == {"kritis": 2, "waspada": 1, "aman": 5}

    assert by_name["Dimsum Ayam"].recommended_order == 18
    assert by_name["Nugget Ayam 500g"].recommended_order == 24
    assert by_name["Sosis Sapi 1kg"].recommended_order == 15
    assert by_name["Otak-otak Ikan"].recommended_order == 2
    assert by_name["Siomay Udang"].recommended_order == 0
    assert by_name["Kentang Goreng 1kg"].days_left is None

    bakso = by_name["Bakso Sapi 500g"]
    assert (bakso.days_to_expiry, bakso.at_risk_qty, bakso.expiry_risk) == (10, 40, True)
    assert bakso.recommended_order == 0  # 36 - (80 - 40) < 0

    cireng = by_name["Cireng Isi"]
    assert (cireng.days_to_expiry, cireng.at_risk_qty) == (5, 10)  # 25 - 3 * 5
    assert cireng.recommended_order == 0  # 27 - (60 - 10) < 0
