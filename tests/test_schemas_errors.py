"""Tes validasi input dan pemetaan error ke kode HTTP (tanpa FastAPI)."""

import pytest
from pydantic import ValidationError

from api import errors
from api.schemas import RestockRequest, SummaryRequest


def product(**overrides):
    data = {"id": 1, "name": "Nugget", "stock": 10, "daily_sales": [1] * 14}
    data.update(overrides)
    return data


def validate(payload):
    with pytest.raises(ValidationError) as caught:
        RestockRequest.model_validate(payload)
    found = caught.value.errors()
    return errors.status_for(found), errors.format_errors(found)


def test_valid_request_accepts_int_and_string_ids():
    request = RestockRequest.model_validate(
        {"products": [product(id=1), product(id="SKU-2")], "as_of_date": "2026-11-23"}
    )
    assert [p.id for p in request.products] == [1, "SKU-2"]


def test_extra_fields_are_ignored():
    request = RestockRequest.model_validate({"products": [product(kategori="nugget")]})
    assert request.products[0].name == "Nugget"


def test_missing_required_field_is_422():
    data = product()
    del data["stock"]
    status, details = validate({"products": [data]})
    assert status == 422
    assert details[0]["field"] == "products.0.stock"
    assert details[0]["message"] == "wajib diisi"


def test_missing_products_is_422():
    status, details = validate({})
    assert status == 422
    assert details[0]["field"] == "products"


@pytest.mark.parametrize(
    ("overrides", "field", "message"),
    [
        ({"stock": -1}, "products.0.stock", "tidak boleh negatif"),
        ({"stock": "abc"}, "products.0.stock", "harus berupa angka"),
        ({"stock": float("nan")}, "products.0.stock", "angka yang valid"),
        ({"daily_sales": [1, -2, 3]}, "products.0.daily_sales.1", "tidak boleh negatif"),
        ({"daily_sales": [1] * 15}, "products.0.daily_sales", "maksimal 14 item"),
        ({"daily_sales": "banyak"}, "products.0.daily_sales", "daftar"),
        ({"name": "   "}, "products.0.name", "tidak boleh kosong"),
        ({"name": "x" * 121}, "products.0.name", "maksimal 120 karakter"),
        ({"expiry_date": "31-12-2026"}, "products.0.expiry_date", "YYYY-MM-DD"),
        ({"expiry_date": "bukan tanggal"}, "products.0.expiry_date", "YYYY-MM-DD"),
        ({"expiring_qty": 5}, "products.0", "hanya boleh diisi bersama expiry_date"),
        (
            {"expiry_date": "2026-12-01", "expiring_qty": 99},
            "products.0",
            "tidak boleh lebih besar dari stock",
        ),
    ],
)
def test_invalid_values_are_400(overrides, field, message):
    status, details = validate({"products": [product(**overrides)]})
    assert status == 400
    assert details[0]["field"] == field
    assert message in details[0]["message"]


def test_empty_product_list_is_400():
    status, details = validate({"products": []})
    assert status == 400
    assert details[0]["field"] == "products"
    assert details[0]["message"] == "tidak boleh kosong"


def test_products_must_be_a_list():
    status, _ = validate({"products": "nugget"})
    assert status == 400


def test_duplicate_ids_are_400_even_if_types_differ():
    status, details = validate({"products": [product(id=1), product(id="1")]})
    assert status == 400
    assert details[0]["field"] == "products"
    assert "duplikat" in details[0]["message"]


def test_mixed_missing_and_invalid_is_400():
    data = product(stock=-1)
    del data["name"]
    status, details = validate({"products": [data]})
    assert status == 400
    assert {d["type"] for d in details} == {"missing", "greater_than_equal"}


def test_too_many_products_is_400():
    status, details = validate({"products": [product(id=i) for i in range(501)]})
    assert status == 400
    assert "maksimal 500 item" in details[0]["message"]


# ------------------------------------------------------------ bentuk error FastAPI
def test_fastapi_style_errors_drop_the_body_prefix():
    fastapi_errors = [
        {"type": "missing", "loc": ("body", "products", 0, "stock"), "msg": "Field required"}
    ]
    assert errors.status_for(fastapi_errors) == 422
    body = errors.validation_error_body(fastapi_errors)
    assert body["error"]["code"] == "FIELD_KURANG"
    assert body["error"]["details"][0]["field"] == "products.0.stock"


def test_invalid_json_body_is_400():
    fastapi_errors = [{"type": "json_invalid", "loc": ("body", 1), "msg": "JSON decode error"}]
    assert errors.status_for(fastapi_errors) == 400
    body = errors.validation_error_body(fastapi_errors)
    assert body["error"]["code"] == "INPUT_TIDAK_VALID"
    assert body["error"]["details"][0]["message"] == "format JSON tidak valid"


def test_unknown_error_type_falls_back_to_pydantic_message():
    unknown = [{"type": "something_new", "loc": ("body", "x"), "msg": "Value error, pesan khusus"}]
    assert errors.format_errors(unknown)[0]["message"] == "pesan khusus"


def test_simple_error_body_shape():
    body = errors.simple_error_body("AI_TIDAK_TERSEDIA", "pesan", "timeout")
    assert body == {
        "error": {
            "code": "AI_TIDAK_TERSEDIA",
            "message": "pesan",
            "details": [{"message": "timeout", "type": "reason"}],
        }
    }
    assert errors.simple_error_body("X", "y")["error"]["details"] == []


@pytest.mark.parametrize(
    ("provided", "expected", "ok"),
    [("rahasia", "rahasia", True), ("salah", "rahasia", False), (None, "rahasia", False), ("", "rahasia", False)],
)
def test_api_key_check(provided, expected, ok):
    assert errors.is_valid_api_key(provided, expected) is ok


# ------------------------------------------------------------------ /summary
def test_summary_request_accepts_recommend_restock_items_as_is():
    request = SummaryRequest.model_validate(
        {
            "items": [
                {
                    "id": 1,
                    "name": "Nugget",
                    "stock": 12,
                    "avg_daily_sales": 4,  # field tambahan diabaikan
                    "days_left": 3,
                    "status": "kritis",
                    "recommended_order": 24,
                    "days_to_expiry": None,
                    "at_risk_qty": 0,
                    "expiry_risk": False,
                    "note": None,
                }
            ]
        }
    )
    assert request.allow_fallback is True
    assert request.items[0].recommended_order == 24


def test_summary_request_allows_empty_items_but_rejects_bad_status():
    assert SummaryRequest.model_validate({"items": []}).items == []
    with pytest.raises(ValidationError):
        SummaryRequest.model_validate(
            {"items": [{"id": 1, "name": "A", "stock": 1, "status": "genting", "recommended_order": 0}]}
        )
