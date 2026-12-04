"""Pemetaan error validasi Pydantic/FastAPI ke kode HTTP dan pesan berbahasa Indonesia.

Aturan kontrak:
  422 -> field wajib tidak dikirim
  400 -> nilai atau format tidak valid (angka negatif, teks di kolom angka, tanggal salah, JSON rusak, dll.)
  401 -> X-API-Key salah/tidak ada (hanya jika SERVICE_API_KEY diisi)
  503 -> layanan AI tidak tersedia dan allow_fallback=false
"""

import hmac
from typing import Any, Iterable, Mapping

_MESSAGES = {
    "missing": "wajib diisi",
    "greater_than_equal": "tidak boleh negatif",
    "float_parsing": "harus berupa angka",
    "float_type": "harus berupa angka",
    "int_parsing": "harus berupa bilangan bulat",
    "int_type": "harus berupa bilangan bulat",
    "int_from_float": "harus berupa bilangan bulat",
    "finite_number": "harus berupa angka yang valid (bukan NaN/tak hingga)",
    "string_type": "harus berupa teks",
    "bool_parsing": "harus berupa true atau false",
    "bool_type": "harus berupa true atau false",
    "list_type": "harus berupa daftar (array)",
    "dict_type": "harus berupa objek JSON",
    "model_attributes_type": "harus berupa objek JSON",
    "date_parsing": "format tanggal harus YYYY-MM-DD",
    "date_from_datetime_parsing": "format tanggal harus YYYY-MM-DD",
    "date_type": "format tanggal harus YYYY-MM-DD",
    "json_invalid": "format JSON tidak valid",
    "literal_error": "nilai tidak dikenal",
}


def _field_path(loc: Iterable[Any]) -> str:
    return ".".join(str(part) for part in loc if part != "body")


def _message(error: Mapping[str, Any]) -> str:
    error_type = error.get("type", "")
    ctx = error.get("ctx") or {}
    if error_type in ("too_short", "string_too_short"):
        min_length = ctx.get("min_length", 1)
        return "tidak boleh kosong" if min_length <= 1 else f"minimal {min_length}"
    if error_type == "too_long":
        return f"maksimal {ctx['max_length']} item" if "max_length" in ctx else "terlalu banyak"
    if error_type == "string_too_long":
        return (
            f"maksimal {ctx['max_length']} karakter" if "max_length" in ctx else "terlalu panjang"
        )
    if error_type in _MESSAGES:
        return _MESSAGES[error_type]
    # Validator buatan sendiri: pydantic memberi awalan "Value error, ".
    message = str(error.get("msg", "input tidak valid"))
    return message.removeprefix("Value error, ")


def format_errors(errors: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "field": _field_path(error.get("loc", ())),
            "message": _message(error),
            "type": str(error.get("type", "")),
        }
        for error in errors
    ]


def status_for(errors: Iterable[Mapping[str, Any]]) -> int:
    """422 hanya jika SEMUA masalahnya field yang tidak dikirim; selain itu 400."""
    types = [error.get("type") for error in errors]
    return 422 if types and all(t == "missing" for t in types) else 400


def validation_error_body(errors: list[Mapping[str, Any]]) -> dict[str, Any]:
    if status_for(errors) == 422:
        code, message = "FIELD_KURANG", "Ada field wajib yang belum dikirim."
    else:
        code, message = "INPUT_TIDAK_VALID", "Input tidak valid. Periksa detail di bawah."
    return {"error": {"code": code, "message": message, "details": format_errors(errors)}}


def simple_error_body(code: str, message: str, reason: str | None = None) -> dict[str, Any]:
    details = [{"message": reason, "type": "reason"}] if reason else []
    return {"error": {"code": code, "message": message, "details": details}}


def is_valid_api_key(provided: str | None, expected: str) -> bool:
    """Bandingkan kunci tanpa bocor lewat waktu respons."""
    if not provided:
        return False
    return hmac.compare_digest(provided.encode(), expected.encode())
