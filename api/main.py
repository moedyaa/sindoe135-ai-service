"""Aplikasi FastAPI. Jalankan: uvicorn api.main:app --reload  (dokumentasi: /docs)"""

import logging

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import __version__
from .config import get_llm_config, get_restock_config, get_service_api_key
from .errors import (
    is_valid_api_key,
    simple_error_body,
    status_for,
    validation_error_body,
)
from model.classifier import classify_daily_sales_products
from model.restock import compute_restock
from .schemas import (
    ClassifyRequest,
    ClassifyResponse,
    ErrorResponse,
    RestockRequest,
    RestockResponse,
    SummaryRequest,
    SummaryResponse,
)
from model.genai_summary import AIUnavailableError, generate_summary

logging.basicConfig(level=logging.INFO)

# Gagal cepat saat server start kalau isi .env salah ketik.
get_restock_config()
get_llm_config()


class UnauthorizedError(Exception):
    pass


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_service_api_key()
    if expected and not is_valid_api_key(x_api_key, expected):
        raise UnauthorizedError()


app = FastAPI(
    title="Sindoe135 AI Service",
    version=__version__,
    description=(
        "Layanan AI untuk Digitalisasi Pengelolaan Stok UMKM Frozen Food "
        "(Tim A26-CS220, Asah 2026). Dipanggil dari backend, bukan langsung dari browser."
    ),
)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    return JSONResponse(status_code=status_for(errors), content=validation_error_body(errors))


@app.exception_handler(UnauthorizedError)
async def handle_unauthorized(request: Request, exc: UnauthorizedError) -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content=simple_error_body("TIDAK_DIIZINKAN", "Header X-API-Key tidak ada atau salah."),
    )


@app.exception_handler(AIUnavailableError)
async def handle_ai_unavailable(request: Request, exc: AIUnavailableError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content=simple_error_body(
            "AI_TIDAK_TERSEDIA", "Layanan AI sedang tidak tersedia.", exc.reason
        ),
    )


@app.get("/health", tags=["Umum"])
def health() -> dict:
    return {"status": "ok", "version": __version__, "llm_configured": get_llm_config().enabled}


@app.post(
    "/recommend-restock",
    response_model=RestockResponse,
    tags=["Restock"],
    summary="Hitung status stok dan jumlah pesan yang disarankan",
    dependencies=[Depends(require_api_key)],
    responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def recommend_restock(body: RestockRequest) -> RestockResponse:
    return compute_restock(body.products, body.as_of_date)


@app.post(
    "/summary",
    response_model=SummaryResponse,
    tags=["Restock"],
    summary="Ringkasan saran restock dalam bahasa sederhana (AI, cadangan templat)",
    dependencies=[Depends(require_api_key)],
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def summary(body: SummaryRequest) -> SummaryResponse:
    return generate_summary(body)


@app.post(
    "/classify",
    response_model=ClassifyResponse,
    tags=["Klasifikasi"],
    summary="Klasifikasikan produk (Fast/Medium/Slow Moving + status Tidak bergerak & Data belum cukup)",
    dependencies=[Depends(require_api_key)],
    responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def classify(body: ClassifyRequest) -> ClassifyResponse:
    payload = [p.model_dump() for p in body.products]
    result = classify_daily_sales_products(payload, method=body.method)
    return ClassifyResponse(**result)
