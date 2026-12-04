"""Konfigurasi dari environment variable (atau file .env).

Nilai dibaca saat fungsi dipanggil (bukan saat import) supaya mudah diuji,
dan nilai yang salah ketik langsung memberi pesan error yang jelas.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Nama model Gemini sering berganti. Salin nama persis dari Google AI Studio
# lalu isi LLM_MODEL di .env bila model ini sudah tidak tersedia.
DEFAULT_LLM_MODEL = "gemini-3.8-flash"


def _env_str(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} harus berupa angka, nilai saat ini: {raw!r}") from None


def _env_optional_int(name: str) -> int | None:
    raw = _env_str(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} harus berupa bilangan bulat, nilai saat ini: {raw!r}") from None


@dataclass(frozen=True)
class RestockConfig:
    """Aturan hitung restock. Semua angka adalah usulan awal untuk divalidasi ke pemilik UMKM."""

    critical_days: float = 3.0  # sisa hari <= ini  -> kritis
    warning_days: float = 7.0  # sisa hari <= ini  -> waspada
    order_cover_days: float = 7.0  # pesanan mingguan menutup kebutuhan sekian hari
    safety_days: float = 2.0  # cadangan (hari penjualan) untuk jaga-jaga telat kirim

    def __post_init__(self) -> None:
        if not 0 <= self.critical_days < self.warning_days:
            raise ValueError(
                "RESTOCK_CRITICAL_DAYS harus >= 0 dan lebih kecil dari RESTOCK_WARNING_DAYS"
            )
        if self.order_cover_days <= 0:
            raise ValueError("RESTOCK_ORDER_COVER_DAYS harus lebih besar dari 0")
        if self.safety_days < 0:
            raise ValueError("RESTOCK_SAFETY_DAYS tidak boleh negatif")


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = ""
    base_url: str = DEFAULT_LLM_BASE_URL
    model: str = DEFAULT_LLM_MODEL
    timeout: float = 20.0
    max_tokens: int | None = None  # kosong = tidak dikirim (tiap penyedia punya aturan sendiri)
    reasoning_effort: str | None = None  # kosong = tidak dikirim
    cache_ttl: int = 86400  # detik

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)


def get_restock_config() -> RestockConfig:
    defaults = RestockConfig()
    return RestockConfig(
        critical_days=_env_float("RESTOCK_CRITICAL_DAYS", defaults.critical_days),
        warning_days=_env_float("RESTOCK_WARNING_DAYS", defaults.warning_days),
        order_cover_days=_env_float("RESTOCK_ORDER_COVER_DAYS", defaults.order_cover_days),
        safety_days=_env_float("RESTOCK_SAFETY_DAYS", defaults.safety_days),
    )


def get_llm_config() -> LLMConfig:
    timeout = _env_float("LLM_TIMEOUT_SECONDS", 20.0)
    if timeout <= 0:
        raise ValueError("LLM_TIMEOUT_SECONDS harus lebih besar dari 0")
    ttl = _env_float("SUMMARY_CACHE_TTL_SECONDS", 86400)
    return LLMConfig(
        api_key=_env_str("LLM_API_KEY"),
        base_url=_env_str("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
        model=_env_str("LLM_MODEL", DEFAULT_LLM_MODEL),
        timeout=timeout,
        max_tokens=_env_optional_int("LLM_MAX_TOKENS"),
        reasoning_effort=_env_str("LLM_REASONING_EFFORT") or None,
        cache_ttl=int(max(ttl, 0)),
    )


def get_service_api_key() -> str:
    """Kunci rahasia layanan. Kosong = tanpa autentikasi (hanya untuk lokal)."""
    return _env_str("SERVICE_API_KEY")
