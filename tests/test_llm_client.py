"""Tes klien API generatif terhadap server HTTP lokal palsu (tanpa internet)."""

import json
import socket

import pytest

from api.config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, LLMConfig, get_llm_config
from api.llm import LLMClient, LLMError


def make_client(stub, **overrides):
    values = {"api_key": "kunci-rahasia", "base_url": stub.base_url, "model": "model-uji", "timeout": 2}
    values.update(overrides)
    return LLMClient(LLMConfig(**values))


def test_successful_call_sends_openai_style_request(llm_stub):
    llm_stub.body = json.dumps({"choices": [{"message": {"content": "  Halo pemilik toko.  "}}]})
    text = make_client(llm_stub).chat("aturan sistem", "data pengguna")

    assert text == "Halo pemilik toko."
    request = llm_stub.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["authorization"] == "Bearer kunci-rahasia"
    body = request["json"]
    assert body["model"] == "model-uji"
    assert body["messages"] == [
        {"role": "system", "content": "aturan sistem"},
        {"role": "user", "content": "data pengguna"},
    ]
    # Parameter opsional tidak dikirim kalau tidak diisi.
    assert "max_tokens" not in body
    assert "reasoning_effort" not in body


def test_optional_parameters_are_sent_when_configured(llm_stub):
    make_client(llm_stub, max_tokens=256, reasoning_effort="low").chat("s", "u")
    body = llm_stub.requests[0]["json"]
    assert body["max_tokens"] == 256
    assert body["reasoning_effort"] == "low"


def test_base_url_without_trailing_slash_works(llm_stub):
    make_client(llm_stub, base_url=llm_stub.base_url.rstrip("/")).chat("s", "u")
    assert llm_stub.requests[0]["path"] == "/v1/chat/completions"


@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_http_errors_become_reasons(llm_stub, status):
    llm_stub.status = status
    llm_stub.body = json.dumps({"error": {"message": "rahasia penyedia"}})
    with pytest.raises(LLMError) as caught:
        make_client(llm_stub).chat("s", "u")
    assert caught.value.reason == f"http_{status}"
    assert "rahasia" not in str(caught.value)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("bukan json", "bad_response"),
        (json.dumps({"choices": []}), "bad_response"),
        (json.dumps({"hasil": "x"}), "bad_response"),
        (json.dumps({"choices": [{"message": {"content": None}}]}), "empty_response"),
        (json.dumps({"choices": [{"message": {"content": "   "}}]}), "empty_response"),
    ],
)
def test_malformed_responses(llm_stub, body, reason):
    llm_stub.body = body
    with pytest.raises(LLMError) as caught:
        make_client(llm_stub).chat("s", "u")
    assert caught.value.reason == reason


def test_timeout(llm_stub):
    llm_stub.delay = 1.5
    with pytest.raises(LLMError) as caught:
        make_client(llm_stub, timeout=0.3).chat("s", "u")
    assert caught.value.reason == "timeout"


def test_connection_refused():
    with socket.socket() as sock:  # ambil port yang pasti tidak dipakai
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = LLMClient(
        LLMConfig(api_key="k", base_url=f"http://127.0.0.1:{port}/v1/", model="m", timeout=10)
    )
    with pytest.raises(LLMError) as caught:
        client.chat("s", "u")
    assert caught.value.reason == "connection_error"


# ----------------------------------------------------------------- konfigurasi
def test_llm_defaults_point_to_gemini_and_are_disabled_without_key():
    cfg = get_llm_config()
    assert cfg.base_url == DEFAULT_LLM_BASE_URL
    assert cfg.model == DEFAULT_LLM_MODEL
    assert cfg.enabled is False


def test_llm_config_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "abc")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "model-hermes")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("LLM_MAX_TOKENS", "300")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("SUMMARY_CACHE_TTL_SECONDS", "3600")
    cfg = get_llm_config()
    assert cfg.enabled is True
    assert (cfg.base_url, cfg.model, cfg.timeout) == ("https://openrouter.ai/api/v1", "model-hermes", 5)
    assert (cfg.max_tokens, cfg.reasoning_effort, cfg.cache_ttl) == (300, "low", 3600)


@pytest.mark.parametrize(
    ("name", "value"),
    [("LLM_TIMEOUT_SECONDS", "cepat"), ("LLM_TIMEOUT_SECONDS", "0"), ("LLM_MAX_TOKENS", "banyak")],
)
def test_bad_llm_environment_values_fail_clearly(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        get_llm_config()
