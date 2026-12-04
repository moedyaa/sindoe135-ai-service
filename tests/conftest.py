"""Fixture bersama: lingkungan bersih dan server palsu yang meniru API generatif."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ENV_VARS = [
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_TOKENS",
    "LLM_REASONING_EFFORT",
    "SUMMARY_CACHE_TTL_SECONDS",
    "SERVICE_API_KEY",
    "RESTOCK_CRITICAL_DAYS",
    "RESTOCK_WARNING_DAYS",
    "RESTOCK_ORDER_COVER_DAYS",
    "RESTOCK_SAFETY_DAYS",
]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Tes tidak boleh terpengaruh .env asli dan tidak boleh memanggil API sungguhan."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    from model.genai_summary import SUMMARY_CACHE

    SUMMARY_CACHE.clear()
    yield
    SUMMARY_CACHE.clear()


class LLMStub:
    """Server HTTP lokal yang meniru endpoint POST /v1/chat/completions."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.status = 200
        self.body = json.dumps({"choices": [{"message": {"content": "Ringkasan uji."}}]})
        self.delay = 0.0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 (nama diwajibkan http.server)
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                stub.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "json": json.loads(raw),
                    }
                )
                if stub.delay:
                    time.sleep(stub.delay)
                data = stub.body.encode()
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        class QuietServer(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):  # klien timeout = socket putus
                pass

        self.server = QuietServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1/"

    def start(self) -> "LLMStub":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def llm_stub():
    stub = LLMStub().start()
    yield stub
    stub.stop()
