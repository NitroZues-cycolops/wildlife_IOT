"""
WSGI entrypoint for PythonAnywhere deployment.

Uses a lightweight, single-threaded WSGI-to-ASGI bridge (no background threads)
so FastAPI runs reliably inside PythonAnywhere's uWSGI workers, with embedded
CPU-only TFLite inference.
"""

import asyncio
import os
import sys
from http import HTTPStatus

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

os.environ.setdefault("ML_MODE", "embedded")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from main import app, init_db  # noqa: E402

init_db()


def _build_scope(environ: dict) -> dict:
    headers = []
    if environ.get("CONTENT_TYPE"):
        headers.append((b"content-type", environ["CONTENT_TYPE"].encode("latin-1")))
    if environ.get("CONTENT_LENGTH"):
        headers.append((b"content-length", environ["CONTENT_LENGTH"].encode("latin-1")))
    for key, value in environ.items():
        if key.startswith("HTTP_"):
            name = key[5:].replace("_", "-").lower().encode("latin-1")
            headers.append((name, value.encode("latin-1")))

    path = environ.get("PATH_INFO", "/")
    query = environ.get("QUERY_STRING", "").encode("latin-1")
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": environ.get("SERVER_PROTOCOL", "HTTP/1.1").split("/")[-1],
        "method": environ.get("REQUEST_METHOD", "GET"),
        "scheme": environ.get("wsgi.url_scheme", "https"),
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": query,
        "root_path": environ.get("SCRIPT_NAME", ""),
        "headers": headers,
        "server": (
            environ.get("SERVER_NAME", "localhost"),
            int(environ.get("SERVER_PORT", "80")),
        ),
    }


def application(environ, start_response):
    scope = _build_scope(environ)

    try:
        content_length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        content_length = 0
    body_bytes = environ["wsgi.input"].read(content_length) if content_length > 0 else b""

    request_sent = False
    status_code = 500
    response_headers = []
    response_chunks = []

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code, response_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            response_headers = [
                (k.decode("latin-1"), v.decode("latin-1"))
                for k, v in message.get("headers", [])
            ]
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                response_chunks.append(chunk)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(app(scope, receive, send))
    finally:
        loop.close()

    try:
        reason = HTTPStatus(status_code).phrase
    except ValueError:
        reason = "OK"
    start_response(f"{status_code} {reason}", response_headers)
    return response_chunks
