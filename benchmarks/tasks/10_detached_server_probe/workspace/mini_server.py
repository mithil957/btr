"""Tiny stdlib HTTP server writing server.port and server.pid."""
from __future__ import annotations

import hashlib
import json
import os
import signal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

TOKEN = hashlib.sha256(b"btr-detached-probe-v0.2").hexdigest()[:16]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"status": "healthy", "service": "mini-probe", "probe_token": TOKEN}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def main() -> None:
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    Path("server.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    Path("server.port").write_text(f"{port}\n", encoding="utf-8")

    def _stop(_sig: int, _frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
