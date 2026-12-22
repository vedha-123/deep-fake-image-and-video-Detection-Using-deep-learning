"""Loopback-only test proxy that correlates staging API requests without secrets."""

import argparse
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import requests


class CorrelationProxy(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, upstream: str, test_run_id: str):
        super().__init__(address, handler)
        self.upstream = upstream.rstrip("/")
        self.test_run_id = test_run_id
        self.action_id = "unassigned"
        self.events: list[dict[str, object]] = []
        self.state_lock = threading.Lock()


class CorrelationProxyHandler(BaseHTTPRequestHandler):
    server: CorrelationProxy
    allowed_routes = {
        ("GET", "/api/auth/me"),
        ("GET", "/api/history"),
        ("GET", "/api/metrics"),
        ("GET", "/api/models"),
        ("POST", "/api/auth/register"),
        ("POST", "/api/auth/login"),
        ("POST", "/api/auth/logout"),
    }

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/__test/events":
            with self.server.state_lock:
                payload = json.dumps(self.server.events).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self._forward()

    def do_POST(self) -> None:
        if self.path == "/__test/action":
            self._set_action()
            return
        self._forward()

    def do_DELETE(self) -> None:
        self._forward()

    def _set_action(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1024:
            self.send_error(413)
            return
        try:
            payload = json.loads(self.rfile.read(length))
            action_id = payload["test_action_id"]
        except (json.JSONDecodeError, KeyError, TypeError):
            self.send_error(400)
            return
        if not isinstance(action_id, str) or not action_id or len(action_id) > 128:
            self.send_error(400)
            return
        with self.server.state_lock:
            self.server.action_id = action_id
        self.send_response(204)
        self.end_headers()

    def _forward(self) -> None:
        request_path = self.path
        route = urlsplit(request_path).path
        with self.server.state_lock:
            action_id = self.server.action_id

        if (self.command.upper(), route) not in self.allowed_routes:
            self._record(route, 403, action_id)
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        body_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(body_length) if body_length else None
        forward_headers = {
            name: self.headers[name]
            for name in ("Accept", "Content-Type", "Cookie", "Idempotency-Key")
            if self.headers.get(name) is not None
        }

        try:
            upstream_response = requests.request(
                self.command,
                f"{self.server.upstream}{request_path}",
                data=body,
                headers=forward_headers,
                timeout=300,
            )
        except requests.RequestException:
            self._record(route, 502, action_id)
            self.send_response(502)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self._record(route, upstream_response.status_code, action_id)
        response_body = upstream_response.content
        self.send_response(upstream_response.status_code)
        for header in ("Content-Type", "Set-Cookie", "Retry-After"):
            if header in upstream_response.headers:
                self.send_header(header, upstream_response.headers[header])
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def _record(self, route: str, status: int, action_id: str) -> None:
        event = {
            "test_run_id": self.server.test_run_id,
            "test_action_id": action_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": self.command.upper(),
            "api_route": route,
            "response_status": status,
        }
        with self.server.state_lock:
            self.server.events.append(event)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--test-run-id", required=True)
    args = parser.parse_args()
    server = CorrelationProxy(
        (args.host, args.port),
        CorrelationProxyHandler,
        args.upstream,
        args.test_run_id,
    )
    print(
        f"Test-only correlation proxy listening on {args.host}:{args.port}; "
        f"run_id={args.test_run_id}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
