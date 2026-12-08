"""Serve a single training trace on localhost. Requires only the Python standard library."""

import argparse
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ASSETS = Path(__file__).resolve().parent
STATIC = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css",
    ".js": "text/javascript",
    ".png": "image/png",
    ".json": "application/json",
    ".jsonl": "text/plain; charset=utf-8",
}
ARTIFACT = re.compile(
    r"evaluation\.png|(?:step|eval)-\d+/trials/[\w-]+/(?:result\.json|agent/(?:trajectory\.json|pips-agent\.jsonl|model-responses\.jsonl)|artifacts/board-trace/[\w-]+/[\w-]+\.png)"
)


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        request = urlsplit(self.path)
        if self.headers.get("Host") not in self.server.hosts:
            self.send_error(403)
            return
        self.server.last_request = time.monotonic()
        try:
            if request.path == "/events":
                # A byte cursor keeps polling cheap. A partial final line is retried next time.
                offset = int(parse_qs(request.query).get("after", ["0"])[0])
                if not 0 <= offset <= self.server.trace.stat().st_size:
                    self.send_error(400, "Invalid trace cursor")
                    return
                events = []
                with self.server.trace.open("rb") as stream:
                    stream.seek(offset)
                    for _ in range(128):
                        line = stream.readline()
                        if not line.endswith(b"\n"):
                            break
                        events.append(json.loads(line))
                        offset = stream.tell()
                payload = json.dumps({"events": events, "after": offset}).encode()
                self.headers_for("application/json", len(payload))
                self.wfile.write(payload)
                return
            if request.path in STATIC:
                path = ASSETS / STATIC[request.path]
            else:
                name = unquote(request.path.removeprefix("/artifact/"))
                root = self.server.trace.parent
                path = (root / name).resolve()
                if (
                    not request.path.startswith("/artifact/")
                    or not ARTIFACT.fullmatch(name)
                    or not path.is_relative_to(root)
                ):
                    self.send_error(404)
                    return
            with path.open("rb") as stream:
                self.headers_for(MIME[path.suffix], os.fstat(stream.fileno()).st_size)
                while chunk := stream.read(65536):
                    self.wfile.write(chunk)
        except FileNotFoundError:
            self.send_error(404)
        except (ValueError, OverflowError):
            self.send_error(400, "Invalid trace data or cursor")
        except (ConnectionResetError, BrokenPipeError):
            pass

    def headers_for(self, mime, size):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Path to training-trace.jsonl")
    parser.add_argument("--port", type=int, default=0, help="Port (default: any available port)")
    parser.add_argument("--follow-parent", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.trace.is_file():
        parser.error(f"Missing trace: {args.trace}")

    parent = os.getppid()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.trace = args.trace.resolve()
        server.hosts = {f"{host}:{server.server_port}" for host in ("localhost", "127.0.0.1")}
        server.last_request = time.monotonic()
        server.timeout = 2
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        # A trainer-launched viewer stays up while a tab is polling. Give a newly finished
        # job a grace period even if no one has opened the URL yet.
        parent_ended = None
        while True:
            server.handle_request()
            if args.follow_parent and os.getppid() != parent:
                parent_ended = parent_ended or time.monotonic()
                if time.monotonic() - max(parent_ended, server.last_request) > 300:
                    break


if __name__ == "__main__":
    main()
