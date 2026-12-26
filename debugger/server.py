"""Serve a live JSONL trace or the published Pips results using only the standard library."""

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
EVENTS_PER_POLL = 128
PARENT_EXIT_GRACE_SECONDS = 300

# The browser may request these trial artifacts, never arbitrary files under the job.
ARTIFACT = re.compile(
    r"evaluation\.png|(?:step|eval)-\d+/trials/[\w-]+/"
    r"(?:result\.json|agent/(?:trajectory\.json|pips-agent\.jsonl|model-responses\.jsonl)"
    r"|artifacts/board-trace/[\w-]+/[\w-]+\.png)"
)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def published_step(step, update, metrics, scores, puzzles):
    """Include only the puzzles played in this batch or evaluation."""
    return dict(
        event="published_step",
        step=step,
        metrics=metrics,
        policy_version=update,
        scores=scores,
        boards={name: puzzles[name] for name in scores},
    )


def published_events(root: Path):
    """Combine the saved scores and board manifests into events the debugger understands."""
    training = root / "training"
    evaluation = root / "evaluation"
    config = json.loads((evaluation / "config.json").read_text())
    config.update(evaluation_only=False, published=True)
    yield dict(event="run_started", config=config)

    manifest = root.parent / "dataset/boards"
    puzzles = {
        row["name"]: row["board"]
        for split in ("train", "test")
        for row in read_rows(manifest / f"{split}.jsonl")
    }
    example = read_rows(training / "example.jsonl")
    scores = {row["step"]: row["boards"] for row in read_rows(training / "scores.jsonl")}
    for row in read_rows(training / "metrics.jsonl"):
        step = row.pop("step")
        row.pop("boards")
        update = row["train/optimizer_updates"]
        yield published_step(step, update, row, scores[step], puzzles)
        if step == 1:
            # Only this step has a public turn-by-turn replay.
            yield from example

    summary = {"updates": update, "batches": step}
    for row in read_rows(evaluation / "verified-evaluations.jsonl"):
        update = row["update"]
        yield published_step(f"eval-{update:03d}", update, row["metrics"], row["boards"], puzzles)
    yield dict(event="run_finished", summary=summary)


def read_event_page(trace: Path, offset: int) -> bytes:
    """Use a byte cursor so polling does not rescan earlier games."""
    events = []
    with trace.open("rb") as stream:
        stream.seek(offset)
        for _ in range(EVENTS_PER_POLL):
            line = stream.readline()
            if not line.endswith(b"\n"):
                # A writer may still be appending this event. Retry it on the next poll.
                break
            events.append(json.loads(line))
            offset = stream.tell()
    return json.dumps({"events": events, "after": offset}).encode()


class DebuggerHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        request = urlsplit(self.path)
        if self.headers.get("Host") not in self.server.hosts:
            self.send_error(403)
            return
        self.server.last_request = time.monotonic()
        try:
            if request.path == "/events":
                self.send_events(request.query)
            else:
                self.send_asset(request.path)
        except FileNotFoundError:
            self.send_error(404)
        except (ValueError, OverflowError):
            self.send_error(400, "Invalid trace data or cursor")
        except (ConnectionResetError, BrokenPipeError):
            pass

    def send_events(self, query: str) -> None:
        """Published results load once. Live traces resume from the last complete line."""
        payload = self.server.published
        if payload is None:
            offset = int(parse_qs(query).get("after", ["0"])[0])
            if not 0 <= offset <= self.server.trace.stat().st_size:
                self.send_error(400, "Invalid trace cursor")
                return
            payload = read_event_page(self.server.trace, offset)
        self.headers_for("application/json", len(payload))
        self.wfile.write(payload)

    def send_asset(self, request_path: str) -> None:
        if request_path in STATIC:
            path = ASSETS / STATIC[request_path]
        else:
            name = unquote(request_path.removeprefix("/artifact/"))
            root = self.server.trace.parent
            path = (root / name).resolve()
            if (
                not request_path.startswith("/artifact/")
                or not ARTIFACT.fullmatch(name)
                or not path.is_relative_to(root)
            ):
                self.send_error(404)
                return
        with path.open("rb") as stream:
            self.headers_for(MIME[path.suffix], os.fstat(stream.fileno()).st_size)
            while chunk := stream.read(65536):
                self.wfile.write(chunk)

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
    parser.add_argument(
        "trace", type=Path, help="Path to training-trace.jsonl or the published results directory"
    )
    parser.add_argument("--port", type=int, default=0, help="Port (default: any available port)")
    parser.add_argument("--follow-parent", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.trace.is_file() and not (args.trace / "training/metrics.jsonl").is_file():
        parser.error(f"Missing trace: {args.trace}")

    parent = os.getppid()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DebuggerHandler) as server:
        server.trace = args.trace.resolve()
        server.published = None
        if args.trace.is_dir():
            events = [dict(event, version=1) for event in published_events(server.trace)]
            server.published = json.dumps(dict(events=events, after=0, complete=True)).encode()
        server.hosts = {f"{host}:{server.server_port}" for host in ("localhost", "127.0.0.1")}
        server.last_request = time.monotonic()
        server.timeout = 2
        page = "/#metrics" if server.published else ""
        print(f"http://127.0.0.1:{server.server_port}{page}", flush=True)
        serve(server, parent if args.follow_parent else None)


def serve(server, parent):
    """A trainer-launched viewer exits once the trainer is gone and no tab is polling."""
    parent_ended = None
    while True:
        server.handle_request()
        if parent is None or os.getppid() == parent:
            continue
        # Allow time to open the debugger even if the trainer just finished.
        parent_ended = parent_ended or time.monotonic()
        last_activity = max(parent_ended, server.last_request)
        if time.monotonic() - last_activity > PARENT_EXIT_GRACE_SECONDS:
            return


if __name__ == "__main__":
    main()
