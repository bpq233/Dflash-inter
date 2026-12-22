import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
RUN = re.compile(r"[A-Za-z0-9_-]+")
GENERATION_WORKER = re.compile(rb"vLLM rank=(\d+) engine=")
GENERATION_PROGRESS = re.compile(
    rb"vLLM rank=(\d+) generated=(\d+)/(\d+) cached=(\d+)/(\d+) tokens=(\d+) seconds=([\d.]+) "
)


def recent_lines(path, limit=65536):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - limit))
        if size > limit:
            stream.readline()
        return stream.read().split(b"\n")[:-1]


def generation_progress(events_path):
    events = []
    for line in recent_lines(events_path):
        try:
            events.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    status = next((event for event in reversed(events) if event.get("status")), {})
    if status.get("status") != "generating_vllm":
        return None
    prior = next((event for event in reversed(events)
                  if event.get("kind") == "trajectories" and event["time"] < status["time"]), {})
    initial_counts = prior.get("generated", 0)
    log = LOGS / f"{events_path.parent.name}.train.log"
    if log.resolve() != log or not log.is_file():
        return None
    workers = set()
    reports = {}
    cached = initial_counts
    for line in recent_lines(log):
        if line.startswith(b"waiting_for_trajectories step="):
            workers.clear()
            reports.clear()
            cached = initial_counts
        elif match := GENERATION_WORKER.match(line):
            rank = int(match[1])
            workers.add(rank)
            reports.pop(rank, None)
        elif match := GENERATION_PROGRESS.match(line):
            rank, completed, planned, count, total, tokens = map(int, match.groups()[:6])
            if count <= initial_counts:
                continue
            seconds = float(match[7])
            _, _, previous_tokens, previous_seconds, _ = reports.get(rank, (0, 0, 0, 0.0, 0.0))
            delta = seconds - previous_seconds
            speed = (tokens - previous_tokens) / delta if delta > 0 and tokens >= previous_tokens else 0.0
            reports[rank] = (completed, planned, tokens, seconds, speed)
            cached = max(cached, count)
    if not reports:
        return None
    start = next((event for event in reversed(events) if event.get("kind") == "start"), {})
    expected_workers = start.get("world_size", len(workers) or len(reports))
    all_reporting = len(reports) == expected_workers
    active_rates = [speed for done, planned, _, _, speed in reports.values() if done < planned]
    return dict(step=status["step"], completed=sum(report[0] for report in reports.values()),
                planned=sum(report[1] for report in reports.values()) if all_reporting else None,
                cached=cached, total=total, reporting_workers=len(reports), total_workers=expected_workers,
                output_tokens_per_second=sum(active_rates) if active_rates else None)


class Dashboard(BaseHTTPRequestHandler):
    def respond(self, code, content, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, value):
        self.respond(200, json.dumps(value, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path in ASSETS:
            name, mime = ASSETS[request.path]
            self.respond(200, (ROOT / "dashboard" / name).read_bytes(), mime)
        elif request.path == "/api/runs":
            files = [p for p in LOGS.glob("*/events.jsonl")
                     if p.resolve() == p and RUN.fullmatch(p.parent.name) and p.is_file()]
            self.json([p.parent.name for p in sorted(files, key=lambda p: p.stat().st_mtime)])
        elif request.path == "/api/events":
            query = parse_qs(request.query)
            run = query.get("run", [""])[0]
            path = LOGS / run / "events.jsonl"
            if not RUN.fullmatch(run) or path.resolve() != path or not path.is_file():
                self.send_error(404)
                return
            try:
                after = int(query.get("after", ["0"])[0])
                if after < 0:
                    raise ValueError
            except ValueError:
                self.send_error(400)
                return
            entries = []
            with path.open("rb") as stream:
                size = stream.seek(0, 2)
                reset = after > size
                cursor = stream.seek(0 if reset else after)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    cursor += len(line)
                    try:
                        entries.append(json.loads(line))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
            config_path = path.parent / "config.json"
            config = {}
            if config_path.resolve() == config_path and config_path.is_file():
                source = json.loads(config_path.read_text())
                config = {key: source[key] for key in ("adapter", "loss", "training", "speculative")}
                config["data"] = {key: source["data"][key] for key in ("max_seq_length", "seed", "thinking")}
            self.json(dict(events=entries, config=config, cursor=cursor, reset=reset,
                           generation=generation_progress(path)))
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        if not self.path.startswith("/api/"):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8865)
    args = parser.parse_args()
    ThreadingHTTPServer((args.host, args.port), Dashboard).serve_forever()


if __name__ == "__main__":
    main()
