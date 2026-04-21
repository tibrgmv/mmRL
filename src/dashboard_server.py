import argparse
import json
import os
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional
from urllib.parse import parse_qs, urlparse


def _read_recent_events(path: str, limit: int) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []

    recent: Deque[Dict[str, Any]] = deque(maxlen=max(1, limit))
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            raw = line.strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                recent.append(parsed)
    return list(recent)


def _build_snapshot(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    step_events = [event for event in events if event.get("type") == "step"]
    if not step_events:
        return {"events": [], "summary": None}

    latest = step_events[-1]
    total_trades = 0
    buy_trades = 0
    sell_trades = 0
    for event in step_events:
        for trade in event.get("executed_trades", []):
            total_trades += 1
            side = str(trade.get("side", "")).lower()
            if side == "buy":
                buy_trades += 1
            elif side == "sell":
                sell_trades += 1

    summary = {
        "episode_id": latest.get("episode_id"),
        "last_step": latest.get("step"),
        "inventory": latest.get("inventory"),
        "pnl": latest.get("pnl"),
        "reward": latest.get("reward"),
        "fill_ratio": latest.get("step_fill_ratio"),
        "total_trades": total_trades,
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "updated_at": time.time(),
    }
    return {"events": step_events, "summary": summary}


class DashboardState:
    def __init__(self, events_path: str, default_limit: int):
        self.events_path = os.path.abspath(events_path)
        self.default_limit = default_limit
        self._last_payload: Optional[Dict[str, Any]] = None
        self._last_mtime: Optional[float] = None
        self._lock = threading.Lock()

    def get_snapshot(self, limit: Optional[int] = None) -> Dict[str, Any]:
        cap = int(limit or self.default_limit)
        cap = max(100, min(cap, 20000))

        with self._lock:
            try:
                mtime = os.path.getmtime(self.events_path)
            except OSError:
                mtime = None

            if self._last_payload is not None and self._last_mtime == mtime:
                # Keep API response shape stable while still honoring requested cap.
                cached_events = self._last_payload.get("events", [])
                return {
                    "events": cached_events[-cap:],
                    "summary": self._last_payload.get("summary"),
                    "source_path": self.events_path,
                }

            events = _read_recent_events(self.events_path, limit=cap)
            payload = _build_snapshot(events)
            self._last_payload = payload
            self._last_mtime = mtime
            return {
                "events": payload.get("events", []),
                "summary": payload.get("summary"),
                "source_path": self.events_path,
            }


class DashboardHandler(BaseHTTPRequestHandler):
    state: DashboardState = None  # type: ignore[assignment]
    static_dir: Optional[str] = None

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _serve_static_file(self, file_path: str) -> None:
        if not os.path.exists(file_path) or not os.path.isfile(file_path):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        if file_path.endswith(".html"):
            content_type = "text/html; charset=utf-8"
        elif file_path.endswith(".js"):
            content_type = "application/javascript; charset=utf-8"
        elif file_path.endswith(".css"):
            content_type = "text/css; charset=utf-8"
        else:
            content_type = "application/octet-stream"

        with open(file_path, "rb") as fp:
            body = fp.read()

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/health":
            self._send_json({"ok": True, "ts": time.time(), "events_path": self.state.events_path})
            return

        if route == "/api/snapshot":
            query = parse_qs(parsed.query)
            limit_arg = query.get("limit", [None])[0]
            limit = None
            if limit_arg is not None:
                try:
                    limit = int(limit_arg)
                except ValueError:
                    limit = None
            snapshot = self.state.get_snapshot(limit=limit)
            self._send_json(snapshot)
            return

        if self.static_dir is not None:
            normalized = route.lstrip("/") or "index.html"
            file_path = os.path.abspath(os.path.join(self.static_dir, normalized))
            if not file_path.startswith(os.path.abspath(self.static_dir)):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            if not os.path.exists(file_path):
                file_path = os.path.join(self.static_dir, "index.html")
            self._serve_static_file(file_path)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Realtime dashboard API server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument(
        "--events-path",
        default=".dashboard/events.jsonl",
        help="Path to JSONL events produced by MMEnv",
    )
    parser.add_argument(
        "--default-limit",
        type=int,
        default=3000,
        help="Default number of latest points returned by /api/snapshot",
    )
    parser.add_argument(
        "--static-dir",
        default=None,
        help="Optional path to built frontend assets to serve from the same server",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    state = DashboardState(events_path=args.events_path, default_limit=args.default_limit)
    DashboardHandler.state = state
    DashboardHandler.static_dir = os.path.abspath(args.static_dir) if args.static_dir else None

    server = ThreadingHTTPServer((args.host, int(args.port)), DashboardHandler)
    print(f"Dashboard API running at http://{args.host}:{args.port}")
    print(f"Reading events from: {state.events_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
