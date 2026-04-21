import json
import os
import threading
import time
from typing import Any, Dict, Optional


class DashboardStreamWriter:
    """Thread-safe writer of simulation events for the dashboard."""

    def __init__(
        self,
        path: str,
        reset_on_start: bool = True,
        flush_interval_seconds: float = 0.25,
    ) -> None:
        self.path = os.path.abspath(path)
        self._flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        self._last_flush_ts = 0.0
        self._lock = threading.Lock()

        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        mode = "w" if reset_on_start else "a"
        self._fp = open(self.path, mode, encoding="utf-8")
        self._closed = False

        # Write bootstrap metadata event so UI can react immediately.
        self.write(
            {
                "type": "meta",
                "created_at": time.time(),
                "path": self.path,
            },
            force_flush=True,
        )

    def write(self, payload: Dict[str, Any], force_flush: bool = False) -> None:
        if self._closed:
            return

        line = json.dumps(payload, ensure_ascii=True) + "\n"
        with self._lock:
            self._fp.write(line)
            now = time.time()
            if force_flush or (now - self._last_flush_ts) >= self._flush_interval_seconds:
                self._fp.flush()
                self._last_flush_ts = now

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            self._fp.flush()
            self._fp.close()
            self._closed = True

    def __del__(self) -> None:
        self.close()


def make_dashboard_writer(cfg: Any) -> Optional[DashboardStreamWriter]:
    enabled = bool(getattr(cfg, "dashboard_enabled", False))
    if not enabled:
        return None

    path = str(getattr(cfg, "dashboard_stream_path", ".dashboard/events.jsonl"))
    reset_on_start = bool(getattr(cfg, "dashboard_reset_on_start", True))
    flush_interval_seconds = float(getattr(cfg, "dashboard_flush_interval_seconds", 0.25))

    return DashboardStreamWriter(
        path=path,
        reset_on_start=reset_on_start,
        flush_interval_seconds=flush_interval_seconds,
    )
