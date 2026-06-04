import json
import os
import threading
import time
from typing import Any, Dict, Optional

from utils.dashboard_codec import COMPACT_FORMAT, encode_meta_event

_DEFAULT_COMPACT_KEEP_LINES = 80_000


class DashboardStreamWriter:
    """Thread-safe writer of simulation events for the dashboard."""

    def __init__(
        self,
        path: str,
        reset_on_start: bool = True,
        flush_interval_seconds: float = 0.25,
        max_file_bytes: int = 0,
        compact_keep_lines: int = _DEFAULT_COMPACT_KEEP_LINES,
        compact_format: bool = True,
    ) -> None:
        self.path = os.path.abspath(path)
        self._flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        self._max_file_bytes = int(max_file_bytes)
        self._compact_keep_lines = max(1000, int(compact_keep_lines))
        self._compact_format = bool(compact_format)
        self._writes_since_size_check = 0
        self._last_flush_ts = 0.0
        self._lock = threading.Lock()
        self._run_id: str = f"{os.getpid()}_{int(time.time() * 1000)}"

        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        mode = "w" if reset_on_start else "a"
        self._fp = open(self.path, mode, encoding="utf-8")
        self._closed = False

        meta = (
            encode_meta_event(created_at=time.time(), path=self.path)
            if self._compact_format
            else {
                "type": "meta",
                "created_at": time.time(),
                "path": self.path,
                "format": "legacy",
            }
        )
        self.write(meta, force_flush=True)

    @staticmethod
    def _read_tail_lines(path: str, max_lines: int) -> list[str]:
        block_size = 65536
        data = b""
        with open(path, "rb") as fp:
            fp.seek(0, 2)
            end = fp.tell()
            while end > 0 and data.count(b"\n") <= max_lines:
                read_size = min(block_size, end)
                end -= read_size
                fp.seek(end)
                data = fp.read(read_size) + data
        text = data.decode("utf-8", errors="ignore")
        lines = [line for line in text.splitlines() if line.strip()]
        return lines[-max_lines:]

    def _maybe_compact(self) -> None:
        if self._max_file_bytes <= 0:
            return
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size <= self._max_file_bytes:
            return

        backup_path = f"{self.path}.bak"
        try:
            if os.path.exists(backup_path):
                os.remove(backup_path)
            os.replace(self.path, backup_path)
        except OSError as exc:
            print(f"Dashboard stream compaction skipped (backup failed): {exc}")
            if not os.path.exists(self.path) and os.path.exists(backup_path):
                os.replace(backup_path, self.path)
            return

        tail_lines = self._read_tail_lines(backup_path, self._compact_keep_lines)
        if not tail_lines:
            os.replace(backup_path, self.path)
            return

        with open(self.path, "w", encoding="utf-8") as out_fp:
            for line in tail_lines:
                out_fp.write(line + "\n")

        backup_size_mb = os.path.getsize(backup_path) / (1024 * 1024)
        kept_size_mb = os.path.getsize(self.path) / (1024 * 1024)
        print(
            f"Dashboard stream compacted: kept last {len(tail_lines)} lines "
            f"({backup_size_mb:.0f} MB -> {kept_size_mb:.0f} MB). "
            f"Full history preserved in {backup_path}"
        )

    def write(self, payload: Dict[str, Any], force_flush: bool = False) -> None:
        if self._closed:
            return

        record = dict(payload)
        if self._compact_format:
            record["rid"] = self._run_id
        else:
            record["run_id"] = self._run_id
        line = json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
        with self._lock:
            self._fp.write(line)
            now = time.time()
            if force_flush or (now - self._last_flush_ts) >= self._flush_interval_seconds:
                self._fp.flush()
                self._last_flush_ts = now
            self._writes_since_size_check += 1
            if self._writes_since_size_check >= 500:
                self._writes_since_size_check = 0
                self._fp.flush()
                self._fp.close()
                try:
                    self._maybe_compact()
                finally:
                    if not self._closed:
                        self._fp = open(self.path, "a", encoding="utf-8")

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            self._fp.flush()
            self._fp.close()
            self._closed = True

    def __del__(self) -> None:
        self.close()


def _resolve_dashboard_path(path: str) -> str:
    
    """resolve a relative dashboard path against the repo launch directory  """

    if os.path.isabs(path):
        return path
    base = os.getcwd()
    try:
        from hydra.utils import get_original_cwd

        base = get_original_cwd()
    except Exception:
        pass
    return os.path.join(base, path)


def write_validation_event(
    writer: Optional[DashboardStreamWriter],
    *,
    val_idx: int,
    train_step: int,
    train_episode_id: int,
    val_mean_pnl: float,
    val_mean_pnl_ema: float,
    val_cumulative_pnl: float,
    val_episodes_count: int,
    is_new_best: bool,
) -> None:
    if writer is None:
        return
    from utils.dashboard_codec import encode_validation_event

    if getattr(writer, "_compact_format", False):
        payload = encode_validation_event(
            val_idx=val_idx,
            train_step=train_step,
            train_episode_id=train_episode_id,
            val_mean_pnl=val_mean_pnl,
            val_mean_pnl_ema=val_mean_pnl_ema,
            val_cumulative_pnl=val_cumulative_pnl,
            val_episodes_count=val_episodes_count,
            is_new_best=is_new_best,
        )
    else:
        payload = {
            "type": "validation",
            "ts": time.time(),
            "val_idx": int(val_idx),
            "train_step": int(train_step),
            "train_episode_id": int(train_episode_id),
            "val_mean_pnl": float(val_mean_pnl),
            "val_mean_pnl_ema": float(val_mean_pnl_ema),
            "val_cumulative_pnl": float(val_cumulative_pnl),
            "val_episodes_count": int(val_episodes_count),
            "is_new_best": bool(is_new_best),
        }
    writer.write(payload, force_flush=True)


def write_ppo_event(
    writer: Optional["DashboardStreamWriter"],
    *,
    train_step: int,
    train_episode_id: int,
    ppo_updates: int,
    ppo_batch_size: int,
    pi_loss: float,
    v_loss: float,
    entropy: float,
    approx_kl: float,
    clip_fraction: float,
    learning_rate: float,
    a1_mean: Optional[float] = None,
    a1_std: Optional[float] = None,
    a2_mean: Optional[float] = None,
    a2_std: Optional[float] = None,
) -> None:
    if writer is None:
        return
    from utils.dashboard_codec import encode_ppo_event

    if getattr(writer, "_compact_format", False):
        payload = encode_ppo_event(
            train_step=train_step,
            train_episode_id=train_episode_id,
            ppo_updates=ppo_updates,
            ppo_batch_size=ppo_batch_size,
            pi_loss=pi_loss,
            v_loss=v_loss,
            entropy=entropy,
            approx_kl=approx_kl,
            clip_fraction=clip_fraction,
            learning_rate=learning_rate,
            a1_mean=a1_mean,
            a1_std=a1_std,
            a2_mean=a2_mean,
            a2_std=a2_std,
        )
    else:
        payload = {
            "type": "ppo",
            "train_step": int(train_step),
            "train_episode_id": int(train_episode_id),
            "ppo_updates": int(ppo_updates),
            "ppo_batch_size": int(ppo_batch_size),
            "pi_loss": float(pi_loss),
            "v_loss": float(v_loss),
            "entropy": float(entropy),
            "approx_kl": float(approx_kl),
            "clip_fraction": float(clip_fraction),
            "learning_rate": float(learning_rate),
            "a1_mean": a1_mean,
            "a1_std": a1_std,
            "a2_mean": a2_mean,
            "a2_std": a2_std,
        }
    writer.write(payload, force_flush=True)


def make_dashboard_writer(cfg: Any) -> Optional[DashboardStreamWriter]:
    enabled = bool(getattr(cfg, "dashboard_enabled", False))
    if not enabled:
        return None

    path = _resolve_dashboard_path(str(getattr(cfg, "dashboard_stream_path", ".dashboard/events.jsonl")))
    reset_on_start = bool(getattr(cfg, "dashboard_reset_on_start", True))
    flush_interval_seconds = float(getattr(cfg, "dashboard_flush_interval_seconds", 0.25))
    max_file_mb = float(getattr(cfg, "dashboard_max_file_mb", 0))
    max_file_bytes = int(max_file_mb * 1024 * 1024) if max_file_mb > 0 else 0
    compact_keep_lines = int(getattr(cfg, "dashboard_compact_keep_lines", 80_000))
    compact_format = bool(getattr(cfg, "dashboard_compact_format", True))

    writer = DashboardStreamWriter(
        path=path,
        reset_on_start=reset_on_start,
        flush_interval_seconds=flush_interval_seconds,
        max_file_bytes=max_file_bytes,
        compact_keep_lines=compact_keep_lines,
        compact_format=compact_format,
    )
    fmt_label = COMPACT_FORMAT if compact_format else "legacy"
    print(f"Dashboard stream: {path} (format={fmt_label})")
    return writer
