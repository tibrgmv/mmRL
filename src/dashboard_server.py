import argparse
import gzip
import json
import os
import pickle
import re
import threading
import time
import traceback
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

try:
    from utils.dashboard_codec import decode_event
except ImportError:
    from dashboard_codec import decode_event  

try:
    import pandas as pd
    import yaml as _yaml
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

try:
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from run_baselines import BASELINE_STRATEGY_META, run_baseline_backtest

    _HAS_BACKTEST = True
except ImportError as _backtest_import_error:
    _HAS_BACKTEST = False
    _BACKTEST_IMPORT_ERROR = _backtest_import_error

# Cache: (data_config_path, split, interval_sec) -> list of OHLC dicts
_market_ohlc_cache: Dict[Tuple, List[Dict]] = {}
_market_ohlc_lock = threading.Lock()

# Cache: (data_config_path, split, max_points) -> list of {time, value} dicts
_market_midprice_cache: Dict[Tuple, List[Dict]] = {}
_market_midprice_lock = threading.Lock()
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _format_day_label(day: datetime) -> str:
    return f"{day.day:02d} {_MONTHS[day.month - 1]} {day.year}"


def _format_month_label(day: datetime) -> str:
    return f"{_MONTHS[day.month - 1]} {day.year}"


def _coerce_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if _HAS_PANDAS:
        parsed = pd.to_datetime(value, errors="coerce")
        if not pd.isna(parsed):
            return parsed.to_pydatetime()
    return None


def _date_from_path(path: str) -> Optional[datetime]:
    match = re.search(r"(20\d{2})(\d{2})(\d{2})", path)
    if not match:
        return None
    try:
        return datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _read_first_data_day(full_path: str, ts_col: str) -> Optional[datetime]:
    if not _HAS_PANDAS or not os.path.exists(full_path):
        return None
    try:
        timestamps = pd.read_csv(full_path, usecols=[ts_col], nrows=2000)[ts_col].dropna()
    except Exception:
        return None
    for value in timestamps:
        parsed = _coerce_datetime(value)
        if parsed is not None:
            return parsed
    return None


def _build_split_day_options(data_cfg: Any, split: str) -> List[Dict[str, Any]]:
    files = list(data_cfg.splits.get(split, []) or [])
    root = str(getattr(data_cfg, "root", "./data"))
    root_abs = root if os.path.isabs(root) else os.path.abspath(root)
    ts_col = str(getattr(getattr(data_cfg, "cols", {}), "timestamp", "timestamp"))

    days: List[Dict[str, Any]] = []
    for idx, rel_path in enumerate(files):
        rel_path_str = str(rel_path)
        full_path = os.path.join(root_abs, rel_path_str)
        day = _read_first_data_day(full_path, ts_col) or _date_from_path(rel_path_str)
        days.append({
            "index": idx,
            "path": rel_path_str,
            "date": day.strftime("%Y-%m-%d") if day else None,
            "label": _format_day_label(day) if day else f"Day {idx + 1}",
            "month_label": _format_month_label(day) if day else "Unknown date",
        })
    return days


def _build_market_ohlc(data_config_path: str, split: str, interval_sec: int) -> List[Dict]:
    """Read all CSV files in the requested data split and aggregate to OHLC bars."""
    if not _HAS_PANDAS:
        return []

    with open(data_config_path, "r", encoding="utf-8") as fh:
        cfg = _yaml.safe_load(fh)

    root = cfg.get("root", "./data")
    root_abs = root if os.path.isabs(root) else os.path.abspath(root)

    files = cfg.get("splits", {}).get(split, [])
    cols = cfg.get("cols", {})
    ts_col = cols.get("timestamp", "timestamp")
    mid_col = cols.get("mid", "midprice")

    dfs = []
    for rel_path in files:
        full_path = os.path.join(root_abs, rel_path)
        if not os.path.exists(full_path):
            print(f"[market-ohlc] WARNING: {full_path} not found, skipping")
            continue
        df = pd.read_csv(full_path, usecols=[ts_col, mid_col])
        dfs.append(df)

    if not dfs:
        return []

    all_df = pd.concat(dfs, ignore_index=True)

    raw = pd.to_datetime(all_df[ts_col], errors="coerce")
    try:
        ts_utc = raw.dt.tz_localize(
            "Europe/Moscow", ambiguous="infer", nonexistent="shift_forward"
        ).dt.tz_convert("UTC")
    except Exception:
        ts_utc = raw.dt.tz_localize("UTC", nonexistent="shift_forward")

    all_df["ts_sec"] = ts_utc.astype("int64") // 10**9
    all_df = all_df.dropna(subset=[mid_col])
    all_df = all_df[all_df["ts_sec"] > 0]
    all_df["bucket"] = (all_df["ts_sec"] // interval_sec) * interval_sec

    ohlc = (
        all_df.groupby("bucket")[mid_col]
        .agg(open="first", high="max", low="min", close="last")
        .reset_index()
        .rename(columns={"bucket": "time"})
        .sort_values("time")
    )
    return ohlc.to_dict(orient="records")


def _build_market_midprice(data_config_path: str, split: str, max_points: int) -> List[Dict]:
    """Return the raw dataset mid-price series for the split"""
    
    if not _HAS_PANDAS:
        return []

    with open(data_config_path, "r", encoding="utf-8") as fh:
        cfg = _yaml.safe_load(fh)

    root = cfg.get("root", "./data")
    root_abs = root if os.path.isabs(root) else os.path.abspath(root)

    files = cfg.get("splits", {}).get(split, [])
    cols = cfg.get("cols", {})
    ts_col = cols.get("timestamp", "timestamp")
    mid_col = cols.get("mid", "midprice")

    per_file: List[pd.DataFrame] = []
    total_rows = 0
    for rel_path in files:
        full_path = os.path.join(root_abs, rel_path)
        if not os.path.exists(full_path):
            print(f"[market-midprice] WARNING: {full_path} not found, skipping")
            continue

        df = pd.read_csv(full_path, usecols=[ts_col, mid_col])
        df = df.dropna(subset=[mid_col])
        if df.empty:
            continue

        raw = pd.to_datetime(df[ts_col], errors="coerce")
        try:
            ts_utc = raw.dt.tz_localize(
                "Europe/Moscow", ambiguous="infer", nonexistent="shift_forward"
            ).dt.tz_convert("UTC")
        except Exception:
            ts_utc = raw.dt.tz_localize("UTC", nonexistent="shift_forward")

        ts_sec = ts_utc.astype("int64") // 10**9
        df = df.assign(ts_sec=ts_sec).loc[ts_sec > 0].sort_values("ts_sec")
        if df.empty:
            continue
        per_file.append(df)
        total_rows += len(df)

    if not per_file:
        return []

    #choose a global time bin that gives roughly max_points samples across all
    #files combined. The bin is at least 1 second to avoid sub-second jitter.
    span_sec = sum(int(d["ts_sec"].iloc[-1] - d["ts_sec"].iloc[0]) for d in per_file)
    bin_sec = max(1, int(span_sec / max(1, max_points)))

    #intra-file gap above which we emit a whitespace break
    intra_break_sec = max(60, bin_sec * 30)

    result: List[Dict] = []
    last_global_time: Optional[int] = None

    for df in per_file:
        ts = df["ts_sec"].to_numpy()
        mid = df[mid_col].astype(float).to_numpy()

        bucket = (ts // bin_sec).astype("int64")
        change = pd.Series(bucket).ne(pd.Series(bucket).shift(1)).to_numpy()
        change[0] = True
        sel_ts = ts[change].astype(int)
        sel_mid = mid[change]

        if sel_ts.size == 0:
            continue

        if last_global_time is not None:
            gap_to_prev_file = int(sel_ts[0]) - last_global_time
            if gap_to_prev_file > 0:
                mid_break = last_global_time + max(gap_to_prev_file // 2, 1)
                if mid_break != last_global_time and mid_break != int(sel_ts[0]):
                    result.append({"time": mid_break, "value": None})

        for i in range(len(sel_ts)):
            t = int(sel_ts[i])
            if i > 0:
                gap = t - int(sel_ts[i - 1])
                if gap > intra_break_sec:
                    mid_break = int(sel_ts[i - 1]) + gap // 2
                    if mid_break != int(sel_ts[i - 1]) and mid_break != t:
                        result.append({"time": mid_break, "value": None})
            result.append({"time": t, "value": float(sel_mid[i])})

        last_global_time = int(sel_ts[-1])

    print(
        f"[market-midprice] {total_rows} raw rows → {len(result)} points "
        f"(bin={bin_sec}s, intra_break={intra_break_sec}s)"
    )
    return result


def _event_ts(event: Dict[str, Any]) -> float:
    for key in ("ts", "wts", "data_ts", "dts"):
        try:
            value = float(event.get(key, 0.0) or 0.0)
            if value > 0:
                return value
        except (TypeError, ValueError):
            continue
    return 0.0


CHART_MAX_POINTS = 3000
CHART_RAW_CACHE_POINTS = 12000
CHART_APPEND_STRIDE = 400
MAX_EXECUTION_MARKERS = 8000


class _RunChartState:
    __slots__ = (
        "step_count",
        "episode_offset_pnl",
        "last_episode_key",
        "last_episode_pnl",
        "fallback_seq",
        "fallback_time",
        "chart_points",
        "episode_pnl",
        "execution_markers",
        "latest_row",
        "max_stream_idx",
    )

    def __init__(self) -> None:
        self.step_count = 0
        self.episode_offset_pnl = 0.0
        self.last_episode_key: Optional[str] = None
        self.last_episode_pnl = 0.0
        self.fallback_seq = -1
        self.fallback_time = 0
        self.chart_points: List[Dict[str, Any]] = []
        self.episode_pnl: Dict[str, Dict[str, Any]] = {}
        self.execution_markers: List[Dict[str, Any]] = []
        self.latest_row: Optional[Dict[str, Any]] = None
        self.max_stream_idx = -1


def _append_step_to_chart_state(state: _RunChartState, event: Dict[str, Any]) -> None:
    episode_key = (
        None
        if event.get("episode_id") is None
        else str(event.get("episode_id"))
    )
    episode_changed = (
        episode_key is not None
        and state.last_episode_key is not None
        and episode_key != state.last_episode_key
    )
    if episode_changed:
        state.episode_offset_pnl += state.last_episode_pnl
        state.last_episode_pnl = 0.0
    if episode_key is not None:
        state.last_episode_key = episode_key

    stream_idx = int(event.get("stream_idx", 0) or 0)
    state.fallback_seq = max(state.fallback_seq + 1, stream_idx)
    state.max_stream_idx = max(state.max_stream_idx, stream_idx)

    ts_raw = _event_ts(event)
    state.fallback_time = max(state.fallback_time + 1, int(ts_raw)) if ts_raw > 0 else state.fallback_time + 1

    pnl_value = float(event.get("pnl", 0) or 0)
    cumulative_raw = event.get("cumulative_pnl")
    if isinstance(pnl_value, (int, float)):
        state.last_episode_pnl = float(pnl_value)

    if cumulative_raw is not None:
        cumulative_pnl = float(cumulative_raw)
    else:
        cumulative_pnl = state.episode_offset_pnl + (float(pnl_value) if isinstance(pnl_value, (int, float)) else 0.0)

    data_ts_raw = event.get("data_ts")
    market_time_sec = float(data_ts_raw) if data_ts_raw not in (None, "") else None
    market_ask = event.get("market_ask")
    market_bid = event.get("market_bid")
    agent_bid = event.get("agent_bid")
    agent_ask = event.get("agent_ask")

    market_spread = None
    if market_ask is not None and market_bid is not None:
        market_spread = float(market_ask) - float(market_bid)
    quoted_spread = None
    if agent_ask is not None and agent_bid is not None:
        quoted_spread = float(agent_ask) - float(agent_bid)

    executed_trades = []
    for trade_idx, trade in enumerate(event.get("executed_trades") or []):
        trade_ts = trade.get("data_ts")
        executed_trades.append({
            **trade,
            "data_ts": float(trade_ts) if trade_ts not in (None, "") else market_time_sec,
            "trade_idx": trade_idx,
        })

    row = {
        **event,
        "seq": state.fallback_seq,
        "timeSec": state.fallback_time,
        "marketTimeSec": market_time_sec,
        "mid_price": event.get("mid_price"),
        "market_spread": market_spread,
        "quoted_spread": quoted_spread,
        "cumulative_pnl": cumulative_pnl,
        "executed_trades": executed_trades,
        "buyExecCount": sum(
            1 for trade in executed_trades if str(trade.get("side", "")).lower() == "buy"
        ),
        "sellExecCount": sum(
            1 for trade in executed_trades if str(trade.get("side", "")).lower() == "sell"
        ),
    }

    state.step_count += 1
    should_chart = (
        executed_trades
        or episode_changed
        or state.step_count % CHART_APPEND_STRIDE == 0
    )
    if should_chart:
        state.chart_points.append(row)
        while len(state.chart_points) > CHART_RAW_CACHE_POINTS:
            state.chart_points = state.chart_points[::2]

    if episode_key is not None and isinstance(pnl_value, (int, float)):
        existing = state.episode_pnl.get(episode_key)
        if existing is None or state.fallback_seq > int(existing.get("seq", 0)):
            state.episode_pnl[episode_key] = {
                "episode_id": event.get("episode_id"),
                "episode_label": event.get("episode_id"),
                "pnl": float(pnl_value),
                "seq": state.fallback_seq,
            }

    for trade in executed_trades:
        time_val = trade.get("data_ts", market_time_sec)
        price = trade.get("price")
        side = str(trade.get("side", "")).lower()
        if time_val in (None, "") or price in (None, ""):
            continue
        if side not in ("buy", "sell"):
            continue
        volume = trade.get("volume")
        state.execution_markers.append({
            "time": float(time_val),
            "price": float(price),
            "volume": float(volume) if volume not in (None, "") else None,
            "side": side,
            "kind": trade.get("kind"),
            "episodeId": event.get("episode_id"),
            "streamIdx": event.get("stream_idx"),
            "tradeIdx": trade.get("trade_idx", len(state.execution_markers)),
        })
    if len(state.execution_markers) > MAX_EXECUTION_MARKERS:
        state.execution_markers = state.execution_markers[-MAX_EXECUTION_MARKERS:]

    state.latest_row = row


def _lttb_downsample(
    series: List[Dict[str, Any]],
    max_points: int,
    y_key: str,
    x_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if len(series) <= max_points:
        return series
    if max_points < 3:
        return [series[0], series[-1]]

    def get_x(row: Dict[str, Any], idx: int) -> float:
        if x_key:
            return float(row.get(x_key, 0) or 0)
        return float(idx)

    def get_y(row: Dict[str, Any]) -> float:
        return float(row.get(y_key, 0) or 0)

    sampled = [series[0]]
    bucket_size = (len(series) - 2) / (max_points - 2)
    last_picked = 0

    for i in range(max_points - 2):
        next_bucket_start = int((i + 1) * bucket_size) + 1
        next_bucket_end = min(int((i + 2) * bucket_size) + 1, len(series))
        next_bucket_len = max(1, next_bucket_end - next_bucket_start)
        avg_x = sum(get_x(series[j], j) for j in range(next_bucket_start, next_bucket_end)) / next_bucket_len
        avg_y = sum(get_y(series[j]) for j in range(next_bucket_start, next_bucket_end)) / next_bucket_len

        cur_bucket_start = int(i * bucket_size) + 1
        cur_bucket_end = next_bucket_start
        ax = get_x(series[last_picked], last_picked)
        ay = get_y(series[last_picked])

        max_area = -1.0
        max_area_idx = cur_bucket_start
        for j in range(cur_bucket_start, cur_bucket_end):
            bx = get_x(series[j], j)
            by = get_y(series[j])
            area = abs((ax - avg_x) * (by - ay) - (ax - bx) * (avg_y - ay)) * 0.5
            if area > max_area:
                max_area = area
                max_area_idx = j
        sampled.append(series[max_area_idx])
        last_picked = max_area_idx

    sampled.append(series[-1])
    return sampled


def _build_series_from_steps(step_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not step_events:
        return []

    sorted_events = sorted(
        step_events,
        key=lambda event: (
            int(event.get("stream_idx", 0) or 0),
            _event_ts(event),
        ),
    )

    rows: List[Dict[str, Any]] = []
    fallback_seq = -1
    fallback_time = 0
    episode_offset_pnl = 0.0
    last_episode_key: Optional[str] = None
    last_episode_pnl = 0.0

    for event in sorted_events:
        episode_key = (
            None
            if event.get("episode_id") is None
            else str(event.get("episode_id"))
        )
        if episode_key is not None and last_episode_key is not None and episode_key != last_episode_key:
            episode_offset_pnl += last_episode_pnl
            last_episode_pnl = 0.0
        if episode_key is not None:
            last_episode_key = episode_key

        stream_idx = int(event.get("stream_idx", 0) or 0)
        fallback_seq = max(fallback_seq + 1, stream_idx)

        ts_raw = _event_ts(event)
        fallback_time = max(fallback_time + 1, int(ts_raw)) if ts_raw > 0 else fallback_time + 1

        pnl_value = float(event.get("pnl", 0) or 0)
        cumulative_raw = event.get("cumulative_pnl")
        if isinstance(pnl_value, (int, float)):
            last_episode_pnl = float(pnl_value)

        if cumulative_raw is not None:
            cumulative_pnl = float(cumulative_raw)
        else:
            cumulative_pnl = episode_offset_pnl + (float(pnl_value) if isinstance(pnl_value, (int, float)) else 0.0)

        data_ts_raw = event.get("data_ts")
        market_time_sec = float(data_ts_raw) if data_ts_raw not in (None, "") else None
        market_ask = event.get("market_ask")
        market_bid = event.get("market_bid")
        agent_bid = event.get("agent_bid")
        agent_ask = event.get("agent_ask")

        market_spread = None
        if market_ask is not None and market_bid is not None:
            market_spread = float(market_ask) - float(market_bid)
        quoted_spread = None
        if agent_ask is not None and agent_bid is not None:
            quoted_spread = float(agent_ask) - float(agent_bid)

        executed_trades = []
        for trade_idx, trade in enumerate(event.get("executed_trades") or []):
            trade_ts = trade.get("data_ts")
            executed_trades.append({
                **trade,
                "data_ts": float(trade_ts) if trade_ts not in (None, "") else market_time_sec,
                "trade_idx": trade_idx,
            })

        rows.append({
            **event,
            "seq": fallback_seq,
            "timeSec": fallback_time,
            "marketTimeSec": market_time_sec,
            "mid_price": event.get("mid_price"),
            "market_spread": market_spread,
            "quoted_spread": quoted_spread,
            "cumulative_pnl": cumulative_pnl,
            "executed_trades": executed_trades,
            "buyExecCount": sum(
                1 for trade in executed_trades if str(trade.get("side", "")).lower() == "buy"
            ),
            "sellExecCount": sum(
                1 for trade in executed_trades if str(trade.get("side", "")).lower() == "sell"
            ),
        })

    return rows


def _build_episode_pnl(series: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_ep: Dict[str, Dict[str, Any]] = {}
    for row in series:
        if row.get("episode_id") is None:
            continue
        seq = int(row.get("seq", 0) or 0)
        pnl_raw = row.get("pnl")
        if not isinstance(pnl_raw, (int, float)):
            continue
        key = str(row.get("episode_id"))
        existing = by_ep.get(key)
        if existing is None or seq > int(existing.get("seq", 0)):
            by_ep[key] = {
                "episode_id": row.get("episode_id"),
                "episode_label": row.get("episode_id"),
                "pnl": float(pnl_raw),
                "seq": seq,
            }
    return sorted(by_ep.values(), key=lambda item: int(item.get("episode_label", 0) or 0))


def _build_execution_markers(series: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    markers: List[Dict[str, Any]] = []
    for row in series:
        for trade in row.get("executed_trades") or []:
            time_val = trade.get("data_ts", row.get("marketTimeSec"))
            price = trade.get("price")
            side = str(trade.get("side", "")).lower()
            if time_val in (None, "") or price in (None, ""):
                continue
            if side not in ("buy", "sell"):
                continue
            volume = trade.get("volume")
            markers.append({
                "time": float(time_val),
                "price": float(price),
                "volume": float(volume) if volume not in (None, "") else None,
                "side": side,
                "kind": trade.get("kind"),
                "episodeId": row.get("episode_id"),
                "streamIdx": row.get("stream_idx"),
                "tradeIdx": trade.get("trade_idx", len(markers)),
            })
    markers.sort(key=lambda item: (item["time"], item["tradeIdx"]))
    return markers


def _build_chart_payload(step_events: List[Dict[str, Any]]) -> Dict[str, Any]:
    series = _build_series_from_steps(step_events)
    chart_series = _lttb_downsample(series, CHART_MAX_POINTS, "cumulative_pnl", "seq")
    return {
        "chart_series": chart_series,
        "episode_pnl": _build_episode_pnl(series),
        "execution_markers": _build_execution_markers(series),
        "latest_event": series[-1] if series else None,
        "max_stream_idx": int(series[-1].get("stream_idx", -1)) if series else -1,
    }


class EventStore:
    """Incrementally tail-reads JSONL events and indexes chart data by run_id."""

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        self._cache_path = f"{self.path}.index.pkl"
        self._file_pos = 0
        self._chart_state_by_run: Dict[Any, _RunChartState] = {}
        self._validation_by_run: Dict[Any, List[Dict[str, Any]]] = {}
        self._ppo_by_run: Dict[Any, List[Dict[str, Any]]] = {}
        self._latest_ts_by_run: Dict[Any, float] = {}
        self._summary_by_run: Dict[Any, Dict[str, Any]] = {}
        self._sync_lock = threading.Lock()
        self._ready = threading.Event()
        self._sync_progress = 0.0
        self._bootstrap_error: Optional[str] = None
        threading.Thread(target=self._bootstrap_sync, daemon=True).start()

    def _cache_payload(self) -> Dict[str, Any]:
        return {
            "file_size": os.path.getsize(self.path) if os.path.exists(self.path) else 0,
            "file_mtime": os.path.getmtime(self.path) if os.path.exists(self.path) else 0.0,
            "file_pos": self._file_pos,
            "chart_state_by_run": self._chart_state_by_run,
            "validation_by_run": self._validation_by_run,
            "ppo_by_run": self._ppo_by_run,
            "latest_ts_by_run": self._latest_ts_by_run,
            "summary_by_run": self._summary_by_run,
        }

    def _try_load_cache(self) -> bool:
        if not os.path.exists(self.path) or not os.path.exists(self._cache_path):
            return False
        try:
            file_size = os.path.getsize(self.path)
            file_mtime = os.path.getmtime(self.path)
            with open(self._cache_path, "rb") as fp:
                cached = pickle.load(fp)
            if cached.get("file_size") != file_size or cached.get("file_mtime") != file_mtime:
                return False
            self._file_pos = int(cached.get("file_pos", 0))
            self._chart_state_by_run = cached.get("chart_state_by_run", {})
            self._validation_by_run = cached.get("validation_by_run", {})
            self._ppo_by_run = cached.get("ppo_by_run", {})
            self._latest_ts_by_run = cached.get("latest_ts_by_run", {})
            self._summary_by_run = cached.get("summary_by_run", {})
            self._sync_progress = 1.0 if file_size > 0 else 0.0
            return True
        except Exception as exc:
            print(f"[event-store] cache load failed: {exc}")
            return False

    def _save_cache(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            cache_dir = os.path.dirname(self._cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            with open(self._cache_path, "wb") as fp:
                pickle.dump(self._cache_payload(), fp, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            print(f"[event-store] cache save failed: {exc}")

    def _reset(self) -> None:
        self._file_pos = 0
        self._chart_state_by_run.clear()
        self._validation_by_run.clear()
        self._ppo_by_run.clear()
        self._latest_ts_by_run.clear()
        self._summary_by_run.clear()
        self._sync_progress = 0.0
        self._ready.clear()

    def _bootstrap_sync(self) -> None:
        try:
            with self._sync_lock:
                if self._try_load_cache():
                    print(f"[event-store] loaded index cache from {self._cache_path}")
                    self._sync_from_disk()
                else:
                    self._sync_from_disk()
                self._save_cache()
        except Exception as exc:
            self._bootstrap_error = str(exc)
            print(f"[event-store] bootstrap sync failed: {exc}")
        finally:
            self._ready.set()

    def _active_run_id(self) -> Any:
        if not self._latest_ts_by_run:
            return None
        return max(self._latest_ts_by_run.items(), key=lambda item: item[1])[0]

    def _ingest_step(self, event: Dict[str, Any]) -> None:
        run_id = event.get("run_id")
        if run_id is None:
            return

        ts = _event_ts(event)
        prev_ts = self._latest_ts_by_run.get(run_id)
        if prev_ts is None or ts >= prev_ts:
            self._latest_ts_by_run[run_id] = ts

        chart_state = self._chart_state_by_run.setdefault(run_id, _RunChartState())
        _append_step_to_chart_state(chart_state, event)
        self._update_run_summary(run_id, event)

    def _ingest_validation(self, event: Dict[str, Any]) -> None:
        run_id = event.get("run_id")
        if run_id is None:
            return

        ts = _event_ts(event)
        prev_ts = self._latest_ts_by_run.get(run_id)
        if prev_ts is None or ts >= prev_ts:
            self._latest_ts_by_run[run_id] = ts

        val_idx = event.get("val_idx")
        bucket = self._validation_by_run.setdefault(run_id, [])
        if val_idx is not None:
            replaced = False
            for idx, existing in enumerate(bucket):
                if existing.get("val_idx") == val_idx:
                    bucket[idx] = event
                    replaced = True
                    break
            if not replaced:
                bucket.append(event)
        else:
            bucket.append(event)
        bucket.sort(key=lambda item: int(item.get("val_idx", 0)))

    def _ingest_ppo(self, event: Dict[str, Any]) -> None:
        run_id = event.get("run_id")
        if run_id is None:
            return

        ts = _event_ts(event)
        prev_ts = self._latest_ts_by_run.get(run_id)
        if prev_ts is None or ts >= prev_ts:
            self._latest_ts_by_run[run_id] = ts

        ppo_idx = event.get("ppo_updates")
        bucket = self._ppo_by_run.setdefault(run_id, [])
        if ppo_idx is not None:
            replaced = False
            for idx, existing in enumerate(bucket):
                if existing.get("ppo_updates") == ppo_idx:
                    bucket[idx] = event
                    replaced = True
                    break
            if not replaced:
                bucket.append(event)
        else:
            bucket.append(event)
        bucket.sort(key=lambda item: int(item.get("ppo_updates", 0)))

    def _update_run_summary(self, run_id: Any, event: Dict[str, Any]) -> None:
        summary = self._summary_by_run.get(run_id)
        if summary is None:
            summary = {
                "total_trades": 0,
                "buy_trades": 0,
                "sell_trades": 0,
                "total_requested": 0.0,
                "total_executed": 0.0,
                "last_ep_reward_sum": 0.0,
                "last_ep_steps": 0,
                "latest_ep": event.get("episode_id"),
                "latest_step_event": event,
            }
            self._summary_by_run[run_id] = summary

        latest_ep = event.get("episode_id")
        if summary.get("latest_ep") != latest_ep:
            summary["latest_ep"] = latest_ep
            summary["last_ep_reward_sum"] = 0.0
            summary["last_ep_steps"] = 0

        for trade in event.get("executed_trades", []):
            summary["total_trades"] += 1
            side = str(trade.get("side", "")).lower()
            if side == "buy":
                summary["buy_trades"] += 1
            elif side == "sell":
                summary["sell_trades"] += 1

        summary["total_requested"] += float(event.get("step_requested_volume", 0.0) or 0.0)
        summary["total_executed"] += float(event.get("step_executed_volume", 0.0) or 0.0)
        try:
            summary["last_ep_reward_sum"] += float(event.get("reward", 0.0) or 0.0)
        except (TypeError, ValueError):
            pass
        summary["last_ep_steps"] += 1
        summary["latest_step_event"] = event

    def sync(self) -> None:
        with self._sync_lock:
            self._sync_from_disk()

    def _sync_from_disk(self) -> None:
        if not os.path.exists(self.path):
            self._reset()
            self._ready.set()
            return

        size = os.path.getsize(self.path)
        if size < self._file_pos:
            self._file_pos = 0
            self._chart_state_by_run.clear()
            self._validation_by_run.clear()
            self._ppo_by_run.clear()
            self._latest_ts_by_run.clear()
            self._summary_by_run.clear()
            self._sync_progress = 0.0

        if size == self._file_pos:
            self._sync_progress = 1.0 if size > 0 else 0.0
            return

        with open(self.path, "r", encoding="utf-8") as fp:
            fp.seek(self._file_pos)
            active_run_id: Optional[str] = None
            while True:
                line = fp.readline()
                if not line:
                    break
                self._file_pos = fp.tell()
                if size > 0:
                    self._sync_progress = min(1.0, self._file_pos / size)
                raw = line.strip()
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(parsed, dict):
                    continue

                run_hint = parsed.get("rid") or parsed.get("run_id") or active_run_id
                event = decode_event(parsed, run_id=run_hint)
                if event.get("run_id"):
                    active_run_id = str(event.get("run_id"))

                event_type = event.get("type")
                if event_type == "step":
                    self._ingest_step(event)
                elif event_type == "validation":
                    self._ingest_validation(event)
                elif event_type == "ppo":
                    self._ingest_ppo(event)

        self._sync_progress = 1.0 if size > 0 else 0.0
        if size > 0 and self._file_pos >= size:
            self._save_cache()

    def _build_summary(self, run_id: Any) -> Optional[Dict[str, Any]]:
        summary = self._summary_by_run.get(run_id)
        if summary is None:
            return None

        latest = summary.get("latest_step_event")
        if not isinstance(latest, dict):
            return None

        total_requested = float(summary["total_requested"])
        total_executed = float(summary["total_executed"])
        fill_ratio = (total_executed / total_requested) if total_requested > 0 else 0.0
        last_ep_steps = int(summary["last_ep_steps"])
        last_ep_reward_sum = float(summary["last_ep_reward_sum"])
        last_ep_mean_reward = (last_ep_reward_sum / last_ep_steps) if last_ep_steps > 0 else 0.0

        return {
            "episode_id": summary.get("latest_ep"),
            "last_step": latest.get("step"),
            "inventory": latest.get("inventory"),
            "pnl": latest.get("pnl"),
            "reward": latest.get("reward"),
            "last_ep_reward_sum": last_ep_reward_sum,
            "last_ep_mean_reward": last_ep_mean_reward,
            "fill_ratio": fill_ratio,
            "step_fill_ratio": latest.get("step_fill_ratio"),
            "total_trades": int(summary["total_trades"]),
            "buy_trades": int(summary["buy_trades"]),
            "sell_trades": int(summary["sell_trades"]),
            "updated_at": time.time(),
        }

    def get_snapshot(
        self,
        limit: Optional[int] = None,
        since_stream_idx: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self._ready.is_set():
            return {
                "events": [],
                "validation_events": [],
                "ppo_events": [],
                "summary": None,
                "total_events": 0,
                "has_more": False,
                "loading": True,
                "sync_progress": self._sync_progress,
                "error": self._bootstrap_error,
            }

        if self._bootstrap_error:
            return {
                "events": [],
                "validation_events": [],
                "ppo_events": [],
                "summary": None,
                "total_events": 0,
                "has_more": False,
                "loading": False,
                "error": self._bootstrap_error,
            }

        self.sync()

        active_run_id = self._active_run_id()
        if active_run_id is None:
            return {
                "events": [],
                "validation_events": [],
                "ppo_events": [],
                "summary": None,
                "total_events": 0,
                "has_more": False,
                "loading": False,
            }

        chart_state = self._chart_state_by_run.get(active_run_id)
        if chart_state is None:
            return {
                "events": [],
                "validation_events": [],
                "ppo_events": [],
                "summary": None,
                "total_events": 0,
                "has_more": False,
                "loading": False,
            }

        total_events = chart_state.step_count
        has_more = False
        chart_points = chart_state.chart_points

        if offset is not None and offset >= 0 and limit is not None and limit > 0:
            start = int(offset)
            end = start + int(limit)
            chart_points = chart_points[start:end]
            has_more = end < total_events
        elif limit is not None and limit > 0 and since_stream_idx is None:
            chart_points = chart_points[-int(limit):]

        chart_series = _lttb_downsample(chart_points, CHART_MAX_POINTS, "cumulative_pnl", "seq")
        episode_pnl = sorted(
            chart_state.episode_pnl.values(),
            key=lambda item: int(item.get("episode_label", 0) or 0),
        )

        return {
            "events": [],
            "validation_events": list(self._validation_by_run.get(active_run_id, [])),
            "ppo_events": list(self._ppo_by_run.get(active_run_id, [])),
            "chart_series": chart_series,
            "episode_pnl": episode_pnl,
            "execution_markers": list(chart_state.execution_markers),
            "latest_event": chart_state.latest_row,
            "max_stream_idx": chart_state.max_stream_idx,
            "summary": self._build_summary(active_run_id),
            "total_events": total_events,
            "has_more": has_more,
            "loading": False,
        }


class DashboardState:
    def __init__(
        self,
        events_path: str,
        default_limit: int,
        data_config: Optional[str] = None,
        config_dir: Optional[str] = None,
        backtest_output_root: Optional[str] = None,
    ):
        self.events_path = os.path.abspath(events_path)
        self.default_limit = default_limit
        self.data_config: Optional[str] = os.path.abspath(data_config) if data_config else None
        self.config_dir = os.path.abspath(config_dir or os.path.join(os.path.dirname(__file__), "..", "config"))
        self.backtest_output_root = os.path.abspath(backtest_output_root or "backtest_results")
        self._event_store = EventStore(self.events_path)
        self._lock = threading.Lock()
        self._hydra_lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._jobs_lock = threading.Lock()

    def get_snapshot(
        self,
        limit: Optional[int] = None,
        since_stream_idx: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            window_limit: Optional[int] = None
            if since_stream_idx is None and limit is not None and int(limit) > 0 and offset is None:
                window_limit = int(limit)

            payload = self._event_store.get_snapshot(
                limit=window_limit,
                since_stream_idx=since_stream_idx,
                offset=offset if since_stream_idx is None else None,
            )
            return {
                "events": payload.get("events", []),
                "validation_events": payload.get("validation_events", []),
                "ppo_events": payload.get("ppo_events", []),
                "chart_series": payload.get("chart_series", []),
                "episode_pnl": payload.get("episode_pnl", []),
                "execution_markers": payload.get("execution_markers", []),
                "latest_event": payload.get("latest_event"),
                "max_stream_idx": payload.get("max_stream_idx", -1),
                "summary": payload.get("summary"),
                "total_events": payload.get("total_events", 0),
                "has_more": bool(payload.get("has_more", False)),
                "loading": bool(payload.get("loading", False)),
                "sync_progress": float(payload.get("sync_progress", 0.0) or 0.0),
                "error": payload.get("error"),
                "source_path": self.events_path,
            }

    def _compose_cfg(self, overrides: Optional[List[str]] = None) -> Any:
        if not _HAS_BACKTEST:
            raise RuntimeError(f"Backtest imports failed: {_BACKTEST_IMPORT_ERROR}")
        with self._hydra_lock:
            GlobalHydra.instance().clear()
            with initialize_config_dir(config_dir=self.config_dir, version_base=None):
                return compose(config_name="config", overrides=overrides or [])

    def get_backtest_options(self) -> Dict[str, Any]:
        if not _HAS_BACKTEST:
            return {
                "ok": False,
                "error": f"Backtest imports failed: {_BACKTEST_IMPORT_ERROR}",
                "strategies": [],
            }
        payload: Dict[str, Any] = {
            "ok": True,
            "strategies": BASELINE_STRATEGY_META,
            "baseline_modes": ["random", "sequential_full_test"],
            "default_output_dir": self.backtest_output_root,
            "default_checkpoint_path": os.path.abspath(os.path.join("checkpoints", "checkpoint_best.pth")),
            "default_checkpoint_exists": os.path.exists(os.path.abspath(os.path.join("checkpoints", "checkpoint_best.pth"))),
        }
        try:
            cfg = self._compose_cfg()
            test_days = cfg.data.splits.get("test", [])
            test_day_options = _build_split_day_options(cfg.data, "test")
            payload.update({
                "test_day_count": len(test_days),
                "test_days": test_day_options,
                "default_num_runs": int(getattr(cfg.train, "baseline_runs", 200)),
                "default_baseline_mode": str(getattr(cfg.train, "baseline_mode", "random")),
                "seed": int(getattr(cfg.train, "seed", 42)),
            })
        except Exception as exc:
            payload.update({
                "ok": False,
                "error": str(exc),
                "test_day_count": 0,
                "test_days": [],
            })
        return payload

    def start_backtest(self, request_payload: Dict[str, Any]) -> Dict[str, Any]:
        if not _HAS_BACKTEST:
            raise RuntimeError(f"Backtest imports failed: {_BACKTEST_IMPORT_ERROR}")

        job_id = uuid.uuid4().hex[:12]
        run_dir = os.path.join(self.backtest_output_root, f"run_{time.strftime('%Y%m%d_%H%M%S')}_{job_id}")
        payload = dict(request_payload)
        payload["output_dir"] = run_dir
        payload.setdefault("image_format", "jpg")

        job = {
            "id": job_id,
            "status": "running",
            "created_at": time.time(),
            "updated_at": time.time(),
            "request": payload,
            "result": None,
            "error": None,
            "progress": {
                "phase": "queued",
                "current": 0,
                "total": None,
                "percent": 0,
                "message": "Queued",
            },
        }
        with self._jobs_lock:
            self._jobs[job_id] = job

        thread = threading.Thread(target=self._run_backtest_job, args=(job_id, payload), daemon=True)
        thread.start()
        return self.get_backtest_job(job_id)

    def _update_backtest_progress(self, job_id: str, progress: Dict[str, Any]) -> None:
        current = progress.get("current")
        total = progress.get("total")
        percent = progress.get("percent")
        try:
            current_num = int(current) if current is not None else 0
            total_num = int(total) if total is not None else None
            if percent is None and total_num and total_num > 0:
                percent = round(max(0.0, min(1.0, current_num / total_num)) * 100, 1)
        except (TypeError, ValueError):
            current_num = 0
            total_num = None
            percent = 0

        next_progress = {
            "phase": progress.get("phase") or "running",
            "current": current_num,
            "total": total_num,
            "percent": percent if percent is not None else 0,
            "message": progress.get("message") or "Running backtest",
        }
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["progress"] = next_progress
                job["updated_at"] = time.time()

    def _run_backtest_job(self, job_id: str, payload: Dict[str, Any]) -> None:
        try:
            cfg = self._compose_cfg(payload.get("overrides") or [])
            result = run_baseline_backtest(
                cfg,
                payload,
                progress_callback=lambda progress: self._update_backtest_progress(job_id, progress),
            )
            result["artifacts"] = [
                {
                    "name": name,
                    "url": f"/api/backtest/artifacts/{job_id}/{quote(name)}",
                }
                for name in result.get("artifacts", [])
            ]
            status = "completed"
            error = None
        except Exception as exc:
            result = None
            status = "failed"
            error = {"message": str(exc), "traceback": traceback.format_exc()}

        with self._jobs_lock:
            job = self._jobs[job_id]
            job["status"] = status
            job["updated_at"] = time.time()
            job["result"] = result
            job["error"] = error
            if status == "completed":
                progress = dict(job.get("progress") or {})
                progress.update({
                    "phase": "completed",
                    "current": progress.get("total") or progress.get("current") or 1,
                    "percent": 100,
                    "message": "Backtest completed",
                })
                job["progress"] = progress
            elif status == "failed":
                progress = dict(job.get("progress") or {})
                progress.update({
                    "phase": "failed",
                    "message": error["message"] if error else "Backtest failed",
                })
                job["progress"] = progress

    def get_backtest_job(self, job_id: str) -> Dict[str, Any]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return {"ok": False, "error": "job not found"}
            return {"ok": True, **job}

    def list_backtest_jobs(self) -> Dict[str, Any]:
        with self._jobs_lock:
            jobs = sorted(self._jobs.values(), key=lambda item: item["created_at"], reverse=True)
            return {"ok": True, "jobs": jobs}


class DashboardHandler(BaseHTTPRequestHandler):
    state: DashboardState = None  # type: ignore[assignment]
    static_dir: Optional[str] = None

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        accept_encoding = self.headers.get("Accept-Encoding", "")
        if len(body) > 1_000_000 and "gzip" in accept_encoding.lower():
            body = gzip.compress(body, compresslevel=6)
            content_encoding = "gzip"
        else:
            content_encoding = None

        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        if content_encoding:
            self.send_header("Content-Encoding", content_encoding)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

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
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _serve_backtest_artifact(self, job_id: str, raw_name: str) -> None:
        job_payload = self.state.get_backtest_job(job_id)
        if not job_payload.get("ok"):
            self.send_error(HTTPStatus.NOT_FOUND, "Job not found")
            return
        result = (job_payload.get("result") or {})
        output_dir = result.get("output_dir")
        if not output_dir:
            self.send_error(HTTPStatus.NOT_FOUND, "Artifact not ready")
            return

        name = unquote(raw_name)
        file_path = os.path.abspath(os.path.join(output_dir, name))
        output_root = os.path.abspath(output_dir)
        if not file_path.startswith(output_root + os.sep):
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not os.path.isfile(file_path):
            self.send_error(HTTPStatus.NOT_FOUND, "Artifact not found")
            return

        if file_path.endswith((".jpg", ".jpeg")):
            content_type = "image/jpeg"
        elif file_path.endswith(".png"):
            content_type = "image/png"
        elif file_path.endswith(".csv"):
            content_type = "text/csv; charset=utf-8"
        elif file_path.endswith(".json"):
            content_type = "application/json; charset=utf-8"
        elif file_path.endswith(".txt"):
            content_type = "text/plain; charset=utf-8"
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

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/health":
            self._send_json({"ok": True, "ts": time.time(), "events_path": self.state.events_path})
            return

        if route == "/api/market-ohlc":
            if not self.state.data_config or not os.path.exists(self.state.data_config):
                self._send_json({"candles": [], "error": "data config not found; pass --data-config"})
                return
            query = parse_qs(parsed.query)
            split = query.get("split", ["train"])[0]
            try:
                interval_sec = max(1, int(query.get("interval", ["3600"])[0]))
            except ValueError:
                interval_sec = 3600
            cache_key = (self.state.data_config, split, interval_sec)
            with _market_ohlc_lock:
                if cache_key not in _market_ohlc_cache:
                    try:
                        _market_ohlc_cache[cache_key] = _build_market_ohlc(
                            self.state.data_config, split, interval_sec
                        )
                        print(
                            f"[market-ohlc] Cached {len(_market_ohlc_cache[cache_key])} "
                            f"{interval_sec}s bars for split={split}"
                        )
                    except Exception as exc:
                        print(f"[market-ohlc] ERROR: {exc}")
                        _market_ohlc_cache[cache_key] = []
                candles = _market_ohlc_cache[cache_key]
            self._send_json({"candles": candles, "interval": interval_sec, "split": split})
            return

        if route == "/api/market-midprice":
            if not self.state.data_config or not os.path.exists(self.state.data_config):
                self._send_json({"rows": [], "error": "data config not found; pass --data-config"})
                return
            query = parse_qs(parsed.query)
            split = query.get("split", ["train"])[0]
            try:
                max_points = max(100, int(query.get("max_points", ["10000"])[0]))
            except ValueError:
                max_points = 10000
            cache_key = (self.state.data_config, split, max_points)
            with _market_midprice_lock:
                if cache_key not in _market_midprice_cache:
                    try:
                        _market_midprice_cache[cache_key] = _build_market_midprice(
                            self.state.data_config, split, max_points
                        )
                    except Exception as exc:
                        print(f"[market-midprice] ERROR: {exc}")
                        _market_midprice_cache[cache_key] = []
                rows = _market_midprice_cache[cache_key]
            self._send_json({"rows": rows, "split": split})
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
            since_arg = query.get("since_stream_idx", [None])[0]
            since_stream_idx = None
            if since_arg is not None:
                try:
                    since_stream_idx = int(since_arg)
                except ValueError:
                    since_stream_idx = None
            offset_arg = query.get("offset", [None])[0]
            offset = None
            if offset_arg is not None:
                try:
                    offset = int(offset_arg)
                except ValueError:
                    offset = None
            snapshot = self.state.get_snapshot(
                limit=limit,
                since_stream_idx=since_stream_idx,
                offset=offset,
            )
            self._send_json(snapshot)
            return

        if route == "/api/backtest/options":
            self._send_json(self.state.get_backtest_options())
            return

        if route == "/api/backtest/jobs":
            self._send_json(self.state.list_backtest_jobs())
            return

        if route.startswith("/api/backtest/jobs/"):
            job_id = route.rsplit("/", 1)[-1]
            payload = self.state.get_backtest_job(job_id)
            status = HTTPStatus.OK if payload.get("ok") else HTTPStatus.NOT_FOUND
            self._send_json(payload, status=status)
            return

        if route.startswith("/api/backtest/artifacts/"):
            rest = route[len("/api/backtest/artifacts/"):]
            if "/" not in rest:
                self.send_error(HTTPStatus.NOT_FOUND, "Artifact not found")
                return
            job_id, raw_name = rest.split("/", 1)
            self._serve_backtest_artifact(job_id, raw_name)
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

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/backtest/run":
            try:
                payload = self._read_json_body()
                job = self.state.start_backtest(payload)
                self._send_json(job, status=HTTPStatus.ACCEPTED)
            except Exception as exc:
                self._send_json(
                    {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
                    status=HTTPStatus.BAD_REQUEST,
                )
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
    parser.add_argument(
        "--data-config",
        default="config/data/data.yaml",
        help="Path to data config YAML (used to serve full market OHLC via /api/market-ohlc)",
    )
    parser.add_argument(
        "--config-dir",
        default="config",
        help="Hydra config directory used for GUI baseline backtests",
    )
    parser.add_argument(
        "--backtest-output-root",
        default="backtest_results",
        help="Directory where GUI baseline backtest runs save JPG plots and statistics",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    state = DashboardState(
        events_path=args.events_path,
        default_limit=args.default_limit,
        data_config=args.data_config,
        config_dir=args.config_dir,
        backtest_output_root=args.backtest_output_root,
    )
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
