"""Compact JSONL codec for dashboard events"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

COMPACT_FORMAT = "c1"
_SIDE_TO_CHAR = {"buy": "b", "sell": "s", "b": "b", "s": "s"}
_CHAR_TO_SIDE = {"b": "buy", "s": "sell"}


def _num(value: Any) -> Any:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if number != number:  # NaN
        return None
    if abs(number - round(number)) < 1e-9:
        return int(round(number))
    return round(number, 6)


def _omit_zero(mapping: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in mapping.items()
        if value is not None and value != "" and value != 0 and value != 0.0 and value != False
    }


def is_compact_event(payload: Dict[str, Any]) -> bool:
    tag = payload.get("t")
    return tag in {"m", "s", "es", "v", "p"}


def encode_trades(trades: List[Any]) -> List[List[Any]]:
    encoded: List[List[Any]] = []
    for trade in trades or []:
        if isinstance(trade, (list, tuple)) and len(trade) >= 3:
            side = _SIDE_TO_CHAR.get(str(trade[0]).lower(), str(trade[0])[:1])
            encoded.append([side, _num(trade[1]), _num(trade[2])])
            continue
        if not isinstance(trade, dict):
            continue
        side = _SIDE_TO_CHAR.get(str(trade.get("side", "")).lower(), "b")
        encoded.append([side, _num(trade.get("price")), _num(trade.get("volume"))])
    return encoded


def decode_trades(trades: Any, data_ts: Optional[float]) -> List[Dict[str, Any]]:
    if not trades:
        return []
    decoded: List[Dict[str, Any]] = []
    for trade in trades:
        if isinstance(trade, dict):
            decoded.append(
                {
                    "side": str(trade.get("side", "")),
                    "price": float(trade.get("price", 0) or 0),
                    "volume": float(trade.get("volume", 0) or 0),
                    "data_ts": trade.get("data_ts", data_ts),
                    "kind": trade.get("kind"),
                }
            )
            continue
        if isinstance(trade, (list, tuple)) and len(trade) >= 3:
            side = _CHAR_TO_SIDE.get(str(trade[0]), str(trade[0]))
            decoded.append(
                {
                    "side": side,
                    "price": float(trade[1]),
                    "volume": float(trade[2]),
                    "data_ts": data_ts,
                    "kind": None,
                }
            )
    return decoded


def encode_step_event(
    *,
    stream_idx: int,
    episode_id: int,
    data_ts: Optional[float],
    reward: float,
    inventory: float,
    pnl: float,
    cumulative_pnl: float,
    mid_price: float,
    market_bid: float,
    market_ask: float,
    agent_bid: Optional[float] = None,
    agent_ask: Optional[float] = None,
    step_requested_volume: float = 0.0,
    step_executed_volume: float = 0.0,
    step_fill_ratio: float = 0.0,
    n_trades_step: int = 0,
    executed_trades: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    payload = _omit_zero(
        {
            "t": "s",
            "i": int(stream_idx),
            "ep": int(episode_id),
            "dts": _num(data_ts),
            "r": _num(reward),
            "inv": _num(inventory),
            "p": _num(pnl),
            "cp": _num(cumulative_pnl),
            "mid": _num(mid_price),
            "mb": _num(market_bid),
            "ma": _num(market_ask),
            "ab": _num(agent_bid),
            "aa": _num(agent_ask),
            "rqv": _num(step_requested_volume),
            "exv": _num(step_executed_volume),
            "fr": _num(step_fill_ratio),
            "nt": int(n_trades_step),
        }
    )
    trades = encode_trades(executed_trades or [])
    if trades:
        payload["tr"] = trades
    return payload


def encode_episode_start_event(
    *,
    episode_id: int,
    data_ts: Optional[float],
    mid: float,
    inventory: float,
    cumulative_pnl: float,
) -> Dict[str, Any]:
    return _omit_zero(
        {
            "t": "es",
            "ep": int(episode_id),
            "dts": _num(data_ts),
            "mid": _num(mid),
            "inv": _num(inventory),
            "cp": _num(cumulative_pnl),
        }
    )


def encode_validation_event(
    *,
    val_idx: int,
    train_step: int,
    train_episode_id: int,
    val_mean_pnl: float,
    val_mean_pnl_ema: float,
    val_cumulative_pnl: float,
    val_episodes_count: int,
    is_new_best: bool,
) -> Dict[str, Any]:
    payload = {
        "t": "v",
        "vi": int(val_idx),
        "ts": int(train_step),
        "ep": int(train_episode_id),
        "mp": _num(val_mean_pnl),
        "me": _num(val_mean_pnl_ema),
        "cp": _num(val_cumulative_pnl),
        "ne": int(val_episodes_count),
    }
    if is_new_best:
        payload["best"] = 1
    return payload


def encode_ppo_event(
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
    wall_ts: Optional[float] = None,
) -> Dict[str, Any]:
    payload = {
        "t": "p",
        "wts": _num(wall_ts if wall_ts is not None else time.time()),
        "st": int(train_step),
        "ep": int(train_episode_id),
        "pu": int(ppo_updates),
        "bs": int(ppo_batch_size),
        "pl": _num(pi_loss),
        "vl": _num(v_loss),
        "en": _num(entropy),
        "kl": _num(approx_kl),
        "cf": _num(clip_fraction),
        "lr": _num(learning_rate),
    }
    if a1_mean is not None:
        payload["a1"] = _num(a1_mean)
    if a1_std is not None:
        payload["a1s"] = _num(a1_std)
    if a2_mean is not None:
        payload["a2"] = _num(a2_mean)
    if a2_std is not None:
        payload["a2s"] = _num(a2_std)
    return payload


def encode_meta_event(*, created_at: float, path: str) -> Dict[str, Any]:
    return {
        "t": "m",
        "fmt": COMPACT_FORMAT,
        "at": _num(created_at),
        "path": path,
    }


def decode_event(payload: Dict[str, Any], run_id: Optional[str] = None) -> Dict[str, Any]:
    if not is_compact_event(payload):
        if run_id and payload.get("run_id") is None:
            payload = dict(payload)
            payload["run_id"] = run_id
        return payload

    tag = payload.get("t")
    rid = payload.get("rid", run_id)

    if tag == "m":
        return {
            "type": "meta",
            "created_at": payload.get("at"),
            "path": payload.get("path"),
            "format": payload.get("fmt", COMPACT_FORMAT),
            "run_id": rid,
        }

    if tag == "es":
        return {
            "type": "episode_start",
            "episode_id": payload.get("ep"),
            "data_ts": payload.get("dts"),
            "mid": payload.get("mid"),
            "inventory": payload.get("inv", 0),
            "cumulative_pnl": payload.get("cp", 0),
            "run_id": rid,
        }

    if tag == "v":
        return {
            "type": "validation",
            "val_idx": payload.get("vi"),
            "train_step": payload.get("ts"),
            "train_episode_id": payload.get("ep"),
            "val_mean_pnl": payload.get("mp"),
            "val_mean_pnl_ema": payload.get("me"),
            "val_cumulative_pnl": payload.get("cp"),
            "val_episodes_count": payload.get("ne", 0),
            "is_new_best": bool(payload.get("best")),
            "run_id": rid,
        }

    if tag == "p":
        return {
            "type": "ppo",
            "ts": payload.get("wts"),
            "train_step": payload.get("st"),
            "train_episode_id": payload.get("ep"),
            "ppo_updates": payload.get("pu"),
            "ppo_batch_size": payload.get("bs"),
            "pi_loss": payload.get("pl"),
            "v_loss": payload.get("vl"),
            "entropy": payload.get("en"),
            "approx_kl": payload.get("kl"),
            "clip_fraction": payload.get("cf"),
            "learning_rate": payload.get("lr"),
            "a1_mean": payload.get("a1"),
            "a1_std": payload.get("a1s"),
            "a2_mean": payload.get("a2"),
            "a2_std": payload.get("a2s"),
            "run_id": rid,
        }

    data_ts = payload.get("dts")
    return {
        "type": "step",
        "stream_idx": payload.get("i"),
        "episode_id": payload.get("ep"),
        "data_ts": data_ts,
        "reward": payload.get("r", 0.0),
        "inventory": payload.get("inv", 0.0),
        "pnl": payload.get("p", 0.0),
        "cumulative_pnl": payload.get("cp", 0.0),
        "mid_price": payload.get("mid"),
        "market_bid": payload.get("mb"),
        "market_ask": payload.get("ma"),
        "agent_bid": payload.get("ab"),
        "agent_ask": payload.get("aa"),
        "step_requested_volume": float(payload.get("rqv", 0.0) or 0.0),
        "step_executed_volume": float(payload.get("exv", 0.0) or 0.0),
        "step_fill_ratio": payload.get("fr", 0.0),
        "n_trades_step": payload.get("nt", 0),
        "executed_trades": decode_trades(payload.get("tr"), data_ts),
        "run_id": rid,
    }
