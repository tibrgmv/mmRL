import os
import time
import logging
import warnings
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams.update({"figure.max_open_warning": 0})

try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich import box
    RICH_AVAILABLE = True
except Exception:
    RICH_AVAILABLE = False


class Logger:
    def __init__(self, cfg: Any, max_updates: Optional[int] = None):
        self.cfg = cfg
        self.max_updates = max_updates
        self.exp = None
        self.enabled = False

        comet_cfg = getattr(cfg, "comet", None)
        if comet_cfg is None:
            comet_cfg = cfg

        enabled = bool(getattr(comet_cfg, "enabled", False))
        api_key = getattr(comet_cfg, "api_key", None)
        self.enabled = bool(enabled and api_key)
        if enabled:
            self._init_comet(comet_cfg)

        # local live monitoring -----------------------------------------------------
        self.step = 0
        self.start_time = time.time()
        self.last_update_time = time.time()
        self.update_interval = 1.0
        self.current_metrics: Dict[str, float] = {}
        self.metrics_history: Dict[str, deque] = {
            "pnl": deque(maxlen=100),
            "nd_pnl": deque(maxlen=100),
            "pnlmap": deque(maxlen=100),
            "pr": deque(maxlen=100),
            "inv_mean": deque(maxlen=100),
            "inv_abs_mean": deque(maxlen=100),
            "trades": deque(maxlen=100),
            "a1_mean": deque(maxlen=100),
            "a2_mean": deque(maxlen=100),
            "fill_ratio": deque(maxlen=100),
            "partial_fill_rate": deque(maxlen=100),
            "liquidity_limited_rate": deque(maxlen=100),
        }
        self.console = Console() if RICH_AVAILABLE else None
        self.live = None
        if RICH_AVAILABLE and self.console is not None:
            self.live = Live(console=self.console, refresh_per_second=1, screen=False)
            self.live.start()

        self.plot_every = int(getattr(comet_cfg, "plot_every", 0) or 0)
        self.max_plot_points = int(getattr(comet_cfg, "max_plot_points", 500) or 500)

    def _init_comet(self, comet_cfg: Any) -> None:
        try:
            from comet_ml import Experiment  # type: ignore

            api_key = getattr(comet_cfg, "api_key", None)
            project = getattr(comet_cfg, "project", "mmrl")
            workspace = getattr(comet_cfg, "workspace", None)
            tags = list(getattr(comet_cfg, "tags", []))

            self.exp = Experiment(
                api_key=api_key,
                project_name=project,
                workspace=workspace,
                auto_metric_logging=False,
                auto_output_logging="simple",
                parse_args=False,
                disabled=not bool(api_key),
            )
            logging.getLogger("comet_ml").setLevel(logging.ERROR)
            for tag in tags:
                self.exp.add_tag(str(tag))
        except Exception as exc:
            print(f"WARNING: Failed to initialize Comet logger: {exc}")
            self.exp = None

    def should_log_plots(self, step: int) -> bool:
        if self.plot_every <= 0:
            return False
        return int(step) % self.plot_every == 0

    def _downsample_plot_buf(self, buf: List[Any]) -> List[Any]:
        max_pts = max(1, self.max_plot_points)
        if len(buf) <= max_pts:
            return buf
        idx = np.linspace(0, len(buf) - 1, max_pts, dtype=int)
        return [buf[i] for i in idx]

    def log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        cleaned: Dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                if np.isfinite(float(value)):
                    cleaned[key] = float(value)

        self.step = int(step)
        for key, value in cleaned.items():
            self.current_metrics[key] = value
            if key in self.metrics_history:
                self.metrics_history[key].append(value)

        if self.exp is not None and cleaned:
            self.exp.log_metrics(cleaned, step=step)

        current_time = time.time()
        if current_time - self.last_update_time >= self.update_interval:
            self._print_metrics()
            self.last_update_time = current_time

    def log_params(self, params: Dict[str, Any]) -> None:
        if self.exp is not None:
            self.exp.log_parameters(params)

    def set_name(self, name: str) -> None:
        if self.exp is not None:
            self.exp.set_name(name)

    def log_asset(self, path: str) -> None:
        if self.exp is not None and os.path.exists(path):
            self.exp.log_asset(path)

    def log_prices_plot(self, prices_buf: List[Dict[str, Any]], step: int, prefix: str = "") -> None:
        if not prices_buf:
            return
        prices_buf = self._downsample_plot_buf(prices_buf)

        mid = np.array([_safe_num(p.get("mid_price")) for p in prices_buf], dtype=float)
        market_bid = np.array([_safe_num(p.get("market_bid")) for p in prices_buf], dtype=float)
        market_ask = np.array([_safe_num(p.get("market_ask")) for p in prices_buf], dtype=float)

        agent_bid = []
        agent_ask = []
        for p in prices_buf:
            qb = bool(p.get("quote_bid", True))
            qa = bool(p.get("quote_ask", True))
            bid = _safe_num(p.get("agent_bid")) if qb else np.nan
            ask = _safe_num(p.get("agent_ask")) if qa else np.nan
            agent_bid.append(bid)
            agent_ask.append(ask)

        agent_bid_arr = np.array(agent_bid, dtype=float)
        agent_ask_arr = np.array(agent_ask, dtype=float)
        x = np.arange(len(prices_buf))

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(x, mid, color="black", linewidth=1.6, alpha=0.9, label="Mid Price")
        ax.plot(x, market_bid, color="#d62728", linewidth=1.0, alpha=0.6, label="Market Bid")
        ax.plot(x, market_ask, color="#2ca02c", linewidth=1.0, alpha=0.6, label="Market Ask")
        ax.plot(x, agent_bid_arr, color="#ff6b6b", linewidth=1.0, alpha=0.9, label="Agent Bid")
        ax.plot(x, agent_ask_arr, color="#51cf66", linewidth=1.0, alpha=0.9, label="Agent Ask")

        ax.set_title("Price Visualization: Mid Price and Agent Quotes", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left")
        fig.tight_layout()

        fig_name = f"{prefix}prices_plot_step_{step}"
        self._log_figure(fig, fig_name, step)

    def log_trades_plot(self, trades_buf: List[Dict[str, Any]], step: int, prefix: str = "") -> None:
        if not trades_buf:
            return
        trades_buf = self._downsample_plot_buf(trades_buf)

        x = np.arange(len(trades_buf))
        mid = np.array([_safe_num(p.get("mid_price")) for p in trades_buf], dtype=float)
        market_bid = np.array([_safe_num(p.get("market_bid")) for p in trades_buf], dtype=float)
        market_ask = np.array([_safe_num(p.get("market_ask")) for p in trades_buf], dtype=float)

        buy_x: List[int] = []
        buy_y: List[float] = []
        sell_x: List[int] = []
        sell_y: List[float] = []
        total_exec = 0

        for i, row in enumerate(trades_buf):
            for t in row.get("trades", []):
                side = str(t.get("side", "")).lower()
                px = _safe_num(t.get("price"))
                if not np.isfinite(px):
                    continue
                if side == "buy":
                    buy_x.append(i)
                    buy_y.append(px)
                    total_exec += 1
                elif side == "sell":
                    sell_x.append(i)
                    sell_y.append(px)
                    total_exec += 1

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(x, mid, color="black", linewidth=1.4, alpha=0.9, label="Mid Price")
        ax.plot(x, market_bid, color="#d62728", linewidth=0.9, alpha=0.55, label="Market Bid")
        ax.plot(x, market_ask, color="#2ca02c", linewidth=0.9, alpha=0.55, label="Market Ask")

        if buy_x:
            ax.scatter(buy_x, buy_y, s=30, marker="^", color="#2ca02c", alpha=0.9, label="Buy Executions", zorder=3)
        if sell_x:
            ax.scatter(sell_x, sell_y, s=30, marker="v", color="#d62728", alpha=0.9, label="Sell Executions", zorder=3)

        ax.set_title(f"Trade Executions by Step (fills={total_exec})", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left")
        fig.tight_layout()

        fig_name = f"{prefix}trades_plot_step_{step}"
        self._log_figure(fig, fig_name, step)

    def log_fill_plot(self, fill_buf: List[Dict[str, Any]], step: int, prefix: str = "") -> None:
        if not fill_buf:
            return
        fill_buf = self._downsample_plot_buf(fill_buf)

        x = np.arange(len(fill_buf))
        requested = np.array([max(0.0, _safe_num(p.get("requested_volume"))) for p in fill_buf], dtype=float)
        executed = np.array([max(0.0, _safe_num(p.get("executed_volume"))) for p in fill_buf], dtype=float)
        fill_ratio = np.divide(executed, np.maximum(requested, 1e-8), out=np.zeros_like(executed), where=requested > 0)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        ax1.plot(x, requested, color="#1f77b4", linewidth=1.2, alpha=0.9, label="Requested Volume")
        ax1.plot(x, executed, color="#2ca02c", linewidth=1.2, alpha=0.9, label="Executed Volume")
        ax1.set_title("Liquidity and Fill Volume by Step", fontweight="bold")
        ax1.set_ylabel("Volume")
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper left")

        ax2.plot(x, fill_ratio, color="#ff7f0e", linewidth=1.2, alpha=0.95, label="Step Fill Ratio")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Fill Ratio")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="upper left")

        fig.tight_layout()
        fig_name = f"{prefix}fill_plot_step_{step}"
        self._log_figure(fig, fig_name, step)

    def _log_figure(self, fig: plt.Figure, figure_name: str, step: int) -> None:
        if self.exp is not None:
            self.exp.log_figure(figure_name=figure_name, figure=fig, step=step)
        else:
            out_dir = os.path.join(os.getcwd(), "local_plots")
            os.makedirs(out_dir, exist_ok=True)
            fig.savefig(os.path.join(out_dir, f"{figure_name}.png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    def close(self) -> None:
        if self.live is not None:
            self.live.stop()
            self.live = None
        self._print_metrics(force_plain=not RICH_AVAILABLE)
        if self.exp is not None:
            try:
                self.exp.end()
            except Exception:
                pass

    def _print_metrics(self, force_plain: bool = False) -> None:
        if force_plain or not RICH_AVAILABLE or self.console is None:
            msg = f"[step {self.step}/{self.max_updates}]"
            if "pnl" in self.current_metrics:
                msg += f" pnl={self.current_metrics['pnl']:.4f}"
            if "nd_pnl" in self.current_metrics:
                msg += f" nd_pnl={self.current_metrics['nd_pnl']:.4f}"
            if "pr" in self.current_metrics:
                msg += f" pr={self.current_metrics['pr']:.6f}"
            if "fill_ratio" in self.current_metrics:
                msg += f" fill={self.current_metrics['fill_ratio']:.3f}"
            print(msg)
            return

        table = Table(
            title=f"Training Metrics | Step {self.step}/{self.max_updates}",
            show_header=True,
            header_style="bold magenta",
            box=box.ROUNDED,
            border_style="blue",
        )
        table.add_column("Metric", style="cyan", no_wrap=True, width=22)
        table.add_column("Current", style="green", justify="right", width=14)
        table.add_column("Mean(100)", style="yellow", justify="right", width=14)

        for key, label in (
            ("pnl", "PNL"),
            ("nd_pnl", "ND_PNL"),
            ("pnlmap", "PNL/MAP"),
            ("pr", "Profit Ratio"),
            ("inv_mean", "Inv Mean"),
            ("inv_abs_mean", "Inv Abs Mean"),
            ("trades", "Trades"),
            ("a1_mean", "Action 1 Mean"),
            ("a2_mean", "Action 2 Mean"),
            ("fill_ratio", "Fill Ratio"),
            ("partial_fill_rate", "Partial Fill Rate"),
            ("liquidity_limited_rate", "Liq-Limited Rate"),
        ):
            if key in self.current_metrics:
                hist = list(self.metrics_history.get(key, []))
                cur = self.current_metrics[key]
                avg = (sum(hist) / len(hist)) if hist else float("nan")
                table.add_row(label, f"{cur:.6f}", f"{avg:.6f}" if np.isfinite(avg) else "N/A")

        elapsed = max(0.0, time.time() - self.start_time)
        speed = (self.step / elapsed) if elapsed > 0 else 0.0
        table.add_row("Elapsed", f"{elapsed:.1f}s", "")
        table.add_row("Speed", f"{speed:.2f} step/s", "")
        if self.max_updates:
            progress = 100.0 * self.step / max(1, self.max_updates)
            table.add_row("Progress", f"{progress:.1f}%", f"{self.step}/{self.max_updates}")

        if self.live is not None:
            self.live.update(table)
        else:
            self.console.print(table)


def _safe_num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(v):
        return np.nan
    return v