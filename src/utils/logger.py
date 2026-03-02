import os
import time
import warnings
from collections import deque
from typing import Dict, Optional, List
from comet_ml import Experiment
import logging
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=UserWarning)
plt.rcParams.update({'figure.max_open_warning': 0})

try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

class Logger:
    def __init__(self, cfg, max_updates: int = 1000):
        self.enabled = cfg.enabled and bool(cfg.api_key)
        if self.enabled:
            # suppress Comet ML warnings
            logging.getLogger('comet_ml').setLevel(logging.ERROR)
            self.exp = Experiment(
                project_name=cfg.project, 
                workspace=cfg.workspace, 
                auto_param_logging=False, 
                auto_metric_logging=False,
                log_code=False 
            )
            for t in cfg.tags: self.exp.add_tag(t)
        else:
            self.exp = None

        # for beautiful output
        self.console = Console() if RICH_AVAILABLE else None
        self.max_updates = max_updates
        self.step = 0
        self.start_time = time.time()
        self.last_update_time = time.time()
        self.update_interval = 1.0  # Update every second
        
        self.metrics_history = {
            'pnl': deque(maxlen=100),
            'nd_pnl': deque(maxlen=100),
            'pnlmap': deque(maxlen=100),
            'pr': deque(maxlen=100),
            'inv_mean': deque(maxlen=100),
            'inv_abs_mean': deque(maxlen=100),
            'trades': deque(maxlen=100),
            'a1_mean': deque(maxlen=100),
            'a2_mean': deque(maxlen=100),
            'avg_spread': deque(maxlen=100),
            'inv_max': deque(maxlen=100),
            'inv_nonzero_pct': deque(maxlen=100),
        }
        self.current_metrics = {}
        
        # live for smooth updates
        self.live = None
        if RICH_AVAILABLE:
            self.live = Live(console=self.console, refresh_per_second=1, screen=False)
            self.live.start()

    def log_metrics(self, d: Dict, step: Optional[int] = None):
        if self.exp: 
            self.exp.log_metrics(d, step=step)
        
        if step is not None:
            self.step = step
        
        # update current metrics
        for key, value in d.items():
            if key in self.metrics_history:
                self.metrics_history[key].append(value)
            self.current_metrics[key] = value
        
        # output updates every second
        current_time = time.time()
        if current_time - self.last_update_time >= self.update_interval:
            self._print_metrics()
            self.last_update_time = current_time

    def _print_metrics(self):
        if not RICH_AVAILABLE or not self.console:
            print(f"\n[Step {self.step}/{self.max_updates}]", end=" ")
            if 'pnl' in self.current_metrics:
                print(f"PNL: {self.current_metrics.get('pnl', 0):.4f}", end=" ")
            if 'nd_pnl' in self.current_metrics:
                print(f"ND_PNL: {self.current_metrics.get('nd_pnl', 0):.4f}", end=" ")
            if 'pr' in self.current_metrics:
                print(f"PR: {self.current_metrics.get('pr', 0):.6f}", end=" ")
            print()
            return
        
        # create metrics table
        table = Table(
            title=f"📊 Training Metrics | Step {self.step}/{self.max_updates}", 
            show_header=True, 
            header_style="bold magenta",
            box=box.ROUNDED,
            border_style="blue"
        )
        table.add_column("Metric", style="cyan", no_wrap=True, width=20)
        table.add_column("Current Value", style="green", justify="right", width=15)
        table.add_column("Mean (100)", style="yellow", justify="right", width=15)
        table.add_column("Min", style="red", justify="right", width=12)
        table.add_column("Max", style="green", justify="right", width=12)
        
        # financial metrics
        if 'pnl' in self.current_metrics:
            pnl = self.current_metrics['pnl']
            pnl_hist = list(self.metrics_history['pnl'])
            table.add_row(
                "💰 PNL",
                f"{pnl:.4f}",
                f"{sum(pnl_hist)/len(pnl_hist):.4f}" if pnl_hist else "N/A",
                f"{min(pnl_hist):.4f}" if pnl_hist else "N/A",
                f"{max(pnl_hist):.4f}" if pnl_hist else "N/A"
            )
        
        if 'nd_pnl' in self.current_metrics:
            nd_pnl = self.current_metrics['nd_pnl']
            nd_pnl_hist = list(self.metrics_history['nd_pnl'])
            table.add_row(
                "📈 ND_PNL",
                f"{nd_pnl:.4f}",
                f"{sum(nd_pnl_hist)/len(nd_pnl_hist):.4f}" if nd_pnl_hist else "N/A",
                f"{min(nd_pnl_hist):.4f}" if nd_pnl_hist else "N/A",
                f"{max(nd_pnl_hist):.4f}" if nd_pnl_hist else "N/A"
            )
        
        if 'pnlmap' in self.current_metrics:
            pnlmap = self.current_metrics['pnlmap']
            pnlmap_hist = list(self.metrics_history['pnlmap'])
            table.add_row(
                "🗺️  PNL/MAP",
                f"{pnlmap:.6f}",
                f"{sum(pnlmap_hist)/len(pnlmap_hist):.6f}" if pnlmap_hist else "N/A",
                f"{min(pnlmap_hist):.6f}" if pnlmap_hist else "N/A",
                f"{max(pnlmap_hist):.6f}" if pnlmap_hist else "N/A"
            )
        
        if 'pr' in self.current_metrics:
            pr = self.current_metrics['pr']
            pr_hist = list(self.metrics_history['pr'])
            table.add_row(
                "💵 Profit Ratio",
                f"{pr:.6f}",
                f"{sum(pr_hist)/len(pr_hist):.6f}" if pr_hist else "N/A",
                f"{min(pr_hist):.6f}" if pr_hist else "N/A",
                f"{max(pr_hist):.6f}" if pr_hist else "N/A"
            )
        
        # average spread
        if 'avg_spread' in self.current_metrics:
            avg_spread = self.current_metrics['avg_spread']
            avg_spread_hist = list(self.metrics_history['avg_spread'])
            table.add_row(
                "📏 Avg Spread",
                f"{avg_spread:.6f}",
                f"{sum(avg_spread_hist)/len(avg_spread_hist):.6f}" if avg_spread_hist else "N/A",
                f"{min(avg_spread_hist):.6f}" if avg_spread_hist else "N/A",
                f"{max(avg_spread_hist):.6f}" if avg_spread_hist else "N/A"
            )
        
        # inventory metrics
        if 'inv_mean' in self.current_metrics:
            inv_mean = self.current_metrics['inv_mean']
            inv_mean_hist = list(self.metrics_history['inv_mean'])
            table.add_row(
                "📦 Inv Mean",
                f"{inv_mean:.4f}",
                f"{sum(inv_mean_hist)/len(inv_mean_hist):.4f}" if inv_mean_hist else "N/A",
                f"{min(inv_mean_hist):.4f}" if inv_mean_hist else "N/A",
                f"{max(inv_mean_hist):.4f}" if inv_mean_hist else "N/A"
            )
        
        if 'inv_abs_mean' in self.current_metrics:
            inv_abs = self.current_metrics['inv_abs_mean']
            inv_abs_hist = list(self.metrics_history['inv_abs_mean'])
            table.add_row(
                "📦 Inv Abs Mean",
                f"{inv_abs:.4f}",
                f"{sum(inv_abs_hist)/len(inv_abs_hist):.4f}" if inv_abs_hist else "N/A",
                f"{min(inv_abs_hist):.4f}" if inv_abs_hist else "N/A",
                f"{max(inv_abs_hist):.4f}" if inv_abs_hist else "N/A"
            )
        
        # additional inventory metrics
        if 'inv_max' in self.current_metrics:
            inv_max = self.current_metrics['inv_max']
            inv_max_hist = list(self.metrics_history['inv_max'])
            table.add_row(
                "📦 Inv Max",
                f"{inv_max:.2f}",
                f"{sum(inv_max_hist)/len(inv_max_hist):.2f}" if inv_max_hist else "N/A",
                f"{min(inv_max_hist):.2f}" if inv_max_hist else "N/A",
                f"{max(inv_max_hist):.2f}" if inv_max_hist else "N/A"
            )
        
        if 'inv_nonzero_pct' in self.current_metrics:
            inv_nz_pct = self.current_metrics['inv_nonzero_pct']
            inv_nz_pct_hist = list(self.metrics_history['inv_nonzero_pct'])
            table.add_row(
                "📦 Inv NonZero %",
                f"{inv_nz_pct*100:.3f}%",
                f"{sum(inv_nz_pct_hist)/len(inv_nz_pct_hist)*100:.3f}%" if inv_nz_pct_hist else "N/A",
                f"{min(inv_nz_pct_hist)*100:.3f}%" if inv_nz_pct_hist else "N/A",
                f"{max(inv_nz_pct_hist)*100:.3f}%" if inv_nz_pct_hist else "N/A"
            )
        
        # action metrics
        if 'a1_mean' in self.current_metrics:
            a1 = self.current_metrics['a1_mean']
            a1_hist = list(self.metrics_history['a1_mean'])
            table.add_row(
                "🎯 Action 1 (Bias)",
                f"{a1:.4f}",
                f"{sum(a1_hist)/len(a1_hist):.4f}" if a1_hist else "N/A",
                f"{min(a1_hist):.4f}" if a1_hist else "N/A",
                f"{max(a1_hist):.4f}" if a1_hist else "N/A"
            )
        
        if 'a2_mean' in self.current_metrics:
            a2 = self.current_metrics['a2_mean']
            a2_hist = list(self.metrics_history['a2_mean'])
            table.add_row(
                "🎯 Action 2 (Spread)",
                f"{a2:.4f}",
                f"{sum(a2_hist)/len(a2_hist):.4f}" if a2_hist else "N/A",
                f"{min(a2_hist):.4f}" if a2_hist else "N/A",
                f"{max(a2_hist):.4f}" if a2_hist else "N/A"
            )
        
        # trading metrics
        if 'trades' in self.current_metrics:
            trades = self.current_metrics['trades']
            trades_hist = list(self.metrics_history['trades'])
            table.add_row(
                "🔄 Trades",
                f"{trades:.0f}",
                f"{sum(trades_hist)/len(trades_hist):.1f}" if trades_hist else "N/A",
                f"{min(trades_hist):.0f}" if trades_hist else "N/A",
                f"{max(trades_hist):.0f}" if trades_hist else "N/A"
            )
        
        # training time
        elapsed = time.time() - self.start_time
        table.add_row(
            "⏱️  Training Time",
            f"{elapsed:.1f}s",
            f"{elapsed/60:.1f}m" if elapsed > 60 else "N/A",
            "",
            ""
        )
        
        # training speed and progress
        steps_per_sec = 0.0
        if self.step > 0:
            steps_per_sec = self.step / elapsed
            table.add_row(
                "⚡ Speed",
                f"{steps_per_sec:.2f} step/s",
                "",
                "",
                ""
            )
        
        # training progress
        progress_pct = (self.step / self.max_updates * 100) if self.max_updates > 0 else 0
        remaining_steps = max(0, self.max_updates - self.step)
        if self.step > 0 and steps_per_sec > 0:
            eta_seconds = remaining_steps / steps_per_sec
            eta_str = f"{eta_seconds/60:.1f}m" if eta_seconds > 60 else f"{eta_seconds:.0f}s"
        else:
            eta_str = "N/A"
        
        table.add_row(
            "📊 Progress",
            f"{progress_pct:.1f}%",
            f"{self.step}/{self.max_updates}",
            f"Remaining: {remaining_steps}",
            f"ETA: {eta_str}"
        )
        
        if self.live:
            self.live.update(table)
        else:
            self.console.print(table)

    def log_params(self, d):
        if self.exp: 
            self.exp.log_parameters(d)

    def set_name(self, n):
        if self.exp: 
            self.exp.set_name(n)
        
    def log_asset(self, path):
        if self.exp and os.path.exists(path): 
            self.exp.log_asset(path)
    
    def log_prices_plot(self, prices_buf: List[Dict], step: Optional[int] = None, prefix: str = ""):
        """
        Logs price plot to Comet ML.
        
        Args:
            prices_buf: List of dictionaries with keys 
                       'mid_price', 'agent_bid', 'agent_ask', 
                       'market_bid', 'market_ask'
            step: Step number for logging
            prefix: Prefix for plot name (train/val/test)
        """
        if not self.enabled or not self.exp or len(prices_buf) == 0:
            return
        
        try:
            # extract data from buffer
            steps = list(range(len(prices_buf)))
            mid_prices = [p.get('mid_price', 0.0) for p in prices_buf]
            agent_bids = [p.get('agent_bid', 0.0) for p in prices_buf]
            agent_asks = [p.get('agent_ask', 0.0) for p in prices_buf]
            market_bids = [p.get('market_bid', 0.0) for p in prices_buf]
            market_asks = [p.get('market_ask', 0.0) for p in prices_buf]
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # mid price
            ax.plot(steps, mid_prices, color='gray', linewidth=2, label='Mid Price', alpha=0.7)
            
            # market bid/ask
            ax.plot(steps, market_bids, color='lightgray', linewidth=1, linestyle='--', label='Market Bid', alpha=0.5)
            ax.plot(steps, market_asks, color='lightgray', linewidth=1, linestyle='--', label='Market Ask', alpha=0.5)
            
            # agent bid (red line)
            ax.plot(steps, agent_bids, color='red', linewidth=1.5, label='Agent Bid', alpha=0.8)
            
            # agent ask (green line)
            ax.plot(steps, agent_asks, color='green', linewidth=1.5, label='Agent Ask', alpha=0.8)
            
            # settings
            ax.set_xlabel('Step', fontsize=12)
            ax.set_ylabel('Price', fontsize=12)
            title_prefix = f"{prefix.upper()} " if prefix else ""
            ax.set_title(f'{title_prefix}Price Visualization: Mid Price and Agent Quotes', fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            figure_name = f'{prefix}prices_plot' if prefix else 'prices_plot'
            if step is not None:
                self.exp.log_figure(figure_name=figure_name, figure=fig, step=step)
            else:
                self.exp.log_figure(figure_name=figure_name, figure=fig)
            
            plt.close(fig)
            
        except Exception as e:
            if self.console:
                self.console.print(f"[yellow]⚠️  Error logging price plot: {e}[/yellow]")
            import traceback
            traceback.print_exc()
    
    def close(self):
        if self.live:
            self.live.stop()
        if self.console and RICH_AVAILABLE:
            self.console.print()
            self.console.print("[bold green]✅ Training completed![/bold green]")
            self._print_metrics()
            self.console.print()
