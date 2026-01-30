import os
import time
from collections import deque
from typing import Dict, Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("⚠️  Rich не установлен. Установите: pip install rich")

class Logger:
    def __init__(self, cfg, max_updates: int = 1000):
        self.enabled = cfg.enabled and bool(cfg.api_key)
        if self.enabled:
            from comet_ml import Experiment
            self.exp = Experiment(project_name=cfg.project, workspace=cfg.workspace, auto_param_logging=False, auto_metric_logging=False)
            for t in cfg.tags: self.exp.add_tag(t)
        else:
            self.exp = None

        # Rich console для красивого вывода
        self.console = Console() if RICH_AVAILABLE else None
        self.max_updates = max_updates
        self.step = 0
        self.start_time = time.time()
        self.last_update_time = time.time()
        self.update_interval = 1.0  # Обновлять каждую секунду
        
        # Хранение метрик для отображения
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
            'n_buys': deque(maxlen=100),
            'n_sells': deque(maxlen=100),
        }
        self.current_metrics = {}
        
        # Live для плавных обновлений
        self.live = None
        if RICH_AVAILABLE:
            self.live = Live(console=self.console, refresh_per_second=1, screen=False)
            self.live.start()

    def log_metrics(self, d: Dict, step: Optional[int] = None):
        if self.exp: 
            self.exp.log_metrics(d, step=step)
        
        if step is not None:
            self.step = step
        
        # Обновляем текущие метрики
        for key, value in d.items():
            if key in self.metrics_history:
                self.metrics_history[key].append(value)
            self.current_metrics[key] = value
        
        # Выводим обновления каждую секунду
        current_time = time.time()
        if current_time - self.last_update_time >= self.update_interval:
            self._print_metrics()
            self.last_update_time = current_time

    def _print_metrics(self):
        """Красивый вывод метрик в терминал"""
        if not RICH_AVAILABLE or not self.console:
            # Простой вывод, если rich недоступен
            print(f"\n[Шаг {self.step}/{self.max_updates}]", end=" ")
            if 'pnl' in self.current_metrics:
                print(f"PNL: {self.current_metrics.get('pnl', 0):.4f}", end=" ")
            if 'nd_pnl' in self.current_metrics:
                print(f"ND_PNL: {self.current_metrics.get('nd_pnl', 0):.4f}", end=" ")
            if 'pr' in self.current_metrics:
                print(f"PR: {self.current_metrics.get('pr', 0):.6f}", end=" ")
            print()
            return
        
        # Создаем таблицу с метриками
        table = Table(
            title=f"📊 Метрики обучения | Шаг {self.step}/{self.max_updates}", 
            show_header=True, 
            header_style="bold magenta",
            box=box.ROUNDED,
            border_style="blue"
        )
        table.add_column("Метрика", style="cyan", no_wrap=True, width=20)
        table.add_column("Текущее значение", style="green", justify="right", width=15)
        table.add_column("Среднее (100)", style="yellow", justify="right", width=15)
        table.add_column("Мин", style="red", justify="right", width=12)
        table.add_column("Макс", style="green", justify="right", width=12)
        
        # Финансовые метрики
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
        
        # Средний спред (для отладки ND_PNL)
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
        
        # Метрики инвентаря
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
        
        # Дополнительные метрики инвентаря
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
        
        # Метрики действий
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
        
        # Метрики торговли
        if 'trades' in self.current_metrics:
            trades = self.current_metrics['trades']
            trades_hist = list(self.metrics_history['trades'])
            table.add_row(
                "🔄 Trades (Volume)",
                f"{trades:.0f}",
                f"{sum(trades_hist)/len(trades_hist):.1f}" if trades_hist else "N/A",
                f"{min(trades_hist):.0f}" if trades_hist else "N/A",
                f"{max(trades_hist):.0f}" if trades_hist else "N/A"
            )
        
        if 'n_buys' in self.current_metrics:
            n_buys = self.current_metrics['n_buys']
            n_buys_hist = list(self.metrics_history['n_buys'])
            table.add_row(
                "📈 Покупки",
                f"{n_buys:.0f}",
                f"{sum(n_buys_hist)/len(n_buys_hist):.1f}" if n_buys_hist else "N/A",
                f"{min(n_buys_hist):.0f}" if n_buys_hist else "N/A",
                f"{max(n_buys_hist):.0f}" if n_buys_hist else "N/A"
            )
        
        if 'n_sells' in self.current_metrics:
            n_sells = self.current_metrics['n_sells']
            n_sells_hist = list(self.metrics_history['n_sells'])
            table.add_row(
                "📉 Продажи",
                f"{n_sells:.0f}",
                f"{sum(n_sells_hist)/len(n_sells_hist):.1f}" if n_sells_hist else "N/A",
                f"{min(n_sells_hist):.0f}" if n_sells_hist else "N/A",
                f"{max(n_sells_hist):.0f}" if n_sells_hist else "N/A"
            )
        
        # Время обучения
        elapsed = time.time() - self.start_time
        table.add_row(
            "⏱️  Время обучения",
            f"{elapsed:.1f}с",
            f"{elapsed/60:.1f}м" if elapsed > 60 else "N/A",
            "",
            ""
        )
        
        # Скорость обучения и прогресс
        steps_per_sec = 0.0
        if self.step > 0:
            steps_per_sec = self.step / elapsed
            table.add_row(
                "⚡ Скорость",
                f"{steps_per_sec:.2f} шаг/с",
                "",
                "",
                ""
            )
        
        # Прогресс обучения
        progress_pct = (self.step / self.max_updates * 100) if self.max_updates > 0 else 0
        remaining_steps = max(0, self.max_updates - self.step)
        if self.step > 0 and steps_per_sec > 0:
            eta_seconds = remaining_steps / steps_per_sec
            eta_str = f"{eta_seconds/60:.1f}м" if eta_seconds > 60 else f"{eta_seconds:.0f}с"
        else:
            eta_str = "N/A"
        
        table.add_row(
            "📊 Прогресс",
            f"{progress_pct:.1f}%",
            f"{self.step}/{self.max_updates}",
            f"Осталось: {remaining_steps}",
            f"ETA: {eta_str}"
        )
        
        # Обновляем через Live для плавных обновлений
        if self.live:
            self.live.update(table)
        else:
            # Fallback если Live недоступен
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
    
    def close(self):
        """Закрыть логирование и вывести финальные метрики"""
        if self.live:
            self.live.stop()
        if self.console and RICH_AVAILABLE:
            self.console.print()
            self.console.print("[bold green]✅ Обучение завершено![/bold green]")
            self._print_metrics()
            self.console.print()
