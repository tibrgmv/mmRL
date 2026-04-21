import os
import csv
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import hydra
from omegaconf import DictConfig

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
np.seterr(all='ignore')

from utils.seed import set_seed
from data.parser_csv import parse_split
from utils.dyn_features import stack_dynamic
from env.mm_env import MMEnv
from baselines.simple_fixed import SimpleFixedPolicy
from baselines.stoikov import StoikovPolicy
from baselines.avellaneda_stoikov import AvellanedaStoikovPolicy


def _append_trade_rows(trade_log, executed_trades, timestamp):
    """Append trades as (timestamp, price, volume, direction +/-)."""
    for side, price, volume in executed_trades:
        direction = 1 if str(side).lower() == "buy" else -1
        trade_log.append((int(timestamp), float(price), float(volume), direction))


def _safe_strategy_name(name):
    safe_name = name.replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace('=', '_')
    return ''.join(c if c.isalnum() or c in ('_', '-') else '_' for c in safe_name)


def _update_realized_pnl_from_trades(executed_trades, long_lots, short_lots):
    """
    Update FIFO lots and return realized PnL from executed trades.
    Each lot: [price, volume].
    """
    realized = 0.0
    for side, price, volume in executed_trades:
        px = float(price)
        vol_left = float(volume)
        if vol_left <= 0:
            continue

        side_l = str(side).lower()
        if side_l == "buy":
            # First close existing shorts (buy to cover).
            while vol_left > 0 and short_lots:
                entry_px, entry_vol = short_lots[0]
                close_vol = min(vol_left, entry_vol)
                realized += (entry_px - px) * close_vol
                entry_vol -= close_vol
                vol_left -= close_vol
                if entry_vol <= 1e-12:
                    short_lots.pop(0)
                else:
                    short_lots[0][1] = entry_vol
            if vol_left > 0:
                long_lots.append([px, vol_left])
        else:
            # Sell: first close existing longs.
            while vol_left > 0 and long_lots:
                entry_px, entry_vol = long_lots[0]
                close_vol = min(vol_left, entry_vol)
                realized += (px - entry_px) * close_vol
                entry_vol -= close_vol
                vol_left -= close_vol
                if entry_vol <= 1e-12:
                    long_lots.pop(0)
                else:
                    long_lots[0][1] = entry_vol
            if vol_left > 0:
                short_lots.append([px, vol_left])

    return realized


def _liquidate_open_lots(last_mid_price, long_lots, short_lots):
    """Force-close all open lots at last mid and return realized PnL."""
    px = float(last_mid_price)
    realized = 0.0
    for entry_px, entry_vol in long_lots:
        realized += (px - float(entry_px)) * float(entry_vol)
    for entry_px, entry_vol in short_lots:
        realized += (float(entry_px) - px) * float(entry_vol)
    long_lots.clear()
    short_lots.clear()
    return realized


def run_episode(policy, day, env, cfg, t0, T, trade_log=None):
    """Runs a single episode from t0."""
    n = len(day["mid"])
    max_start = n - cfg.env.episode_len_events - 2
    if max_start <= T or t0 >= max_start:
        return None
    
    sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
    state = env.reset(
        day["mid"][sl_env],
        day["bidp"][sl_env, 0],
        day["askp"][sl_env, 0],
        day["trade_price"][sl_env],
        day["bidv"][sl_env, 0],
        day["askv"][sl_env, 0],
    )
    
    episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
    if episode_len_actual <= 0:
        return None
    
    for t in range(episode_len_actual):
        action = policy.act(state, cfg.env)
        state, r, done, info = env.step(action)
        if trade_log is not None:
            _append_trade_rows(trade_log, info.get("executed_trades", []), t0 + t)
        
        if done:
            break
    
    em = env.episode_metrics()
    pnl = em.get("pnl", em["final_value"])
    
    return pnl


def run_strategy(policy, days, env, cfg, num_runs, T, seeds=None):
    """
    Runs policy on test data with random episodes to collect PNL distribution.
    Uses maximum number of episodes with different seeds.
    """
    pnl_list = []
    trades_log = []
    
    # calculate total possible episodes across all days
    total_possible_episodes = 0
    for day in days:
        n = len(day["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        if max_start > T:
            total_possible_episodes += (max_start - T)
    
    # use maximum available or requested
    num_runs = min(num_runs, total_possible_episodes)
    
    if seeds is None:
        base_seed = cfg.train.seed if hasattr(cfg.train, 'seed') else 42
        seeds = [base_seed + i for i in range(num_runs)]
    
    print(f"   Running {num_runs} episodes (max possible: {total_possible_episodes}): ", end="", flush=True)
    
    for run_idx, seed in enumerate(seeds):
        set_seed(seed)
        
        day = np.random.choice(days)
        n = len(day["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        
        if max_start <= T:
            continue
        
        t0 = np.random.randint(T, max_start)
        
        pnl = run_episode(policy, day, env, cfg, t0, T, trade_log=trades_log)
        
        if pnl is not None:
            pnl_list.append(pnl)
        
        if (run_idx + 1) % 10 == 0:
            print(f"{run_idx + 1}/{num_runs} ", end="", flush=True)
    
    return pnl_list, trades_log


def run_strategy_sequential_full_test(policy, days, env, cfg, T):
    """
    Runs policy sequentially on the full test set (day-by-day) without sampling.

    One episode is executed per day from index T to the end of that day.
    """
    pnl_list = []
    trades_log = []
    pnl_curve_points = []
    realized_curve_points = []
    inv_curve_points = []
    original_episode_len = env.episode_len

    print(f"   Running sequential full-test episodes on {len(days)} day(s)")

    cumulative_offset = 0.0
    realized_cumulative_offset = 0.0
    global_point_idx = 0

    for day_idx, day in enumerate(days):
        n = len(day["mid"])
        if n <= T + 1:
            print(f"   Day {day_idx + 1}: skipped (too short)")
            continue

        t0 = T
        sl_env = slice(t0, n)
        series_len = n - t0
        if series_len <= 1:
            print(f"   Day {day_idx + 1}: skipped (empty after T)")
            continue

        env.episode_len = series_len - 1

        state = env.reset(
            day["mid"][sl_env],
            day["bidp"][sl_env, 0],
            day["askp"][sl_env, 0],
            day["trade_price"][sl_env],
            day["bidv"][sl_env, 0],
            day["askv"][sl_env, 0],
        )

        long_lots = []
        short_lots = []
        day_realized_pnl = 0.0
        last_info = None
        for t in range(series_len - 1):
            action = policy.act(state, cfg.env)
            state, r, done, info = env.step(action)
            last_info = info
            executed_trades = info.get("executed_trades", [])
            _append_trade_rows(trades_log, executed_trades, t0 + t)
            day_realized_pnl += _update_realized_pnl_from_trades(executed_trades, long_lots, short_lots)

            # record per-step PnL/inventory progression.
            pnl_norm = float(info["pnl"]) / max(float(env.initial_price), 1.0)
            realized_norm = day_realized_pnl / max(float(env.initial_price), 1.0)
            inv_now = float(state.get("inv", 0.0)) if isinstance(state, dict) else 0.0
            pnl_curve_points.append((global_point_idx, cumulative_offset + pnl_norm))
            realized_curve_points.append((global_point_idx, realized_cumulative_offset + realized_norm))
            inv_curve_points.append((global_point_idx, inv_now))
            global_point_idx += 1
            if done:
                break

        em = env.episode_metrics()
        pnl = em.get("pnl", em["final_value"])
        pnl_list.append(pnl)

        if last_info is not None:
            day_realized_pnl += _liquidate_open_lots(float(last_info.get("mid_price", 0.0)), long_lots, short_lots)


        if last_info is not None and len(pnl_curve_points) == 0:
            pnl_norm_end = float(last_info["pnl"]) / max(float(env.initial_price), 1.0)
            realized_norm_end = day_realized_pnl / max(float(env.initial_price), 1.0)
            pnl_curve_points.append((global_point_idx, cumulative_offset + pnl_norm_end))
            realized_curve_points.append((global_point_idx, realized_cumulative_offset + realized_norm_end))
            inv_curve_points.append((global_point_idx, 0.0))
            global_point_idx += 1
        print(f"   Day {day_idx + 1}: done, pnl={pnl:.6f}")

        cumulative_offset += pnl
        realized_cumulative_offset += day_realized_pnl / max(float(env.initial_price), 1.0)

    env.episode_len = original_episode_len
    return pnl_list, trades_log, pnl_curve_points, realized_curve_points, inv_curve_points


def plot_distributions(
    results_dict,
    output_dir,
    cumulative_series_by_strategy=None,
    realized_series_by_strategy=None,
    inventory_series_by_strategy=None,
):
    os.makedirs(output_dir, exist_ok=True)
    
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            n, bins, patches = ax.hist(pnl_list, bins=50, alpha=0.7, color='steelblue', edgecolor='black', linewidth=0.5)
            
            mean_pnl = np.mean(pnl_list)
            median_pnl = np.median(pnl_list)
            std_pnl = np.std(pnl_list)
            
            ax.axvline(mean_pnl, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_pnl:.4f}')
            ax.axvline(median_pnl, color='green', linestyle='--', linewidth=2, label=f'Median: {median_pnl:.4f}')
            
            stats_text = f'N runs: {len(pnl_list)}\nMean: {mean_pnl:.6f}\nStd: {std_pnl:.6f}\nMin: {np.min(pnl_list):.6f}\nMax: {np.max(pnl_list):.6f}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel('PNL', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title(f'Distribution of returns: {name}\n({len(pnl_list)} runs)', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            safe_name = _safe_strategy_name(name)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'histogram_{safe_name}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved individual histogram: histogram_{safe_name}.png")
    
    # histogram comparison ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            ax.hist(pnl_list, bins=50, alpha=0.6, label=f'{name}', density=True)
    ax.set_xlabel('PNL', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Distribution of returns (PNL) by strategy', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pnl_distributions_histogram_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # KDE comparison --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            sns.kdeplot(data=pnl_list, label=name, ax=ax, linewidth=2)
    ax.set_xlabel('PNL', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Kernel density estimation of returns by strategy', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pnl_distributions_kde.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # box plot comparison ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    data_for_box = []
    labels_for_box = []
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            data_for_box.append(pnl_list)
            labels_for_box.append(name)
    
    if data_for_box:
        bp = ax.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        ax.set_ylabel('PNL', fontsize=12)
        ax.set_title('Box plot of returns by strategy', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'pnl_distributions_boxplot.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # violin plot ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    data_for_violin = []
    labels_for_violin = []
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            data_for_violin.append(pnl_list)
            labels_for_violin.append(name)
    
    if data_for_violin:
        parts = ax.violinplot(data_for_violin, positions=range(len(labels_for_violin)), showmeans=True)
        ax.set_xticks(range(len(labels_for_violin)))
        ax.set_xticklabels(labels_for_violin, rotation=45, ha='right')
        ax.set_ylabel('PNL', fontsize=12)
        ax.set_title('Violin plot of returns by strategy', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'pnl_distributions_violin.png'), dpi=300, bbox_inches='tight')
        plt.close()

    # cumulative pnl (individual) --------------------------------------------------
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            safe_name = _safe_strategy_name(name)
            series_realized_points = None
            if realized_series_by_strategy is not None:
                series_realized_points = realized_series_by_strategy.get(name)
            has_two_pnl = bool(series_realized_points)
            if has_two_pnl:
                fig, (ax, ax_real) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
            else:
                fig, ax = plt.subplots(figsize=(10, 6))

            series_points = None
            if cumulative_series_by_strategy is not None:
                series_points = cumulative_series_by_strategy.get(name)

            if series_points:
                # series_points: list[(point_idx, cumulative_pnl)]
                x = np.asarray([p[0] for p in series_points], dtype=np.int64)
                y = np.asarray([p[1] for p in series_points], dtype=np.float64)
                ax.plot(x, y, linewidth=2, color='darkorange')
                ax.set_xlabel('Point index', fontsize=12)
                plot_title = f'Cumulative PnL by fills: {name}'
            else:
                cumulative = np.cumsum(np.asarray(pnl_list, dtype=np.float64))
                x = np.arange(1, len(cumulative) + 1)
                y = cumulative
                ax.plot(x, y, linewidth=2, color='darkorange')
                ax.set_xlabel('Episode index', fontsize=12)
                plot_title = f'Cumulative PNL: {name}'

            ax.axhline(0.0, color='black', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_ylabel('Cumulative PNL', fontsize=12)
            ax.set_title(plot_title, fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)

            final_cum = float(y[-1]) if len(y) else 0.0
            ax.text(
                0.02, 0.98,
                f'Final cumulative PNL: {final_cum:.6f}',
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            )

            if has_two_pnl:
                x_real = np.asarray([p[0] for p in series_realized_points], dtype=np.int64)
                y_real = np.asarray([p[1] for p in series_realized_points], dtype=np.float64)
                ax_real.plot(x_real, y_real, linewidth=1.8, color="#1f77b4")
                ax_real.axhline(0.0, color='black', linestyle='--', linewidth=1, alpha=0.7)
                ax_real.set_ylabel('Realized Cumulative PNL', fontsize=11)
                ax_real.set_xlabel('Point index' if cumulative_series_by_strategy is not None else 'Episode index', fontsize=12)
                ax_real.grid(True, alpha=0.3)
            else:
                ax.set_xlabel('Point index' if cumulative_series_by_strategy is not None else 'Episode index', fontsize=12)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'cumulative_pnl_{safe_name}.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved individual cumulative plot: cumulative_pnl_{safe_name}.png")

    # cumulative pnl comparison -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    plotted_any_series = False
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            series_points = None
            if cumulative_series_by_strategy is not None:
                series_points = cumulative_series_by_strategy.get(name)

            if cumulative_series_by_strategy is not None and series_points:
                x = np.asarray([p[0] for p in series_points], dtype=np.int64)
                y = np.asarray([p[1] for p in series_points], dtype=np.float64)
                ax.plot(x, y, linewidth=2, label=name)
                plotted_any_series = True
            elif cumulative_series_by_strategy is None:
                cumulative = np.cumsum(np.asarray(pnl_list, dtype=np.float64))
                x = np.arange(1, len(cumulative) + 1)
                ax.plot(x, cumulative, linewidth=2, label=name)
                plotted_any_series = True
            # else: in sequential mode but a strategy has no series -> skip

    if not plotted_any_series and cumulative_series_by_strategy is not None:
        # Fallback: at least show the old episode-index cumulative plots.
        for name, pnl_list in results_dict.items():
            if len(pnl_list) > 0:
                cumulative = np.cumsum(np.asarray(pnl_list, dtype=np.float64))
                x = np.arange(1, len(cumulative) + 1)
                ax.plot(x, cumulative, linewidth=2, label=name)
        plotted_any_series = True

    if plotted_any_series:
        ax.axhline(0.0, color='black', linestyle='--', linewidth=1, alpha=0.7)
        ax.set_xlabel('Episode index' if cumulative_series_by_strategy is None else 'Point index', fontsize=12)
        ax.set_ylabel('Cumulative PNL', fontsize=12)
        ax.set_title(
            'Cumulative PNL by strategy' if cumulative_series_by_strategy is None
            else 'Cumulative PnL by fills (sequential full test)',
            fontsize=14,
            fontweight='bold',
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'cumulative_pnl_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # statistics summary ----------------------------------------------------------
    stats_summary = []
    for name, pnl_list in results_dict.items():
        if len(pnl_list) > 0:
            stats = {
                'Strategy': name,
                'Mean': np.mean(pnl_list),
                'Std': np.std(pnl_list),
                'Min': np.min(pnl_list),
                'Max': np.max(pnl_list),
                'Median': np.median(pnl_list),
                'Q25': np.percentile(pnl_list, 25),
                'Q75': np.percentile(pnl_list, 75),
                'N': len(pnl_list)
            }
            stats_summary.append(stats)
    
    if stats_summary:
        stats_file = os.path.join(output_dir, 'statistics_summary.txt')
        with open(stats_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("STATISTICS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            for stats in stats_summary:
                f.write(f"Strategy: {stats['Strategy']}\n")
                f.write(f"  Mean PNL:     {stats['Mean']:.6f}\n")
                f.write(f"  Std PNL:      {stats['Std']:.6f}\n")
                f.write(f"  Min PNL:      {stats['Min']:.6f}\n")
                f.write(f"  Max PNL:      {stats['Max']:.6f}\n")
                f.write(f"  Median PNL:   {stats['Median']:.6f}\n")
                f.write(f"  Q25:          {stats['Q25']:.6f}\n")
                f.write(f"  Q75:          {stats['Q75']:.6f}\n")
                f.write(f"  N runs:       {stats['N']}\n")
                f.write("-" * 80 + "\n")
        
        print(f"\nStatistics saved to: {stats_file}")
    
    print(f"\nAll plots saved to: {output_dir}")


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """
    Main function to run all baseline strategies and collect distributions.
    """
    print("\n" + "=" * 60)
    print("RUNNING BASELINE STRATEGIES")
    print("=" * 60 + "\n")
    
    print("Loading data...")
    train_days = parse_split(cfg.data, "train")
    val_days = parse_split(cfg.data, "val")
    test_days = parse_split(cfg.data, "test")
    
    # Determine which days to use
    num_test_days = getattr(cfg.train, 'num_test_days', None)
    if num_test_days is not None and num_test_days > 0:
        test_days_to_use = test_days[:num_test_days]
    else:
        test_days_to_use = test_days
    
    if cfg.data.features.use_dynamic:
        attach_dyn(test_days_to_use, cfg)
    
    print(f"Loaded {len(test_days_to_use)} test day(s) for evaluation\n")
    
    env = MMEnv(cfg.env)
    T = cfg.data.window_T
    
    strategies = [
        SimpleFixedPolicy(bias_offset=0.05, spread_offset=0.05),
        SimpleFixedPolicy(bias_offset=0.0, spread_offset=0.02),   
        StoikovPolicy(inv_sensitivity=0.25, base_spread=0.06, max_inv_units=cfg.env.max_inventory_units),
        AvellanedaStoikovPolicy(gamma=0.35, kappa=0.5, sigma=0.01),
    ]
    
    # configuration
    num_runs = getattr(cfg.train, 'baseline_runs', 200)
    base_seed = cfg.train.seed if hasattr(cfg.train, 'seed') else 42
    baseline_mode = getattr(cfg.train, 'baseline_mode', 'random')
    lot_size_shares = getattr(cfg.env, 'lot_size_shares', None)
    price_divisor = getattr(cfg.env, 'price_divisor', None)
    
    print(f"Configuration:")
    print(f"   Test days: {len(test_days_to_use)}")
    print(f"   Strategies: {len(strategies)}")
    print(f"   Baseline mode: {baseline_mode}")
    print(f"   Trade unit (lots per fill): {cfg.env.min_trade_unit}")
    if lot_size_shares is not None:
        print(f"   Lot size (shares): {lot_size_shares}")
    if price_divisor is not None:
        print(f"   Price divisor (raw -> rub): /{price_divisor}")
    if baseline_mode == "random":
        print(f"   Runs per strategy: {num_runs}")
        print(f"   → All strategies tested on random episodes with different seeds")
    elif baseline_mode == "sequential_full_test":
        print("   → Each strategy runs sequentially over each full test day (from T to end)")
    else:
        raise ValueError(
            f"Unknown train.baseline_mode='{baseline_mode}'. "
            f"Supported: ['random', 'sequential_full_test']"
        )
    print()
    
    # add random quoting strategy for comparison
    strategies.append(
        SimpleFixedPolicy(
            bias_offset=0.05,
            spread_offset=0.05,
            random_quote=True,
            random_scale=0.03,
        )
    )
    
    results_dict = {}
    trades_by_strategy = {}
    cumulative_series_by_strategy = {}
    realized_series_by_strategy = {}
    inventory_series_by_strategy = {}
    
    for strategy_idx, strategy in enumerate(strategies):
        strategy_name = strategy.get_name()
        print(f"\nRunning strategy: {strategy_name}")
        
        if baseline_mode == "random":
            # use different seeds for each strategy
            strategy_seeds = [base_seed + strategy_idx * 10000 + i for i in range(num_runs)]
            pnl_list, strategy_trades = run_strategy(
                strategy, test_days_to_use, env, cfg, num_runs, T, strategy_seeds
            )
        else:
            pnl_list, strategy_trades, pnl_curve_points, realized_curve_points, inv_curve_points = run_strategy_sequential_full_test(
                strategy, test_days_to_use, env, cfg, T
            )
        
        if len(pnl_list) > 0:
            results_dict[strategy_name] = pnl_list
            trades_by_strategy[strategy_name] = strategy_trades
            if baseline_mode == "sequential_full_test" and pnl_curve_points:
                cumulative_series_by_strategy[strategy_name] = pnl_curve_points
            if baseline_mode == "sequential_full_test" and realized_curve_points:
                realized_series_by_strategy[strategy_name] = realized_curve_points
            if baseline_mode == "sequential_full_test" and inv_curve_points:
                inventory_series_by_strategy[strategy_name] = inv_curve_points
            print(f"\n   Completed: {len(pnl_list)} successful runs")
            print(f"   Mean PNL: {np.mean(pnl_list):.6f}")
            print(f"   Std PNL:  {np.std(pnl_list):.6f}")
            print(f"   Min PNL:  {np.min(pnl_list):.6f}")
            print(f"   Max PNL:  {np.max(pnl_list):.6f}")
        else:
            print(f"\n   WARNING: No successful runs!")
    
    output_dir = os.path.join(os.getcwd(), "baseline_results")
    os.makedirs(output_dir, exist_ok=True)

    # save baseline trades per strategy -------------------------------------------
    for strategy_name, trade_rows in trades_by_strategy.items():
        safe_name = _safe_strategy_name(strategy_name)
        trades_path = os.path.join(output_dir, f"trades_{safe_name}.csv")
        with open(trades_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "price", "volume", "direction"])
            writer.writerows(trade_rows)
        print(f"Trades saved: {trades_path} ({len(trade_rows)} rows)")
    
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60 + "\n")
    
    plot_distributions(
        results_dict,
        output_dir,
        cumulative_series_by_strategy=cumulative_series_by_strategy if baseline_mode == "sequential_full_test" else None,
        realized_series_by_strategy=realized_series_by_strategy if baseline_mode == "sequential_full_test" else None,
        inventory_series_by_strategy=inventory_series_by_strategy if baseline_mode == "sequential_full_test" else None,
    )
    
    import pickle
    data_file = os.path.join(output_dir, 'pnl_data.pkl')
    with open(data_file, 'wb') as f:
        pickle.dump(results_dict, f)
    print(f"Raw data saved to: {data_file}")
    
    print("\n" + "=" * 60)
    print("CHECKING FOR IDENTICAL RESULTS")
    print("=" * 60 + "\n")
    
    strategy_names = list(results_dict.keys())
    identical_pairs = []
    for i, name1 in enumerate(strategy_names):
        for j, name2 in enumerate(strategy_names[i+1:], i+1):
            pnl1 = results_dict[name1]
            pnl2 = results_dict[name2]
            if len(pnl1) == len(pnl2) and np.allclose(pnl1, pnl2, rtol=1e-10):
                identical_pairs.append((name1, name2))
                print(f"WARNING: {name1} and {name2} have IDENTICAL results!")
                print(f"   This can happen if:")
                print(f"   1. Strategies produce identical actions in all tested scenarios")
                print(f"   2. Strategies are equivalent under current market conditions")
                print(f"   3. Implementation issue (check strategy code)")
    
    if not identical_pairs:
        print("No identical results found - all strategies show different performance")
    
    print("\n" + "=" * 60)
    print("BASELINE EVALUATION COMPLETE")
    print("=" * 60 + "\n")


def attach_dyn(days, cfg):
    for d in days:
        d["dyn"] = stack_dynamic(
            d["mid"], d["trade_dir"], d["trade_size"], d["askv"], d["bidv"],
            cfg.data.features.rv_windows, cfg.data.features.rsi_windows,
            cfg.data.features.ofi_windows, cfg.data.features.osi_windows
        )


if __name__ == "__main__":
    main()
