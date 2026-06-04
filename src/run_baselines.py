import os
import csv
import json
import random
import tempfile
import textwrap
import warnings
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mmrl-matplotlib-cache"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from itertools import product
import hydra
from omegaconf import DictConfig

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
np.seterr(all='ignore')

PNL_DISPLAY_SCALE = 1000.0

from data.parser_csv import parse_split
from utils.dyn_features import stack_dynamic
from utils.normalization import (
    apply_znorm,
    fit_lob_znorm_stats,
    fit_znorm,
    preprocess_lob_window,
)
from env.mm_env import MMEnv
from baselines.simple_fixed import SimpleFixedPolicy
from baselines.stoikov import StoikovPolicy
from baselines.avellaneda_stoikov import AvellanedaStoikovPolicy


def env_reset_kwargs(day, sl_env, vwap_levels=None):
    """Construct kwargs for MMEnv.reset without importing the training stack."""
    kwargs = dict(
        mid=day["mid"][sl_env],
        best_bid=day["bidp"][sl_env, 0],
        best_ask=day["askp"][sl_env, 0],
        trade_price=day["trade_price"][sl_env],
        best_bid_vol=day["bidv"][sl_env, 0],
        best_ask_vol=day["askv"][sl_env, 0],
        data_ts=day["data_ts"][sl_env] if day.get("data_ts") is not None else None,
    )
    if vwap_levels is not None and vwap_levels > 0:
        levels = int(vwap_levels)
        kwargs["ask_prices"] = day["askp"][sl_env, :levels]
        kwargs["ask_volumes"] = day["askv"][sl_env, :levels]
        kwargs["bid_prices"] = day["bidp"][sl_env, :levels]
        kwargs["bid_volumes"] = day["bidv"][sl_env, :levels]
    if day.get("trade_size") is not None:
        kwargs["trade_size"] = day["trade_size"][sl_env]
    return kwargs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def _append_trade_rows(trade_log, executed_trades, timestamp):
    """Append trades as (timestamp, price, volume, direction +/-)."""
    for trade in executed_trades:
        side, price, volume = trade[:3]
        direction = 1 if str(side).lower() == "buy" else -1
        trade_log.append((int(timestamp), float(price), float(volume), direction))


def _safe_strategy_name(name):
    safe_name = name.replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace('=', '_')
    return ''.join(c if c.isalnum() or c in ('_', '-') else '_' for c in safe_name)


def _strategy_axis_label(name, width=28):
    label = str(name)
    if '(' not in label or not label.endswith(')'):
        return '\n'.join(textwrap.wrap(label, width=width)[:3])

    strategy_name, params = label.split('(', 1)
    strategy_name = strategy_name.strip().replace('_', ' ')
    params = params[:-1].replace(',', ', ')
    name_line = ''.join(
        f' {char}' if idx > 0 and char.isupper() and strategy_name[idx - 1].islower() else char
        for idx, char in enumerate(strategy_name)
    )
    param_lines = textwrap.wrap(params, width=width)
    return '\n'.join([name_line, *param_lines[:2]])


def _apply_strategy_axis_labels(ax, labels):
    ax.set_xticklabels([_strategy_axis_label(label) for label in labels], rotation=0, ha='center')
    ax.tick_params(axis='x', labelsize=8, pad=8)


def _update_realized_pnl_from_trades(executed_trades, long_lots, short_lots):
    """
    Update FIFO lots and return realized PnL from executed trades.
    Each lot: [price, volume].
    """
    realized = 0.0
    for trade in executed_trades:
        side, price, volume = trade[:3]
        px = float(price)
        vol_left = float(volume)
        if vol_left <= 0:
            continue

        side_l = str(side).lower()
        if side_l == "buy":
            # buy: first close existing shorts (to cover).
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
            # sell: first close existing longs.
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


def _fit_dyn_norm(days):
    arrs = [day["dyn"] for day in days if day.get("dyn") is not None]
    if not arrs:
        return None
    return fit_znorm(np.concatenate(arrs, axis=0))


def _apply_dyn_norm(days, dyn_norm_stats):
    if dyn_norm_stats is None or dyn_norm_stats[0] is None:
        return
    mean, std = dyn_norm_stats
    for day in days:
        if day.get("dyn") is not None:
            day["dyn"] = apply_znorm(day["dyn"].astype(np.float32), mean, std).astype(np.float32)


def _fit_lob_norm(train_days, cfg):
    return fit_lob_znorm_stats(
        train_days, int(cfg.data.levels), int(cfg.data.window_T),
    )


def _build_lob_window(day, idx, levels, T, norm_stats):
    n = len(day["mid"])
    start = idx - T + 1
    if start < 0:
        start = 0
    end = start + T
    if end > n:
        end = n
        start = end - T
    sl = slice(start, end)
    return preprocess_lob_window(
        day["askp"][sl, :levels],
        day["askv"][sl, :levels],
        day["bidp"][sl, :levels],
        day["bidv"][sl, :levels],
        norm_stats,
    )


def _load_trained_agent(cfg, checkpoint_path, dyn_dim):
    import torch
    from agent.ppo import PPO
    from model.attn_lob import AttnLOB

    device_cfg = str(getattr(cfg.train, "device", "cpu"))
    if device_cfg.startswith("cuda") and not torch.cuda.is_available():
        device_cfg = "cpu"
    device = torch.device(device_cfg)
    model = AttnLOB(
        cfg.data.window_T,
        2 * cfg.data.levels + 2 * cfg.data.levels,
        cfg.model.hid,
        cfg.model.attn_heads,
        cfg.model.attn_dim,
        cfg.model.dropout,
        True,
        dyn_dim,
    ).to(device)
    agent = PPO(model, cfg.agent)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("model_state_dict")
            or checkpoint.get("agent_state_dict")
            or checkpoint.get("state_dict")
        )
    else:
        state_dict = checkpoint
    if state_dict is None:
        state_dict = checkpoint
    agent.model.load_state_dict(state_dict)
    agent.model.eval()
    return agent, device


def _model_action(agent, day, idx, state, cfg, norm_stats, levels, T, device, episode_len_actual, local_t):
    import torch

    lob_window = _build_lob_window(day, idx, levels, T, norm_stats)
    lob_seq = torch.tensor(lob_window.astype(np.float32), dtype=torch.float32, device=device).unsqueeze(0)

    max_inv = max(float(cfg.env.max_inventory_units * cfg.env.min_trade_unit), 1e-8)
    inv_now = float(state.get("inv", 0.0)) if isinstance(state, dict) else 0.0
    inv_norm = float(np.clip(inv_now / max_inv, -1.0, 1.0))
    time_left = max(0.0, (episode_len_actual - local_t) / max(episode_len_actual, 1))
    agent_state = torch.tensor([[inv_norm, time_left]], dtype=torch.float32, device=device)

    dyn_vec = None
    if day.get("dyn") is not None:
        dyn_arr = day["dyn"][idx]
        dyn_vec = torch.tensor(dyn_arr.astype(np.float32), dtype=torch.float32, device=device).unsqueeze(0)

    action, _, _ = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec), deterministic=True)
    return np.array(action.squeeze(0).detach().cpu().tolist(), dtype=np.float32)


def run_episode(policy, day, env, cfg, t0, T, trade_log=None):
    """Runs a single episode from t0."""
    n = len(day["mid"])
    max_start = n - cfg.env.episode_len_events - 2
    if max_start <= T or t0 >= max_start:
        return None
    
    sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))
    state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))
    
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


def run_strategy(policy, days, env, cfg, num_runs, T, seeds=None, progress_callback=None):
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

        valid_mask = day.get("valid_starts")
        if valid_mask is not None and valid_mask[T : max_start + 1].any():
            allowed = np.flatnonzero(valid_mask[T : max_start + 1]) + T
            t0 = int(np.random.choice(allowed))
        else:
            t0 = np.random.randint(T, max_start)

        pnl = run_episode(policy, day, env, cfg, t0, T, trade_log=trades_log)
        
        if pnl is not None:
            pnl_list.append(pnl)

        if progress_callback is not None:
            progress_callback(1, f"Episode {run_idx + 1}/{num_runs}")
        
        if (run_idx + 1) % 10 == 0:
            print(f"{run_idx + 1}/{num_runs} ", end="", flush=True)
    
    return pnl_list, trades_log


def run_strategy_sequential_full_test(policy, days, env, cfg, T, progress_callback=None):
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
        vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))
        state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))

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
        if progress_callback is not None:
            progress_callback(1, f"Day {day_idx + 1}/{len(days)}")

        cumulative_offset += pnl
        realized_cumulative_offset += day_realized_pnl / max(float(env.initial_price), 1.0)

    env.episode_len = original_episode_len
    return pnl_list, trades_log, pnl_curve_points, realized_curve_points, inv_curve_points


def run_trained_model_random(agent, days, env, cfg, num_runs, T, norm_stats, levels, device, seeds=None, progress_callback=None):
    pnl_list = []
    trades_log = []
    total_possible_episodes = 0
    for day in days:
        n = len(day["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        if max_start > T:
            total_possible_episodes += max_start - T
    num_runs = min(num_runs, total_possible_episodes)

    if seeds is None:
        base_seed = cfg.train.seed if hasattr(cfg.train, "seed") else 42
        seeds = [base_seed + i for i in range(num_runs)]

    print(f"   Running trained model for {num_runs} episodes: ", end="", flush=True)
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))
    for run_idx, seed in enumerate(seeds):
        set_seed(seed)
        day = np.random.choice(days)
        n = len(day["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        if max_start <= T:
            continue
        valid_mask = day.get("valid_starts")
        if valid_mask is not None and valid_mask[T : max_start + 1].any():
            allowed = np.flatnonzero(valid_mask[T : max_start + 1]) + T
            t0 = int(np.random.choice(allowed))
        else:
            t0 = np.random.randint(T, max_start)
        sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
        state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))
        episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
        if episode_len_actual <= 0:
            continue

        for local_t in range(episode_len_actual):
            idx = t0 + local_t
            action = _model_action(agent, day, idx, state, cfg, norm_stats, levels, T, device, episode_len_actual, local_t)
            state, _reward, done, info = env.step(action)
            _append_trade_rows(trades_log, info.get("executed_trades", []), idx)
            if done:
                break

        em = env.episode_metrics()
        pnl_list.append(float(em.get("pnl", em["final_value"])))
        if progress_callback is not None:
            progress_callback(1, f"Trained model episode {run_idx + 1}/{num_runs}")
        if (run_idx + 1) % 10 == 0:
            print(f"{run_idx + 1}/{num_runs} ", end="", flush=True)
    return pnl_list, trades_log


def run_trained_model_sequential_full_test(agent, days, env, cfg, T, norm_stats, levels, device, progress_callback=None):
    pnl_list = []
    trades_log = []
    pnl_curve_points = []
    realized_curve_points = []
    inv_curve_points = []
    original_episode_len = env.episode_len
    cumulative_offset = 0.0
    realized_cumulative_offset = 0.0
    global_point_idx = 0
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))

    print(f"   Running trained model sequential full-test on {len(days)} day(s)")
    for day_idx, day in enumerate(days):
        n = len(day["mid"])
        if n <= T + 1:
            print(f"   Day {day_idx + 1}: skipped (too short)")
            continue
        t0 = T
        sl_env = slice(t0, n)
        series_len = n - t0
        if series_len <= 1:
            continue

        env.episode_len = series_len - 1
        state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))
        long_lots = []
        short_lots = []
        day_realized_pnl = 0.0
        last_info = None

        for local_t in range(series_len - 1):
            idx = t0 + local_t
            action = _model_action(agent, day, idx, state, cfg, norm_stats, levels, T, device, series_len - 1, local_t)
            state, _reward, done, info = env.step(action)
            last_info = info
            executed_trades = info.get("executed_trades", [])
            _append_trade_rows(trades_log, executed_trades, idx)
            day_realized_pnl += _update_realized_pnl_from_trades(executed_trades, long_lots, short_lots)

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
        pnl = float(em.get("pnl", em["final_value"]))
        pnl_list.append(pnl)
        if last_info is not None:
            day_realized_pnl += _liquidate_open_lots(float(last_info.get("mid_price", 0.0)), long_lots, short_lots)
        cumulative_offset += pnl
        realized_cumulative_offset += day_realized_pnl / max(float(env.initial_price), 1.0)
        print(f"   Day {day_idx + 1}: done, pnl={pnl:.6f}")
        if progress_callback is not None:
            progress_callback(1, f"Trained model day {day_idx + 1}/{len(days)}")

    env.episode_len = original_episode_len
    return pnl_list, trades_log, pnl_curve_points, realized_curve_points, inv_curve_points


def plot_distributions(
    results_dict,
    output_dir,
    cumulative_series_by_strategy=None,
    realized_series_by_strategy=None,
    inventory_series_by_strategy=None,
    image_format="png",
):
    os.makedirs(output_dir, exist_ok=True)
    image_ext = str(image_format or "png").lstrip(".").lower()
    if image_ext == "jpeg":
        image_ext = "jpg"
    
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
            plt.savefig(os.path.join(output_dir, f'histogram_{safe_name}.{image_ext}'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved individual histogram: histogram_{safe_name}.{image_ext}")
    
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
    plt.savefig(os.path.join(output_dir, f'pnl_distributions_histogram_comparison.{image_ext}'), dpi=300, bbox_inches='tight')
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
    plt.savefig(os.path.join(output_dir, f'pnl_distributions_kde.{image_ext}'), dpi=300, bbox_inches='tight')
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
        _apply_strategy_axis_labels(ax, labels_for_box)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'pnl_distributions_boxplot.{image_ext}'), dpi=300, bbox_inches='tight')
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
        _apply_strategy_axis_labels(ax, labels_for_violin)
        ax.set_ylabel('PNL', fontsize=12)
        ax.set_title('Violin plot of returns by strategy', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'pnl_distributions_violin.{image_ext}'), dpi=300, bbox_inches='tight')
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
            plt.savefig(os.path.join(output_dir, f'cumulative_pnl_{safe_name}.{image_ext}'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved individual cumulative plot: cumulative_pnl_{safe_name}.{image_ext}")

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
        #fallback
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
        plt.savefig(os.path.join(output_dir, f'cumulative_pnl_comparison.{image_ext}'), dpi=300, bbox_inches='tight')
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


BASELINE_STRATEGY_META = [
    {
        "id": "simple_fixed",
        "label": "Simple Fixed",
        "params": {
            "bias_offset": [0.0, 0.05],
            "spread_offset": [0.02, 0.05],
        },
    },
    {
        "id": "simple_random",
        "label": "Simple Fixed + Random Quote",
        "params": {
            "bias_offset": [0.05],
            "spread_offset": [0.05],
            "random_scale": [0.03],
        },
    },
    {
        "id": "stoikov",
        "label": "Stoikov",
        "params": {
            "inv_sensitivity": [0.25],
            "base_spread": [0.06],
        },
    },
    {
        "id": "avellaneda_stoikov",
        "label": "Avellaneda-Stoikov",
        "params": {
            "gamma": [0.35],
            "kappa": [0.5],
            "sigma": [0.01],
        },
    },
]


def _baseline_meta_from_cfg(cfg):
    """Load GUI baseline grids from Hydra config (config/train/train.yaml)."""
    baseline_cfg = getattr(cfg.train, "baseline", None)
    if baseline_cfg is None or not getattr(baseline_cfg, "strategies", None):
        return BASELINE_STRATEGY_META
    meta = []
    for strategy_id, entry in baseline_cfg.strategies.items():
        params = entry.get("params", {})
        meta.append({
            "id": strategy_id,
            "label": entry.get("label", strategy_id),
            "params": {k: list(v) if hasattr(v, "__iter__") and not isinstance(v, str) else v
                       for k, v in params.items()},
        })
    return meta


def _instantiate_baseline_strategy(strategy_id, params, cfg):
    if strategy_id == "simple_fixed":
        return SimpleFixedPolicy(
            bias_offset=float(params.get("bias_offset", 0.05)),
            spread_offset=float(params.get("spread_offset", 0.05)),
        )
    if strategy_id == "simple_random":
        return SimpleFixedPolicy(
            bias_offset=float(params.get("bias_offset", 0.05)),
            spread_offset=float(params.get("spread_offset", 0.05)),
            random_quote=True,
            random_scale=float(params.get("random_scale", 0.03)),
        )
    if strategy_id == "stoikov":
        return StoikovPolicy(
            inv_sensitivity=float(params.get("inv_sensitivity", 0.25)),
            base_spread=float(params.get("base_spread", 0.06)),
            max_inv_units=cfg.env.max_inventory_units,
        )
    if strategy_id == "avellaneda_stoikov":
        return AvellanedaStoikovPolicy(
            gamma=float(params.get("gamma", 0.35)),
            kappa=float(params.get("kappa", 0.5)),
            sigma=float(params.get("sigma", 0.01)),
        )
    raise ValueError(f"Unknown baseline strategy id: {strategy_id}")


def _cli_strategies_from_cfg(cfg):
    """Representative baseline set for CLI histogram runs."""
    baseline_cfg = getattr(cfg.train, "baseline", None)
    cli_sets = getattr(baseline_cfg, "cli_sets", None) if baseline_cfg else None
    if not cli_sets:
        return [
            SimpleFixedPolicy(bias_offset=0.05, spread_offset=0.05),
            SimpleFixedPolicy(bias_offset=0.0, spread_offset=0.02),
            StoikovPolicy(inv_sensitivity=0.25, base_spread=0.06, max_inv_units=cfg.env.max_inventory_units),
            AvellanedaStoikovPolicy(gamma=0.35, kappa=0.5, sigma=0.01),
        ]
    strategies = []
    for entry in cli_sets:
        strategy_id = entry.get("id")
        params = {k: v for k, v in entry.items() if k != "id"}
        strategies.append(_instantiate_baseline_strategy(strategy_id, params, cfg))
    return strategies


def _coerce_grid_values(value):
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = [item.strip() for item in value.split(",")]
    elif isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raw_items = [value]

    values = []
    for item in raw_items:
        if item == "":
            continue
        if isinstance(item, bool):
            values.append(item)
            continue
        text = str(item).strip()
        if text.lower() in {"true", "false"}:
            values.append(text.lower() == "true")
            continue
        try:
            values.append(float(text))
        except ValueError:
            values.append(text)
    return values


def _iter_grid(param_grid):
    keys = list(param_grid.keys())
    if not keys:
        yield {}
        return
    values = [_coerce_grid_values(param_grid[key]) for key in keys]
    values = [items if items else [None] for items in values]
    for combo in product(*values):
        yield {key: value for key, value in zip(keys, combo) if value is not None}


def _default_grid_by_strategy(cfg=None):
    meta = _baseline_meta_from_cfg(cfg) if cfg is not None else BASELINE_STRATEGY_META
    return {item["id"]: item["params"] for item in meta}


def build_baseline_strategies(cfg, selected_strategy_ids=None, grid=None):
    meta = _baseline_meta_from_cfg(cfg)
    selected = selected_strategy_ids or [item["id"] for item in meta]
    default_grid = _default_grid_by_strategy(cfg)
    grid = grid or default_grid
    strategies = []

    for strategy_id in selected:
        param_grid = grid.get(strategy_id, default_grid.get(strategy_id, {}))
        for params in _iter_grid(param_grid):
            strategies.append(_instantiate_baseline_strategy(strategy_id, params, cfg))

    return strategies


def _scale_backtest_pnl(results_dict, cumulative_series_by_strategy=None, realized_series_by_strategy=None):
    scale = float(PNL_DISPLAY_SCALE)
    if scale == 1.0:
        return results_dict, cumulative_series_by_strategy, realized_series_by_strategy
    scaled_results = {
        name: [float(value) * scale for value in values]
        for name, values in results_dict.items()
    }
    scaled_cumulative = cumulative_series_by_strategy
    if cumulative_series_by_strategy is not None:
        scaled_cumulative = {
            name: [(idx, float(pnl) * scale) for idx, pnl in points]
            for name, points in cumulative_series_by_strategy.items()
        }
    scaled_realized = realized_series_by_strategy
    if realized_series_by_strategy is not None:
        scaled_realized = {
            name: [(idx, float(pnl) * scale) for idx, pnl in points]
            for name, points in realized_series_by_strategy.items()
        }
    return scaled_results, scaled_cumulative, scaled_realized


def _stats_summary(results_dict):
    summary = []
    for name, pnl_list in results_dict.items():
        if len(pnl_list) == 0:
            continue
        arr = np.asarray(pnl_list, dtype=np.float64)
        summary.append({
            "Strategy": name,
            "Mean": float(np.mean(arr)),
            "Std": float(np.std(arr)),
            "Min": float(np.min(arr)),
            "Max": float(np.max(arr)),
            "Median": float(np.median(arr)),
            "Q25": float(np.percentile(arr, 25)),
            "Q75": float(np.percentile(arr, 75)),
            "N": int(len(arr)),
        })
    return summary


def _write_machine_readable_stats(output_dir, stats_summary, results_dict):
    json_path = os.path.join(output_dir, "statistics_summary.json")
    csv_path = os.path.join(output_dir, "statistics_summary.csv")
    pnl_path = os.path.join(output_dir, "pnl_data.json")

    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(stats_summary, fp, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        fieldnames = ["Strategy", "Mean", "Std", "Min", "Max", "Median", "Q25", "Q75", "N"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats_summary)

    with open(pnl_path, "w", encoding="utf-8") as fp:
        json.dump({name: [float(x) for x in values] for name, values in results_dict.items()}, fp)

    return [json_path, csv_path, pnl_path]


def run_baseline_backtest(cfg, options=None, progress_callback=None):
    """Run baseline strategies from GUI/API options and return saved artifacts."""
    options = options or {}

    print("\n" + "=" * 60)
    print("RUNNING GUI BASELINE BACKTEST")
    print("=" * 60 + "\n")

    include_trained_model = bool(options.get("include_trained_model", False))
    train_days = parse_split(cfg.data, "train") if include_trained_model else []
    test_days = parse_split(cfg.data, "test")
    selected_indices = options.get("selected_test_day_indices") or []
    if selected_indices:
        test_days_to_use = [
            test_days[int(idx)]
            for idx in selected_indices
            if 0 <= int(idx) < len(test_days)
        ]
    else:
        num_test_days = options.get("num_test_days", getattr(cfg.train, "num_test_days", None))
        if num_test_days is not None and int(num_test_days) > 0:
            test_days_to_use = test_days[: int(num_test_days)]
        else:
            test_days_to_use = test_days

    if not test_days_to_use:
        raise ValueError("No test days selected for baseline backtest")

    if cfg.data.features.use_dynamic and include_trained_model:
        attach_dyn(train_days, cfg)
        attach_dyn(test_days_to_use, cfg)
        dyn_norm_stats = _fit_dyn_norm(train_days)
        _apply_dyn_norm(train_days + test_days_to_use, dyn_norm_stats)
    elif cfg.data.features.use_dynamic:
        attach_dyn(test_days_to_use, cfg)

    env = MMEnv(cfg.env)
    T = cfg.data.window_T
    baseline_mode = options.get("baseline_mode", getattr(cfg.train, "baseline_mode", "random"))
    num_runs = int(options.get("num_runs", getattr(cfg.train, "baseline_runs", 200)))
    base_seed = int(options.get("seed", getattr(cfg.train, "seed", 42)))
    output_root = options.get("output_dir") or os.path.join(os.getcwd(), "backtest_results")
    output_dir = os.path.abspath(output_root)
    os.makedirs(output_dir, exist_ok=True)

    strategies = build_baseline_strategies(
        cfg,
        selected_strategy_ids=options.get("strategies"),
        grid=options.get("grid"),
    )
    if not strategies and not include_trained_model:
        raise ValueError("No baseline strategies or trained model selected")

    print(f"Loaded {len(test_days_to_use)} test day(s)")
    print(f"Strategies/grid points: {len(strategies)}")
    print(f"Baseline mode: {baseline_mode}")
    if baseline_mode == "random":
        print(f"Runs per strategy: {num_runs}")
    elif baseline_mode != "sequential_full_test":
        raise ValueError(
            f"Unknown baseline_mode='{baseline_mode}'. Supported: ['random', 'sequential_full_test']"
        )

    results_dict = {}
    trades_by_strategy = {}
    cumulative_series_by_strategy = {}
    realized_series_by_strategy = {}
    inventory_series_by_strategy = {}
    total_work_units = (len(strategies) + (1 if include_trained_model else 0)) * (
        num_runs if baseline_mode == "random" else len(test_days_to_use)
    )
    completed_work_units = 0

    def report_progress(increment=0, message=None, phase="running"):
        nonlocal completed_work_units
        completed_work_units = min(total_work_units, completed_work_units + int(increment))
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": phase,
                    "current": completed_work_units,
                    "total": total_work_units,
                    "message": message or "Running backtest",
                }
            )

    report_progress(0, "Backtest initialized")

    for strategy_idx, strategy in enumerate(strategies):
        strategy_name = strategy.get_name()
        print(f"\nRunning strategy: {strategy_name}")
        report_progress(0, f"Running {strategy_name}")
        if baseline_mode == "random":
            strategy_seeds = [base_seed + strategy_idx * 10000 + i for i in range(num_runs)]
            pnl_list, strategy_trades = run_strategy(
                strategy,
                test_days_to_use,
                env,
                cfg,
                num_runs,
                T,
                strategy_seeds,
                progress_callback=lambda inc, msg, name=strategy_name: report_progress(inc, f"{name}: {msg}"),
            )
        else:
            pnl_list, strategy_trades, pnl_curve_points, realized_curve_points, inv_curve_points = run_strategy_sequential_full_test(
                strategy,
                test_days_to_use,
                env,
                cfg,
                T,
                progress_callback=lambda inc, msg, name=strategy_name: report_progress(inc, f"{name}: {msg}"),
            )

        if len(pnl_list) == 0:
            print(f"\n   WARNING: No successful runs for {strategy_name}")
            continue

        results_dict[strategy_name] = [float(value) for value in pnl_list]
        trades_by_strategy[strategy_name] = strategy_trades
        if baseline_mode == "sequential_full_test" and pnl_curve_points:
            cumulative_series_by_strategy[strategy_name] = pnl_curve_points
        if baseline_mode == "sequential_full_test" and realized_curve_points:
            realized_series_by_strategy[strategy_name] = realized_curve_points
        if baseline_mode == "sequential_full_test" and inv_curve_points:
            inventory_series_by_strategy[strategy_name] = inv_curve_points

    if include_trained_model:
        checkpoint_path = options.get("checkpoint_path") or os.path.join(os.getcwd(), "checkpoints", "checkpoint_best.pth")
        checkpoint_path = os.path.abspath(str(checkpoint_path))
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Trained model checkpoint not found: {checkpoint_path}")

        print(f"\nRunning trained model checkpoint: {checkpoint_path}")
        report_progress(0, "Running trained model checkpoint")
        model_env = MMEnv(cfg.env)
        model_name = f"TrainedModel({os.path.basename(checkpoint_path)})"

        levels = int(cfg.data.levels)
        dyn_dim = 0
        if cfg.data.features.use_dynamic and train_days:
            dyn_dim = int(train_days[0]["dyn"].shape[1])
        norm_stats = _fit_lob_norm(train_days, cfg)
        agent, device = _load_trained_agent(cfg, checkpoint_path, dyn_dim)

        if baseline_mode == "random":
            model_seeds = [base_seed + 900000 + i for i in range(num_runs)]
            pnl_list, model_trades = run_trained_model_random(
                agent,
                test_days_to_use,
                model_env,
                cfg,
                num_runs,
                T,
                norm_stats,
                levels,
                device,
                model_seeds,
                progress_callback=lambda inc, msg: report_progress(inc, f"Trained model: {msg}"),
            )
        else:
            pnl_list, model_trades, pnl_curve_points, realized_curve_points, inv_curve_points = run_trained_model_sequential_full_test(
                agent,
                test_days_to_use,
                model_env,
                cfg,
                T,
                norm_stats,
                levels,
                device,
                progress_callback=lambda inc, msg: report_progress(inc, f"Trained model: {msg}"),
            )

        if len(pnl_list) > 0:
            results_dict[model_name] = [float(value) for value in pnl_list]
            trades_by_strategy[model_name] = model_trades
            if baseline_mode == "sequential_full_test" and pnl_curve_points:
                cumulative_series_by_strategy[model_name] = pnl_curve_points
            if baseline_mode == "sequential_full_test" and realized_curve_points:
                realized_series_by_strategy[model_name] = realized_curve_points
            if baseline_mode == "sequential_full_test" and inv_curve_points:
                inventory_series_by_strategy[model_name] = inv_curve_points
        else:
            print("\n   WARNING: No successful trained model runs")

    if not results_dict:
        raise RuntimeError("Backtest completed without successful strategy runs")

    for strategy_name, trade_rows in trades_by_strategy.items():
        safe_name = _safe_strategy_name(strategy_name)
        trades_path = os.path.join(output_dir, f"trades_{safe_name}.csv")
        with open(trades_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "price", "volume", "direction"])
            writer.writerows(trade_rows)

    image_format = options.get("image_format", "jpg")
    report_progress(0, "Generating plots and statistics", phase="finalizing")
    results_dict, cumulative_series_by_strategy, realized_series_by_strategy = _scale_backtest_pnl(
        results_dict,
        cumulative_series_by_strategy,
        realized_series_by_strategy,
    )
    plot_distributions(
        results_dict,
        output_dir,
        cumulative_series_by_strategy=cumulative_series_by_strategy if baseline_mode == "sequential_full_test" else None,
        realized_series_by_strategy=realized_series_by_strategy if baseline_mode == "sequential_full_test" else None,
        inventory_series_by_strategy=inventory_series_by_strategy if baseline_mode == "sequential_full_test" else None,
        image_format=image_format,
    )

    stats = _stats_summary(results_dict)
    _write_machine_readable_stats(output_dir, stats, results_dict)
    report_progress(total_work_units - completed_work_units, "Backtest completed", phase="completed")

    artifacts = sorted(
        name for name in os.listdir(output_dir)
        if os.path.isfile(os.path.join(output_dir, name))
    )
    return {
        "output_dir": output_dir,
        "baseline_mode": baseline_mode,
        "num_test_days": len(test_days_to_use),
        "num_strategies": len(results_dict),
        "stats": stats,
        "artifacts": artifacts,
    }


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
    
    strategies = _cli_strategies_from_cfg(cfg)
    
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
