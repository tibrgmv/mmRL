import os
import csv
import time
import warnings
import numpy as np
import torch
import hydra
from omegaconf import DictConfig
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
import numpy as np
np.seterr(all='ignore')
warnings.filterwarnings('ignore', message='.*NumPy.*')
warnings.filterwarnings('ignore', message='.*numpy.*')

from utils.seed import set_seed
from utils.logger import Logger
from utils.metrics import nd_pnl, pnlmap, profit_ratio
from data.parser_csv import parse_split
from utils.dyn_features import stack_dynamic
from utils.normalization import (
    apply_znorm,
    fit_lob_znorm_stats,
    fit_znorm,
    maxnorm,
    preprocess_lob_window,
)
from env.mm_env import MMEnv
from model.attn_lob import AttnLOB
from agent.ppo import PPO
from utils.validation import validate_quotes
from utils.dashboard_stream import write_validation_event, write_ppo_event


# can be overridden via config: train.debug_simple_policy
DEBUG_SIMPLE_POLICY = False  

def get_device(device_config: str) -> str:
    if device_config.startswith('cuda'):
        if torch.cuda.is_available():
            return device_config
        else:
            print(f"WARNING: CUDA unavailable, using CPU")
            return 'cpu'
    return device_config 

def attach_dyn(days, cfg):
    for d in days:
        d["dyn"] = stack_dynamic(d["mid"], d["trade_dir"], d["trade_size"], d["askv"], d["bidv"],
                                 cfg.data.features.rv_windows, cfg.data.features.rsi_windows,
                                 cfg.data.features.ofi_windows, cfg.data.features.osi_windows)


def fit_dyn_norm(train_days):
    """Fit z-norm statistics for dynamic features across all train days."""
    arrs = [d["dyn"] for d in train_days if d.get("dyn") is not None]
    if not arrs:
        return None, None
    return fit_znorm(np.concatenate(arrs, axis=0))


def apply_dyn_norm(days, dyn_norm_stats):
    if dyn_norm_stats is None or dyn_norm_stats[0] is None:
        return
    m, s = dyn_norm_stats
    for d in days:
        if d.get("dyn") is not None:
            d["dyn"] = apply_znorm(d["dyn"].astype(np.float32), m, s).astype(np.float32)


def env_reset_kwargs(day, sl_env, vwap_levels=None):
    """Construct kwargs for MMEnv.reset, optionally including multi-level ladder data."""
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
        L = int(vwap_levels)
        kwargs["ask_prices"] = day["askp"][sl_env, :L]
        kwargs["ask_volumes"] = day["askv"][sl_env, :L]
        kwargs["bid_prices"] = day["bidp"][sl_env, :L]
        kwargs["bid_volumes"] = day["bidv"][sl_env, :L]
    if day.get("trade_size") is not None:
        kwargs["trade_size"] = day["trade_size"][sl_env]
    return kwargs


def build_lob_window(day, idx, levels, T, norm_stats, device):
    """Single window - for backward compatibility"""
    n = len(day["mid"])

    start = idx - T + 1
    if start < 0:
        start = 0
    end = start + T
    if end > n:
        end = n
        start = end - T
    sl = slice(start, end)

    X = preprocess_lob_window(
        day["askp"][sl, :levels],
        day["askv"][sl, :levels],
        day["bidp"][sl, :levels],
        day["bidv"][sl, :levels],
        norm_stats,
    )

    lob_seq = torch.tensor(X.astype(np.float32), dtype=torch.float32).unsqueeze(0).to(device, non_blocking=True)

    dyn_vec = None
    if day.get("dyn") is not None:
        dyn_arr = day["dyn"][idx]
        dyn_vec = torch.tensor(dyn_arr.astype(np.float32), dtype=torch.float32).unsqueeze(0).to(device, non_blocking=True)

    return lob_seq, dyn_vec

def build_lob_windows_batch(day, indices, levels, T, norm_stats, device):
    """Vectorized processing of multiple windows for GPU"""
    n = len(day["mid"])
    num_windows = len(indices)
    
    # preprocess all windows at once
    lob_windows = []
    for idx in indices:
        start = idx - T + 1
        if start < 0:
            start = 0
        end = start + T
        if end > n:
            end = n
            start = end - T
        sl = slice(start, end)

        lob_windows.append(
            (
                day["askp"][sl, :levels],
                day["askv"][sl, :levels],
                day["bidp"][sl, :levels],
                day["bidv"][sl, :levels],
            )
        )
    
    # vectorized processing of all windows
    X_batch = []
    for askp, askv, bidp, bidv in lob_windows:
        X_batch.append(preprocess_lob_window(askp, askv, bidp, bidv, norm_stats))
    
    # one large tensor instead of many small ones
    X_array = np.stack(X_batch, axis=0)  # [num_windows, T, F]
    lob_tensor = torch.tensor(X_array.astype(np.float32), dtype=torch.float32).to(device, non_blocking=True)
    
    # process dynamic features
    dyn_tensor = None
    if day.get("dyn") is not None:
        dyn_arrays = [day["dyn"][idx] for idx in indices]
        dyn_array = np.stack(dyn_arrays, axis=0)  # [num_windows, dyn_dim]
        dyn_tensor = torch.tensor(dyn_array.astype(np.float32), dtype=torch.float32).to(device, non_blocking=True)
    
    return lob_tensor, dyn_tensor

def build_agent_state(inv, t, cfg, device, max_inv=None):
    episode_len = cfg.env.episode_len_events
    time_left = max(0.0, (episode_len - t) / max(episode_len, 1))
    if max_inv is None:
        max_inv = float(cfg.env.max_inventory_units * cfg.env.min_trade_unit)
    inv_norm = float(inv) / max(float(max_inv), 1e-8)
    inv_norm = float(np.clip(inv_norm, -1.0, 1.0))
    return torch.tensor([[inv_norm, time_left]], dtype=torch.float32, device=device)


def _append_trade_rows(trade_log, executed_trades, timestamp):
    """Append trades as (timestamp, price, volume, direction +/-)."""
    for trade in executed_trades:
        side, price, volume = trade[:3]
        direction = 1 if str(side).lower() == "buy" else -1
        trade_log.append((int(timestamp), float(price), float(volume), direction))


def _trade_dict(trade):
    side, price, volume = trade[:3]
    kind = trade[3] if len(trade) > 3 else None
    payload = {'side': side, 'price': price, 'volume': volume}
    if kind is not None:
        payload['kind'] = kind
    return payload


def _write_ppo_dashboard_event(env, step, ppo_updates_done, batch, ppo_stats):
    writer = getattr(env, "dashboard_writer", None)
    if writer is None:
        return
    stats = ppo_stats or {}
    act = batch["act"]
    with torch.no_grad():
        a1 = act[:, 0]
        a2 = act[:, 1]
        a1_std = a1.std() if a1.numel() > 1 else torch.tensor(0.0, device=a1.device)
        a2_std = a2.std() if a2.numel() > 1 else torch.tensor(0.0, device=a2.device)
    write_ppo_event(
        writer,
        train_step=int(step),
        train_episode_id=int(getattr(env, "dashboard_episode_id", 0)),
        ppo_updates=int(ppo_updates_done),
        ppo_batch_size=int(batch["lob"].shape[0]),
        pi_loss=float(stats.get("pi_loss", 0.0)),
        v_loss=float(stats.get("v_loss", 0.0)),
        entropy=float(stats.get("entropy", 0.0)),
        approx_kl=float(stats.get("approx_kl", 0.0)),
        clip_fraction=float(stats.get("clip_fraction", 0.0)),
        learning_rate=float(stats.get("learning_rate", 0.0)),
        a1_mean=float(a1.mean()),
        a1_std=float(a1_std),
        a2_mean=float(a2.mean()),
        a2_std=float(a2_std),
    )


def run_validation(agent, val_days, env, logger, step, cfg, norm_stats, levels, T, dyn_dim, device, max_inv=None):
    """
    Runs validation on validation data with cumulative PNL.

    Uses deterministic policy (Beta mean) for actions, matching evaluation.
    
    Returns:
        dict: Dictionary with validation metrics, including 'val_cumulative_pnl'
    """
    if len(val_days) == 0:
        return None

    if max_inv is None:
        max_inv = float(cfg.env.max_inventory_units * cfg.env.min_trade_unit)
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))

    agent.model.eval()
    val_metrics = {
        'val_pnl': [],
        'val_nd_pnl': [],
        'val_pnlmap': [],
        'val_pr': [],
        'val_trades': [],
        'val_inv_mean': [],
        'val_inv_abs_mean': [],
        'val_fill_ratio': [],
        'val_partial_fill_rate': [],
        'val_liquidity_limited_rate': [],
        'val_quote_cross_rate': [],
        'val_quote_touch_rate': [],
        'val_quote_mean_dist_bps': [],
        'val_avg_spread_bps': [],
    }
    val_prices_all = []  # for plotting
    val_trades_all = []  # for plotting executions
    val_fill_all = []    # for plotting fill realism
    
    # run validation on several random episodes from val_days
    num_val_episodes = min(10, len(val_days))   
    
    with torch.no_grad():
        for val_ep in range(num_val_episodes):
            d = np.random.choice(val_days)
            n = len(d["mid"])
            max_start = n - cfg.env.episode_len_events - 2
            if max_start <= T:
                continue

            valid_mask = d.get("valid_starts")
            if valid_mask is not None and valid_mask[T : max_start + 1].any():
                allowed = np.flatnonzero(valid_mask[T : max_start + 1]) + T
                t0 = int(np.random.choice(allowed))
            else:
                t0 = np.random.randint(T, max_start)
            sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)

            state = env.reset(**env_reset_kwargs(d, sl_env, vwap_levels=vwap_levels))
            inv_cur = float(state["inv"])
            total_trades_ep = 0

            episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
            if episode_len_actual <= 0:
                continue

            indices = [t0 + t for t in range(episode_len_actual)]
            lob_tensor_batch, dyn_tensor_batch = build_lob_windows_batch(
                d, indices, levels, T, norm_stats, device
            )

            prices_buf = []
            trades_buf = []
            fill_buf = []
            inv_buf = []

            for t in range(episode_len_actual):
                lob_seq = lob_tensor_batch[t:t+1]
                time_left = max(0.0, (episode_len_actual - t) / max(episode_len_actual, 1))
                inv_norm = float(np.clip(inv_cur / max(max_inv, 1e-8), -1.0, 1.0))
                agent_state = torch.tensor([[inv_norm, time_left]], dtype=torch.float32, device=device)
                
                dyn_vec = None
                if dyn_tensor_batch is not None:
                    dyn_vec = dyn_tensor_batch[t:t+1]
                
                a, _, _ = agent.act(
                    dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec),
                    deterministic=True,
                )
                act_np = np.array(a.squeeze(0).cpu().detach().tolist(), dtype=np.float32)
                state, r, done, info = env.step(act_np)
                
                n_trades_step = info.get("n_trades_step", 0)
                total_trades_ep += n_trades_step
                inv_cur = float(state["inv"])
                inv_buf.append(inv_cur)
                
                # for visualization
                prices_buf.append({
                    'mid_price': info.get('mid_price', 0.0),
                    'agent_bid': info.get('agent_bid'),
                    'agent_ask': info.get('agent_ask'),
                    'market_bid': info.get('market_bid', 0.0),
                    'market_ask': info.get('market_ask', 0.0),
                    'quote_bid': info.get('quote_bid', True),
                    'quote_ask': info.get('quote_ask', True),
                })

                executed_trades = info.get('executed_trades', [])
                trades_buf.append({
                    'mid_price': info.get('mid_price', 0.0),
                    'market_bid': info.get('market_bid', 0.0),
                    'market_ask': info.get('market_ask', 0.0),
                    'trades': [_trade_dict(trade) for trade in executed_trades]
                })
                fill_buf.append({
                    'requested_volume': info.get('step_requested_volume', 0.0),
                    'executed_volume': info.get('step_executed_volume', 0.0),
                })
                
                if done:
                    break
            
            # collect episode metrics
            em = env.episode_metrics()
            n_trades = em["gross_vol"] / env.min_unit
            pnl = em.get("pnl", em["final_value"])
            
            val_metrics['val_pnl'].append(pnl)
            val_metrics['val_nd_pnl'].append(nd_pnl(pnl, em["avg_spread"]))
            val_metrics['val_pnlmap'].append(pnlmap(pnl, em["mean_abs_pos"]))
            val_metrics['val_pr'].append(profit_ratio(pnl, em["gross_vol"]))
            val_metrics['val_trades'].append(n_trades)
            val_metrics['val_inv_mean'].append(np.mean(inv_buf) if inv_buf else 0.0)
            val_metrics['val_inv_abs_mean'].append(np.mean(np.abs(inv_buf)) if inv_buf else 0.0)
            val_metrics['val_fill_ratio'].append(em.get("fill_ratio", 0.0))
            val_metrics['val_partial_fill_rate'].append(em.get("partial_fill_rate", 0.0))
            val_metrics['val_liquidity_limited_rate'].append(em.get("liquidity_limited_rate", 0.0))
            val_metrics['val_quote_cross_rate'].append(em.get("quote_cross_rate", 0.0))
            val_metrics['val_quote_touch_rate'].append(em.get("quote_touch_rate", 0.0))
            val_metrics['val_quote_mean_dist_bps'].append(em.get("quote_mean_dist_bps", 0.0))
            val_metrics['val_avg_spread_bps'].append(em.get("avg_spread_bps", 0.0))
            
            # for plot 
            if val_ep == num_val_episodes - 1 and len(prices_buf) > 0:
                val_prices_all = prices_buf
                val_trades_all = trades_buf
                val_fill_all = fill_buf
    
    # log average validation metrics
    val_log_dict = {}
    for key, values in val_metrics.items():
        if values:
            mean_val = np.mean(values)
            val_log_dict[key] = mean_val
    
    val_log_dict['val_pnl_list'] = val_metrics.get('val_pnl', []) 
    
    logger.log_metrics(val_log_dict, step=step)
    
    if logger.should_log_plots(step):
        if len(val_prices_all) > 0:
            logger.log_prices_plot(val_prices_all, step=step, prefix="val_")
        if len(val_trades_all) > 0:
            logger.log_trades_plot(val_trades_all, step=step, prefix="val_")
        if len(val_fill_all) > 0:
            logger.log_fill_plot(val_fill_all, step=step, prefix="val_")
    
    
    agent.model.train()  
    
    return val_log_dict


def run_episode(agent, day, env, cfg, t0, T, norm_stats, levels, dyn_dim, device, max_inv=None):
    """Runs a single evaluation episode from t0"""
    n = len(day["mid"])
    max_start = n - cfg.env.episode_len_events - 2
    if max_start <= T or t0 >= max_start:
        return None

    if max_inv is None:
        max_inv = float(cfg.env.max_inventory_units * cfg.env.min_trade_unit)
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))

    sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
    state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))
    inv_cur = float(state["inv"])

    episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
    if episode_len_actual <= 0:
        return None

    indices = [t0 + t for t in range(episode_len_actual)]
    lob_tensor_batch, dyn_tensor_batch = build_lob_windows_batch(
        day, indices, levels, T, norm_stats, device
    )

    for t in range(episode_len_actual):
        lob_seq = lob_tensor_batch[t:t+1]
        time_left = max(0.0, (episode_len_actual - t) / max(episode_len_actual, 1))
        inv_norm = float(np.clip(inv_cur / max(max_inv, 1e-8), -1.0, 1.0))
        agent_state = torch.tensor([[inv_norm, time_left]], dtype=torch.float32, device=device)
        
        dyn_vec = None
        if dyn_tensor_batch is not None:
            dyn_vec = dyn_tensor_batch[t:t+1]
        
        a, _, _ = agent.act(
            dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec),
            deterministic=True,
        )
        act_np = np.array(a.squeeze(0).cpu().detach().tolist(), dtype=np.float32)
        state, r, done, info = env.step(act_np)
        
        inv_cur = float(state["inv"])
        
        if done:
            break
    
    em = env.episode_metrics()
    pnl = em.get("pnl", em["final_value"])
    return pnl


def run_model_distribution(agent, test_days, env, cfg, norm_stats, levels, T, dyn_dim, device, checkpoint_path=None):
    """
    Runs trained model on test data with random episodes to collect PNL distribution.
    Uses maximum number of episodes with different seeds.
    
    Args:
        agent:           Trained agent
        test_days:       List of test days
        env:             Environment
        cfg:             Configuration
        norm_stats:      Normalization statistics
        levels:          Number of LOB levels
        T:               Window size
        dyn_dim:         dynamic features dimension
        device:          Device (CPU/GPU)
        checkpoint_path: Path to checkpoint (optional, if model is already loaded)
    """
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading model from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            agent.model.load_state_dict(checkpoint['model_state_dict'])
        elif 'agent_state_dict' in checkpoint:
            agent.model.load_state_dict(checkpoint['agent_state_dict'])
        elif 'state_dict' in checkpoint:
            agent.model.load_state_dict(checkpoint['state_dict'])
        else:
            agent.model.load_state_dict(checkpoint)
        print("Model loaded from checkpoint")
    
    agent.model.eval()
    max_inv = float(cfg.env.max_inventory_units * cfg.env.min_trade_unit)

    # determine which days to use
    num_test_days = getattr(cfg.train, 'num_test_days', None)
    if num_test_days is not None and num_test_days > 0:
        test_days_to_use = test_days[:num_test_days]
    else:
        test_days_to_use = test_days
    
    # calculate maximum number of episodes
    num_runs = getattr(cfg.train, 'num_test_runs', 200)
    
    # calculate total possible episodes across all days
    total_possible_episodes = 0
    for day in test_days_to_use:
        n = len(day["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        if max_start > T:
            total_possible_episodes += (max_start - T)
    
    # use maximum available or requested
    num_runs = min(num_runs, total_possible_episodes)
    
    print(f"\nRunning {num_runs} random episodes on {len(test_days_to_use)} test day(s)...")
    print(f"   Total possible episodes: {total_possible_episodes}")
    print(f"   Progress: ", end="", flush=True)
    
    pnl_list = []
    
    # use different seeds for each run
    base_seed = cfg.train.seed if hasattr(cfg.train, 'seed') else 42
    seeds = [base_seed + i for i in range(num_runs)]
    
    with torch.no_grad():
        for run_idx, seed in enumerate(seeds):
            set_seed(seed)
            
            day = np.random.choice(test_days_to_use)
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

            pnl = run_episode(agent, day, env, cfg, t0, T, norm_stats, levels, dyn_dim, device, max_inv=max_inv)
            
            if pnl is not None:
                pnl_list.append(pnl)
            
            if (run_idx + 1) % 10 == 0:
                print(f"{run_idx + 1}/{num_runs} ", end="", flush=True)
    
    print(f"\nCollected {len(pnl_list)} PNL values from {num_runs} episodes")
    
    if len(pnl_list) == 0:
        print("ERROR: No valid episodes collected!")
        return
    
    mean_pnl = np.mean(pnl_list)
    median_pnl = np.median(pnl_list)
    std_pnl = np.std(pnl_list)
    min_pnl = np.min(pnl_list)
    max_pnl = np.max(pnl_list)
    
    print(f"\nPNL Statistics:")
    print(f"   Mean:   {mean_pnl:.6f}")
    print(f"   Median: {median_pnl:.6f}")
    print(f"   Std:    {std_pnl:.6f}")
    print(f"   Min:    {min_pnl:.6f}")
    print(f"   Max:    {max_pnl:.6f}")
    
    output_dir = os.path.join(os.getcwd(), "test_results")
    os.makedirs(output_dir, exist_ok=True)
    
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(pnl_list, bins=50, alpha=0.7, color='steelblue', edgecolor='black', linewidth=0.5)
    
    ax.axvline(mean_pnl, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_pnl:.4f}')
    ax.axvline(median_pnl, color='green', linestyle='--', linewidth=2, label=f'Median: {median_pnl:.4f}')
    
    stats_text = f'N = {len(pnl_list)}\nMean = {mean_pnl:.4f}\nMedian = {median_pnl:.4f}\nStd = {std_pnl:.4f}\nMin = {min_pnl:.4f}\nMax = {max_pnl:.4f}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('PNL', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Distribution of Returns: Trained RL Model\n({len(pnl_list)} runs)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    histogram_path = os.path.join(output_dir, 'pnl_distribution_trained_model.png')
    plt.savefig(histogram_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nHistogram saved: {histogram_path}")
    
    stats_path = os.path.join(output_dir, 'pnl_statistics_trained_model.txt')
    with open(stats_path, 'w') as f:
        f.write("PNL Distribution Statistics - Trained RL Model\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Number of runs: {len(pnl_list)}\n")
        f.write(f"Mean:   {mean_pnl:.6f}\n")
        f.write(f"Median: {median_pnl:.6f}\n")
        f.write(f"Std:    {std_pnl:.6f}\n")
        f.write(f"Min:    {min_pnl:.6f}\n")
        f.write(f"Max:    {max_pnl:.6f}\n")
    
    print(f"Statistics saved: {stats_path}")
    
    if hasattr(cfg.logging, 'comet') and cfg.logging.comet.get('enabled', False):
        try:
            from utils.logger import Logger
            temp_logger = Logger(cfg.logging, max_updates=1)
            if temp_logger.exp:
                fig_ml, ax_ml = plt.subplots(figsize=(10, 6))
                n_ml, bins_ml, patches_ml = ax_ml.hist(pnl_list, bins=50, alpha=0.7, color='steelblue', edgecolor='black', linewidth=0.5)
                ax_ml.axvline(mean_pnl, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_pnl:.4f}')
                ax_ml.axvline(median_pnl, color='green', linestyle='--', linewidth=2, label=f'Median: {median_pnl:.4f}')
                stats_text_ml = f'N = {len(pnl_list)}\nMean = {mean_pnl:.4f}\nMedian = {median_pnl:.4f}\nStd = {std_pnl:.4f}\nMin = {min_pnl:.4f}\nMax = {max_pnl:.4f}'
                ax_ml.text(0.02, 0.98, stats_text_ml, transform=ax_ml.transAxes, 
                           fontsize=10, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                ax_ml.set_xlabel('PNL', fontsize=12)
                ax_ml.set_ylabel('Frequency', fontsize=12)
                ax_ml.set_title(f'Distribution of Returns: Trained RL Model\n({len(pnl_list)} runs)', fontsize=14, fontweight='bold')
                ax_ml.legend()
                ax_ml.grid(True, alpha=0.3)
                plt.tight_layout()
                
                temp_logger.exp.log_figure(
                    figure_name='test_pnl_distribution',
                    figure=fig_ml,
                    step=0
                )
                temp_logger.exp.log_metrics({
                    'test_pnl_mean': mean_pnl,
                    'test_pnl_median': median_pnl,
                    'test_pnl_std': std_pnl,
                    'test_pnl_min': min_pnl,
                    'test_pnl_max': max_pnl,
                }, step=0)
                plt.close(fig_ml)
                temp_logger.close()
                print("Results logged to Comet ML")
        except Exception as e:
            print(f"WARNING: Failed to log to Comet ML: {e}")


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.train.seed)
    logger = Logger(cfg.logging, max_updates=cfg.train.max_updates)
    
    print("\n" + "="*60)
    print("LOADING DATA")
    train_days = parse_split(cfg.data, "train")
    val_days   = parse_split(cfg.data, "val")
    test_days  = parse_split(cfg.data, "test")  
    
    if cfg.data.features.use_dynamic:
        attach_dyn(train_days, cfg)
        attach_dyn(val_days, cfg)
        attach_dyn(test_days, cfg)
        dyn_norm_stats = fit_dyn_norm(train_days)
        apply_dyn_norm(train_days + val_days + test_days, dyn_norm_stats)

    print(f"\nData loaded:")
    print(f"   TRAIN: {len(train_days)} days")
    print(f"   VAL:   {len(val_days)} days")
    print(f"   TEST:  {len(test_days)} days")
    print("="*60 + "\n")

    # additional sanity checks on loaded data (mid / bid / ask / trades) ---
    def _validate_days(days, split_name: str):
        for d in days:
            ctx = f"{split_name}:{d.get('path', '')}"
            validate_quotes(
                d["mid"],
                d["best_bid"],
                d["best_ask"],
                trade_price=d["trade_price"],
                trade_size=d["trade_size"],
                max_rel_dev=getattr(cfg.data, "max_rel_dev", 0.30),
                context=ctx,
            )

    _validate_days(train_days, "train")
    _validate_days(val_days, "val")
    _validate_days(test_days, "test")
    
    # check if simple policy mode is enabled 
    use_simple_policy = getattr(cfg.train, 'debug_simple_policy', DEBUG_SIMPLE_POLICY)
    simple_policy_action = getattr(cfg.train, 'simple_policy_action', [0.2, 0.2])  # [bias_offset, spread_offset]
    
    if use_simple_policy:
        print("WARNING: SIMPLE POLICY MODE: model is NOT training, using fixed actions!")
        print(f"   Fixed action: bias={simple_policy_action[0]}, spread={simple_policy_action[1]}")
        print("   All expensive data processing is SKIPPED for speed")
    else:
        print("Training mode active")

    # fit LOB z-norm on train only (evenly spaced windows per day, not just market open)
    m, s = fit_lob_znorm_stats(
        train_days, cfg.data.levels, cfg.data.window_T,
    )
    
    # check validity of normalization statistics
    if m is not None and (np.isnan(m).any() or np.isinf(m).any()):
        print("WARNING: Invalid normalization mean, replacing with zeros")
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    if s is not None and (np.isnan(s).any() or np.isinf(s).any() or (s <= 0).any()):
        print("WARNING: Invalid normalization std, replacing with 1.0")
        s = np.nan_to_num(s, nan=1.0, posinf=1.0, neginf=1.0)
        s = np.maximum(s, 1e-6)
    
    dyn_dim = 0 if (len(train_days)==0 or train_days[0].get("dyn") is None) else train_days[0]["dyn"].shape[1]
    
    # main -----------------------------------------------------
    device = get_device(cfg.train.device)
    print(f"Using device: {device}")
    
    model = AttnLOB(cfg.data.window_T, 2*cfg.data.levels+2*cfg.data.levels, cfg.model.hid, cfg.model.attn_heads, cfg.model.attn_dim, cfg.model.dropout, True, dyn_dim).to(device)
    agent = PPO(model, cfg.agent)
    env = MMEnv(cfg.env)
    step = 0
    norm_stats = (m, s)
    levels = cfg.data.levels
    T = cfg.data.window_T
    dyn_dim = 0 if (len(train_days)==0 or train_days[0].get("dyn") is None) else train_days[0]["dyn"].shape[1]
    
    val_frequency = getattr(cfg.train, 'eval_every', 20)
    train_cumulative_pnl = 0.0
    val_cumulative_pnl_total = 0.0

    max_inv = float(cfg.env.max_inventory_units * cfg.env.min_trade_unit)
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))

    #accumulate multi-episode rollouts (~steps_per_update) for PPO; GAE stays per-episode
    rollout_target_steps = int(getattr(cfg.agent, "steps_per_update", 4096))
    if rollout_target_steps <= 0:
        rollout_target_steps = 1
    acc_buffers = {
        "lob": [], "agent": [], "dyn": [],
        "act": [], "logp_old": [], "adv": [], "ret": [],
    }
    acc_step_count = 0
    ppo_updates_done = 0

    # early stopping uses an EMA over per-eval mean val PnL
    best_val_mean_pnl = float('-inf')
    val_mean_pnl_ema = None
    val_ema_alpha = float(getattr(cfg.train, 'val_ema_alpha', 0.5))
    patience = getattr(cfg.train, 'early_stopping_patience', 5)
    patience_counter = 0
    best_checkpoint_path = None
    all_train_trades = []
    validation_count = 0


    sample_mode = str(getattr(cfg.train, "sample_mode", "random")).lower()
    sequential_chunks = []
    for di, d in enumerate(train_days):
        nd = len(d["mid"])
        max_start_d = nd - cfg.env.episode_len_events - 2
        if max_start_d <= T:
            continue
        valid_mask_d = d.get("valid_starts")
        for t0_seq in range(T, max_start_d, cfg.env.episode_len_events):
            if valid_mask_d is not None and not bool(valid_mask_d[t0_seq]):
                continue
            sequential_chunks.append((di, t0_seq))
    if sample_mode == "sequential" and not sequential_chunks:
        print(
            "WARNING: sample_mode=sequential requested but no chunks of "
            "episode_len_events fit in the training data; falling back to random."
        )
        sample_mode = "random"
    if sample_mode == "sequential":
        print(
            f"sample_mode=sequential: {len(sequential_chunks)} chunks across "
            f"{len(train_days)} day(s); cfg.train.max_updates={cfg.train.max_updates} "
            f"will wrap as needed."
        )

    for upd in range(cfg.train.max_updates):
        if sample_mode == "sequential":
            di, t0 = sequential_chunks[upd % len(sequential_chunks)]
            d = train_days[di]
            n = len(d["mid"])
            max_start = n - cfg.env.episode_len_events - 2
        else:
            d = np.random.choice(train_days)
            n = len(d["mid"])
            max_start = n - cfg.env.episode_len_events - 2
            if max_start <= T:
                continue
            valid_mask = d.get("valid_starts")
            if valid_mask is not None and valid_mask[T : max_start + 1].any():
                allowed = np.flatnonzero(valid_mask[T : max_start + 1]) + T
                t0 = int(np.random.choice(allowed))
            else:
                t0 = np.random.randint(T, max_start)
        sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)

        state = env.reset(**env_reset_kwargs(d, sl_env, vwap_levels=vwap_levels))
        inv_cur = float(state["inv"])
        total_trades_ep = 0

        lob_buf = []
        agent_buf = []
        dyn_buf = []
        act_buf = []
        logp_buf = []
        rew_buf = []
        val_buf = []
        done_buf = []
        inv_buf = []
        prices_buf = []
        trades_buf = []
        fill_buf = []

        episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
        if episode_len_actual <= 0:
            continue

        if use_simple_policy:
            fixed_action = np.array(simple_policy_action, dtype=np.float32)  # [bias_offset, spread_offset]
            
            for t in range(episode_len_actual):
                act_np = fixed_action 
                state, r, done, info = env.step(act_np)
                executed_trades = info.get("executed_trades", [])
                _append_trade_rows(all_train_trades, executed_trades, t0 + t)
                
                n_trades_step = info.get("n_trades_step", 0)
                total_trades_ep += n_trades_step
                inv_cur = float(state["inv"])
                inv_buf.append(inv_cur)
                
                # for visualization only
                prices_buf.append({
                    'mid_price': info.get('mid_price', 0.0),
                    'agent_bid': info.get('agent_bid', 0.0),
                    'agent_ask': info.get('agent_ask', 0.0),
                    'market_bid': info.get('market_bid', 0.0),
                    'market_ask': info.get('market_ask', 0.0),
                })
                
                if done:
                    break
            
            # simple policy metrics
            inv_tensor = torch.tensor(inv_buf, device=device) if inv_buf else torch.tensor([0.0], device=device)
            inv_mean = inv_tensor.mean()
            inv_abs_mean = inv_tensor.abs().mean()
            
            with torch.no_grad():
                a1_val = float(simple_policy_action[0])
                a2_val = float(simple_policy_action[1])
                metrics_dict = {
                    "a1_mean": a1_val,  # fixed action
                    "a1_std": 0.0,
                    "a1_min": a1_val,
                    "a1_max": a1_val,
                    "a2_mean": a2_val,  # fixed action
                    "a2_std": 0.0,
                    "a2_min": a2_val,
                    "a2_max": a2_val,
                    "inv_mean": inv_mean.item(),
                    "inv_abs_mean": inv_abs_mean.item(),
                    "inv_std": inv_tensor.std().item() if len(inv_tensor) > 1 else 0.0,
                    "inv_last": inv_tensor[-1].item() if len(inv_tensor) > 0 else 0.0,
                    "trades": total_trades_ep,
                }
                logger.log_metrics(metrics_dict, step=step)
            
        else:
            # NORMAL TRAINING MODE
            indices = [t0 + t for t in range(episode_len_actual)]
            
            lob_tensor_batch, dyn_tensor_batch = build_lob_windows_batch(
                d, indices, levels, T, norm_stats, device
            )  
            
            debug_log = []  

            for t in range(episode_len_actual):
                lob_seq = lob_tensor_batch[t:t+1]  # [1, T, F]

                time_left = max(0.0, (episode_len_actual - t) / max(episode_len_actual, 1))
                inv_norm = float(np.clip(inv_cur / max(max_inv, 1e-8), -1.0, 1.0))
                agent_state = torch.tensor([[inv_norm, time_left]], dtype=torch.float32, device=device)

                dyn_vec = None
                if dyn_tensor_batch is not None:
                    dyn_vec = dyn_tensor_batch[t:t+1]

                a, logp_t, v = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec))

                act_np = np.array(a.squeeze(0).cpu().detach().tolist(), dtype=np.float32)
                state, r, done, info = env.step(act_np)

                n_trades_step = info.get("n_trades_step", 0)
                total_trades_ep += n_trades_step

                inv_cur = float(state["inv"])
                inv_buf.append(inv_cur)
                
                # for visualization
                prices_buf.append({
                    'mid_price': info.get('mid_price', 0.0),
                    'agent_bid': info.get('agent_bid'),
                    'agent_ask': info.get('agent_ask'),
                    'market_bid': info.get('market_bid', 0.0),
                    'market_ask': info.get('market_ask', 0.0),
                    'quote_bid': info.get('quote_bid', True),
                    'quote_ask': info.get('quote_ask', True),
                })
                
                # for trades visualization
                executed_trades = info.get('executed_trades', [])
                _append_trade_rows(all_train_trades, executed_trades, t0 + t)
                if executed_trades:
                    trades_buf.append({
                        'mid_price': info.get('mid_price', 0.0),
                        'market_bid': info.get('market_bid', 0.0),
                        'market_ask': info.get('market_ask', 0.0),
                        'trades': [_trade_dict(trade) for trade in executed_trades]
                    })
                else:
                    trades_buf.append({
                        'mid_price': info.get('mid_price', 0.0),
                        'market_bid': info.get('market_bid', 0.0),
                        'market_ask': info.get('market_ask', 0.0),
                        'trades': []
                    })
                fill_buf.append({
                    'requested_volume': info.get('step_requested_volume', 0.0),
                    'executed_volume': info.get('step_executed_volume', 0.0),
                })

                lob_buf.append(lob_seq.squeeze(0))  # [T, F]
                agent_buf.append(agent_state.squeeze(0))  # [2]

                if dyn_vec is None:
                    if dyn_dim > 0:
                        dyn_buf.append(torch.zeros(dyn_dim, device=device))
                    else:
                        dyn_buf.append(torch.zeros(0, device=device))
                else:
                    dyn_buf.append(dyn_vec.squeeze(0))  # [dyn_dim]

                act_buf.append(a.squeeze(0))
                logp_buf.append(logp_t.squeeze(0))
                rew_buf.append(torch.tensor(r, dtype=torch.float32, device=device))
                val_buf.append(v.squeeze(0))
                done_buf.append(done)

                if done:
                    break

            if len(rew_buf) == 0:
                continue

            lob_tensor = torch.stack(lob_buf, dim=0)
            agent_tensor = torch.stack(agent_buf, dim=0)
            dyn_tensor = torch.stack(dyn_buf, dim=0)
            act_tensor = torch.stack(act_buf, dim=0)
            logp_old_tensor = torch.stack(logp_buf, dim=0).detach()
            rew_tensor = torch.stack(rew_buf, dim=0)
            reward_scale = float(getattr(cfg.env, "reward_scale", 1.0))
            if reward_scale != 1.0:
                rew_tensor = rew_tensor * reward_scale
            val_tensor = torch.stack(val_buf, dim=0)
            done_tensor = torch.tensor(done_buf, dtype=torch.bool, device=device)

            if done_tensor[-1]:
                next_v = torch.tensor(0.0, device=device)
            else:
                # bootstrap V(s_T) with one extra forward pass on the next state
                next_idx = t0 + len(rew_buf)
                if next_idx < n:
                    next_lob, next_dyn = build_lob_windows_batch(d, [next_idx], levels, T, norm_stats, device)
                    next_inv_norm = float(np.clip(inv_cur / max(max_inv, 1e-8), -1.0, 1.0))
                    next_time_left = max(0.0, (episode_len_actual - len(rew_buf)) / max(episode_len_actual, 1))
                    next_agent_state = torch.tensor([[next_inv_norm, next_time_left]], dtype=torch.float32, device=device)
                    _, _, next_v_t = agent.act(dict(lob_seq=next_lob, agent_state=next_agent_state, dyn=next_dyn))
                    next_v = next_v_t.squeeze(0).detach()
                else:
                    next_v = torch.tensor(0.0, device=device)

            adv_tensor, ret_tensor = agent.compute_gae(rew_tensor, val_tensor, done_tensor, next_v)

            logger.log_metrics(
                {
                    "reward_mean": rew_tensor.mean().item(),
                    "reward_std": rew_tensor.std().item() if len(rew_tensor) > 1 else 0.0,
                    "reward_min": rew_tensor.min().item(),
                    "reward_max": rew_tensor.max().item(),
                    "return_mean": ret_tensor.mean().item(),
                    "adv_std": adv_tensor.std().item() if len(adv_tensor) > 1 else 0.0,
                    "rollout_steps": float(len(rew_tensor)),
                },
                step=step,
            )

            acc_buffers["lob"].append(lob_tensor.detach())
            acc_buffers["agent"].append(agent_tensor.detach())
            acc_buffers["dyn"].append(dyn_tensor.detach())
            acc_buffers["act"].append(act_tensor.detach())
            acc_buffers["logp_old"].append(logp_old_tensor.detach())
            acc_buffers["adv"].append(adv_tensor.detach())
            acc_buffers["ret"].append(ret_tensor.detach())
            acc_step_count += int(lob_tensor.shape[0])

            inv_tensor = torch.tensor(inv_buf, device=device)
            inv_mean = inv_tensor.mean()
            inv_std = inv_tensor.std() if len(inv_tensor) > 1 else torch.tensor(0.0, device=device)
            inv_last = inv_tensor[-1]
            inv_abs_mean = inv_tensor.abs().mean()

            with torch.no_grad():
                a1 = act_tensor[:, 0]
                a2 = act_tensor[:, 1]
                
                metrics_dict = {
                    "a1_mean": a1.mean().item(),
                    "a1_std": a1.std().item(),
                    "a1_min": a1.min().item(),
                    "a1_max": a1.max().item(),
                    "a2_mean": a2.mean().item(),
                    "a2_std": a2.std().item(),
                    "a2_min": a2.min().item(),
                    "a2_max": a2.max().item(),
                    "inv_mean": inv_mean.item(),
                    "inv_abs_mean": inv_abs_mean.item(),
                    "inv_std": inv_std.item() if isinstance(inv_std, torch.Tensor) else inv_std,
                    "inv_last": inv_last.item(),
                    "trades": total_trades_ep,
                }
                
                logger.log_metrics(metrics_dict, step=step)

            #flush accumulator and run one PPO update when >= steps_per_update transitions
            if acc_step_count >= rollout_target_steps:
                batch = {
                    "lob": torch.cat(acc_buffers["lob"], dim=0),
                    "agent": torch.cat(acc_buffers["agent"], dim=0),
                    "dyn": torch.cat(acc_buffers["dyn"], dim=0),
                    "act": torch.cat(acc_buffers["act"], dim=0),
                    "logp_old": torch.cat(acc_buffers["logp_old"], dim=0),
                    "adv": torch.cat(acc_buffers["adv"], dim=0),
                    "ret": torch.cat(acc_buffers["ret"], dim=0),
                }
                ppo_stats = agent.update(batch, cfg.agent.epochs, cfg.agent.minibatch_size)
                ppo_updates_done += 1
                ppo_log = {
                    "ppo_updates": ppo_updates_done,
                    "ppo_batch_size": int(batch["lob"].shape[0]),
                }
                if ppo_stats:
                    ppo_log.update(ppo_stats)
                logger.log_metrics(ppo_log, step=step)
                _write_ppo_dashboard_event(env, step, ppo_updates_done, batch, ppo_stats)
                if not ppo_stats:
                    print(
                        f"WARNING: PPO update #{ppo_updates_done} produced no stats "
                        f"(batch={int(batch['lob'].shape[0])}); dashboard logged batch actions only"
                    )
                for k in acc_buffers:
                    acc_buffers[k] = []
                acc_step_count = 0

        em = env.episode_metrics()
        n_trades = em["gross_vol"] / env.min_unit
        pnl = em.get("pnl", em["final_value"]) 
        train_cumulative_pnl += pnl
        
        logger.log_metrics(
            dict(
                pnl=pnl,
                cumulative_pnl=train_cumulative_pnl,
                nd_pnl=nd_pnl(pnl, em["avg_spread"]),
                pnlmap=pnlmap(pnl, em["mean_abs_pos"]),
                pr=profit_ratio(pnl, em["gross_vol"]),
                trades = n_trades,
                fill_ratio=em.get("fill_ratio", 0.0),
                partial_fill_rate=em.get("partial_fill_rate", 0.0),
                liquidity_limited_rate=em.get("liquidity_limited_rate", 0.0),

                #quote diagnostics: cross_rate (inside book) vs mean_dist_bps (too far to fill)
                quote_cross_rate=em.get("quote_cross_rate", 0.0),
                quote_touch_rate=em.get("quote_touch_rate", 0.0),
                quote_mean_dist_bps=em.get("quote_mean_dist_bps", 0.0),
                avg_spread_bps=em.get("avg_spread_bps", 0.0),
            ),
            step=step,
        )
        
        if logger.should_log_plots(step):
            if len(prices_buf) > 0:
                logger.log_prices_plot(prices_buf, step=step, prefix="train_")
            
            if len(trades_buf) > 0:
                logger.log_trades_plot(trades_buf, step=step, prefix="train_")
            if len(fill_buf) > 0:
                logger.log_fill_plot(fill_buf, step=step, prefix="train_")
        
        # run validation periodically ------------------------------------
        if step % val_frequency == 0 and step > 0:
            val_metrics = run_validation(agent, val_days, env, logger, step, cfg, norm_stats, levels, T, dyn_dim, device, max_inv=max_inv)

            if val_metrics is not None:
                mean_val_pnl = val_metrics.get('val_pnl', 0.0)
                val_pnl_list = val_metrics.get('val_pnl_list', [])
                val_cumulative_pnl_total += sum(val_pnl_list) if val_pnl_list else mean_val_pnl * min(10, len(val_days))

                if val_mean_pnl_ema is None:
                    val_mean_pnl_ema = mean_val_pnl
                else:
                    val_mean_pnl_ema = val_ema_alpha * mean_val_pnl + (1.0 - val_ema_alpha) * val_mean_pnl_ema

                val_metrics['val_cumulative_pnl'] = val_cumulative_pnl_total
                val_metrics['val_mean_pnl'] = mean_val_pnl
                val_metrics['val_mean_pnl_ema'] = val_mean_pnl_ema

                logger.log_metrics({
                    'val_cumulative_pnl': val_cumulative_pnl_total,
                    'val_mean_pnl': mean_val_pnl,
                    'val_mean_pnl_ema': val_mean_pnl_ema,
                    'val_episodes_count': len(val_pnl_list) if val_pnl_list else 0,
                }, step=step)

                is_new_best = val_mean_pnl_ema > best_val_mean_pnl
                write_validation_event(
                    env.dashboard_writer,
                    val_idx=validation_count,
                    train_step=step,
                    train_episode_id=env.dashboard_episode_id,
                    val_mean_pnl=mean_val_pnl,
                    val_mean_pnl_ema=val_mean_pnl_ema,
                    val_cumulative_pnl=val_cumulative_pnl_total,
                    val_episodes_count=len(val_pnl_list) if val_pnl_list else 0,
                    is_new_best=is_new_best,
                )
                validation_count += 1

                if is_new_best:
                    best_val_mean_pnl = val_mean_pnl_ema
                    patience_counter = 0

                    checkpoint_dir = os.path.join(os.getcwd(), "checkpoints")
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    best_checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_best.pth")
                    torch.save({
                        'step': step,
                        'val_mean_pnl': mean_val_pnl,
                        'val_mean_pnl_ema': val_mean_pnl_ema,
                        'model_state_dict': model.state_dict(),
                        'agent_state_dict': agent.model.state_dict(),
                    }, best_checkpoint_path)
                    print(f"New best checkpoint! val_mean_pnl_ema={val_mean_pnl_ema:.6f} (mean={mean_val_pnl:.6f})")
                    if logger.exp:
                        logger.exp.log_model("best_model", best_checkpoint_path, overwrite=True)
                else:
                    patience_counter += 1
                    print(f"WARNING: val_mean_pnl_ema did not improve ({val_mean_pnl_ema:.6f} <= {best_val_mean_pnl:.6f}); patience {patience_counter}/{patience}")
                    if patience_counter >= patience:
                        print(f"\nEARLY STOPPING at step {step} (best val_mean_pnl_ema={best_val_mean_pnl:.6f})")
                        break
            
            # save intermediate checkpoint
            checkpoint_dir = os.path.join(os.getcwd(), "checkpoints")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_step_{step}.pth")
            checkpoint_data = {
                'step': step,
                'model_state_dict': model.state_dict(),
                'agent_state_dict': agent.model.state_dict(),
            }
            torch.save(checkpoint_data, checkpoint_path)
        
        step += 1

    # final flush: run one last PPO update on whatever rollouts are still
    # queued in the accumulator 
    if not use_simple_policy and acc_step_count > 0:
        batch = {
            "lob": torch.cat(acc_buffers["lob"], dim=0),
            "agent": torch.cat(acc_buffers["agent"], dim=0),
            "dyn": torch.cat(acc_buffers["dyn"], dim=0),
            "act": torch.cat(acc_buffers["act"], dim=0),
            "logp_old": torch.cat(acc_buffers["logp_old"], dim=0),
            "adv": torch.cat(acc_buffers["adv"], dim=0),
            "ret": torch.cat(acc_buffers["ret"], dim=0),
        }
        ppo_stats = agent.update(batch, cfg.agent.epochs, cfg.agent.minibatch_size)
        ppo_updates_done += 1
        ppo_log = {
            "ppo_updates": ppo_updates_done,
            "ppo_batch_size": int(batch["lob"].shape[0]),
        }
        if ppo_stats:
            ppo_log.update(ppo_stats)
        logger.log_metrics(ppo_log, step=max(step - 1, 0))
        _write_ppo_dashboard_event(env, max(step - 1, 0), ppo_updates_done, batch, ppo_stats)
        for k in acc_buffers:
            acc_buffers[k] = []
        acc_step_count = 0

    # save final checkpoint
    checkpoint_dir = os.path.join(os.getcwd(), "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    final_checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_final.pth")
    final_checkpoint_data = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'agent_state_dict': agent.model.state_dict(),
    }
    torch.save(final_checkpoint_data, final_checkpoint_path)
    print(f"\nFinal checkpoint saved: {final_checkpoint_path}")

    # save all executed trades from training -------------------------------------
    trades_output_dir = os.path.join(os.getcwd(), "training_results")
    os.makedirs(trades_output_dir, exist_ok=True)
    trades_output_path = os.path.join(trades_output_dir, "train_all_trades.csv")
    with open(trades_output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "price", "volume", "direction"])
        writer.writerows(all_train_trades)
    print(f"All training trades saved: {trades_output_path} ({len(all_train_trades)} rows)")
    
    # use best checkpoint if available
    if best_checkpoint_path and os.path.exists(best_checkpoint_path):
        print(f"Using best checkpoint: {best_checkpoint_path}")
        final_checkpoint_path = best_checkpoint_path
    
    # upload final checkpoint to Comet ML
    if logger.exp:
        logger.exp.log_model("final_model", final_checkpoint_path, overwrite=True)
        print(f"Checkpoint uploaded to Comet ML")
    
    logger.close()
    
    # automatically run test distribution after training ------------------------
    print("\n" + "="*60)
    print("AUTOMATIC TEST DISTRIBUTION")
    print("="*60)
    
    try:
        run_model_distribution(
            agent=agent,
            test_days=test_days,
            env=env,
            cfg=cfg,
            norm_stats=norm_stats,
            levels=levels,
            T=T,
            dyn_dim=dyn_dim,
            device=device,
            checkpoint_path=final_checkpoint_path
        )
        print("="*60)
        print("Test distribution completed successfully!")
        print("="*60)
    except Exception as e:
        print(f"ERROR: Error running test distribution: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n   Run test manually:")
        print(f"   python src/eval.py train.checkpoint_path={final_checkpoint_path}")


if __name__ == "__main__": 
    main()