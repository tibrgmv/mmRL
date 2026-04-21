import os
import csv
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
from utils.normalization import fit_znorm, apply_znorm, maxnorm
from env.mm_env import MMEnv
from model.attn_lob import AttnLOB
from agent.ppo import PPO
from utils.validation import validate_quotes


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

    lob = np.concatenate(
        [
            day["askp"][sl, :levels],
            day["askv"][sl, :levels],
            day["bidp"][sl, :levels],
            day["bidv"][sl, :levels],
        ],
        axis=1,
    )

    lobp = np.diff(
        np.log(np.clip(lob[:, :levels] + 1e-9, 1e-9, None)),
        axis=0,
        prepend=lob[:1, :levels],
    )
    lobv = maxnorm(lob[:, levels:], None, 1e-6)
    X = np.concatenate([lobp, lobv], axis=1)

    if norm_stats is not None:
        m, s = norm_stats
        X = apply_znorm(X, m, s)
    
    # check for NaN and inf in data
    if np.isnan(X).any() or np.isinf(X).any():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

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

        lob = np.concatenate(
            [
                day["askp"][sl, :levels],
                day["askv"][sl, :levels],
                day["bidp"][sl, :levels],
                day["bidv"][sl, :levels],
            ],
            axis=1,
        )
        lob_windows.append(lob)
    
    # vectorized processing of all windows
    X_batch = []
    for lob in lob_windows:
        lobp = np.diff(
            np.log(np.clip(lob[:, :levels] + 1e-9, 1e-9, None)),
            axis=0,
            prepend=lob[:1, :levels],
        )
        lobv = maxnorm(lob[:, levels:], None, 1e-6)
        X = np.concatenate([lobp, lobv], axis=1)
        
        if norm_stats is not None:
            m, s = norm_stats
            X = apply_znorm(X, m, s)
        
        if np.isnan(X).any() or np.isinf(X).any():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        X_batch.append(X)
    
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

def build_agent_state(inv, t, cfg, device):
    episode_len = cfg.env.episode_len_events
    time_left = (episode_len - t) / episode_len
    agent_state = torch.tensor([[inv, time_left]], dtype=torch.float32, device=device)
    return agent_state


def _append_trade_rows(trade_log, executed_trades, timestamp):
    """Append trades as (timestamp, price, volume, direction +/-)."""
    for side, price, volume in executed_trades:
        direction = 1 if str(side).lower() == "buy" else -1
        trade_log.append((int(timestamp), float(price), float(volume), direction))

def run_validation(agent, val_days, env, logger, step, cfg, norm_stats, levels, T, dyn_dim, device):
    """
    Runs validation on validation data with cumulative PNL.
    
    Returns:
        dict: Dictionary with validation metrics, including 'val_cumulative_pnl'
    """
    if len(val_days) == 0:
        return None
    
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
            
            t0 = np.random.randint(T, max_start)
            sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
            
            state = env.reset(
                d["mid"][sl_env],
                d["bidp"][sl_env, 0],
                d["askp"][sl_env, 0],
                d["trade_price"][sl_env],
                d["bidv"][sl_env, 0],
                d["askv"][sl_env, 0],
            )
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
                time_left = (episode_len_actual - t) / episode_len_actual
                agent_state = torch.tensor([[inv_cur, time_left]], dtype=torch.float32, device=device)
                
                dyn_vec = None
                if dyn_tensor_batch is not None:
                    dyn_vec = dyn_tensor_batch[t:t+1]
                
                a, _, _ = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec))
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
                    'trades': [{'side': side, 'price': price, 'volume': vol}
                               for side, price, vol in executed_trades]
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
    
    if len(val_prices_all) > 0:
        logger.log_prices_plot(val_prices_all, step=step, prefix="val_")
    if len(val_trades_all) > 0:
        logger.log_trades_plot(val_trades_all, step=step, prefix="val_")
    if len(val_fill_all) > 0:
        logger.log_fill_plot(val_fill_all, step=step, prefix="val_")
    
    
    agent.model.train()  
    
    return val_log_dict


def run_episode(agent, day, env, cfg, t0, T, norm_stats, levels, dyn_dim, device):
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
        time_left = (episode_len_actual - t) / episode_len_actual
        agent_state = torch.tensor([[inv_cur, time_left]], dtype=torch.float32, device=device)
        
        dyn_vec = None
        if dyn_tensor_batch is not None:
            dyn_vec = dyn_tensor_batch[t:t+1]
        
        a, _, _ = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec))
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
            
            t0 = np.random.randint(T, max_start)
            
            pnl = run_episode(agent, day, env, cfg, t0, T, norm_stats, levels, dyn_dim, device)
            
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

    # fit normalization only on train
    X_samp = []
    for d in train_days:
        L = cfg.data.levels
        T = cfg.data.window_T

        n = len(d["mid"])
        if n>T+1:
            sl   = slice(0,T)
            lob  = np.concatenate([d["askp"][sl,:L], d["askv"][sl,:L], d["bidp"][sl,:L], d["bidv"][sl,:L]], axis=1)
            lobp = np.diff(np.log(np.clip(lob[:,:L]+1e-9,1e-9,None)), axis=0, prepend=lob[:1,:L])
            lobv = np.clip(lob[:,L:], -1e9, 1e9)
            X_samp.append(np.concatenate([lobp, lobv], 1))
    m,s = fit_znorm(np.concatenate(X_samp,0)) if X_samp else (None,None)
    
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
    
    # early stopping to control overfitting
    best_val_cumulative_pnl = float('-inf')
    best_val_mean_pnl = float('-inf')  
    patience = getattr(cfg.train, 'early_stopping_patience', 5)
    patience_counter = 0
    best_checkpoint_path = None
    all_train_trades = []

    for upd in range(cfg.train.max_updates):
        d = np.random.choice(train_days)
        n = len(d["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        if max_start <= T:
            continue

        t0 = np.random.randint(T, max_start)
        sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)

        state = env.reset(
            d["mid"][sl_env],
            d["bidp"][sl_env, 0],
            d["askp"][sl_env, 0],
            d["trade_price"][sl_env],
            d["bidv"][sl_env, 0],
            d["askv"][sl_env, 0],
        )
        inv_cur = float(state["inv"])
        total_trades_ep = 0

        lob_buf = []
        agent_buf = []
        dyn_buf = []
        act_buf = []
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
                lob_seq = lob_tensor_batch[t:t+1]  # [1, T, F] - already on GPU
                
                time_left = (episode_len_actual - t) / episode_len_actual
                agent_state = torch.tensor([[inv_cur, time_left]], dtype=torch.float32, device=device)
                
                # dynamic features
                dyn_vec = None
                if dyn_tensor_batch is not None:
                    dyn_vec = dyn_tensor_batch[t:t+1]  # [1, dyn_dim]

                with torch.no_grad():
                    a, _, v = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec))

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
                        'trades': [{'side': side, 'price': price, 'volume': vol} 
                                  for side, price, vol in executed_trades]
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

                act_buf.append(a.squeeze(0))  # [2]
                rew_buf.append(torch.tensor(r, dtype=torch.float32, device=device))
                val_buf.append(v.squeeze(0))  # scalar
                done_buf.append(done)
                
                if done:
                    break

            if len(rew_buf) == 0:
                continue

            lob_tensor = torch.stack(lob_buf, dim=0)        # [N, T, F]
            agent_tensor = torch.stack(agent_buf, dim=0)    # [N, 2]
            dyn_tensor = torch.stack(dyn_buf, dim=0)        # [N, dyn_dim or 0]
            act_tensor = torch.stack(act_buf, dim=0)        # [N, 2]
            rew_tensor = torch.stack(rew_buf, dim=0)        # [N]
            val_tensor = torch.stack(val_buf, dim=0)        # [N]
            done_tensor = torch.tensor(done_buf, dtype=torch.bool, device=device)

            if done_tensor[-1]:
                next_v = torch.tensor(0.0, device=device)
            else:
                next_v = val_tensor[-1]

            adv_tensor, ret_tensor = agent.compute_gae(rew_tensor, val_tensor, done_tensor, next_v)

            batch = {
                "lob": lob_tensor,
                "agent": agent_tensor,
                "dyn": dyn_tensor,
                "act": act_tensor,
                "adv": adv_tensor,
                "ret": ret_tensor,
            }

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

            agent.update(batch, cfg.agent.epochs, cfg.agent.minibatch_size)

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
            ),
            step=step,
        )
        
        if len(prices_buf) > 0:
            logger.log_prices_plot(prices_buf, step=step, prefix="train_")
        
        if len(trades_buf) > 0:
            logger.log_trades_plot(trades_buf, step=step, prefix="train_")
        if len(fill_buf) > 0:
            logger.log_fill_plot(fill_buf, step=step, prefix="train_")
        
        # run validation periodically ------------------------------------
        if step % val_frequency == 0 and step > 0:
            val_metrics = run_validation(agent, val_days, env, logger, step, cfg, norm_stats, levels, T, dyn_dim, device)
            
            if val_metrics is not None:
                mean_val_pnl = val_metrics.get('val_pnl', 0.0)
                
                val_pnl_list = val_metrics.get('val_pnl_list', [])
                
                if val_pnl_list:
                    
                    sum_val_pnl = sum(val_pnl_list)
                    val_cumulative_pnl_total += sum_val_pnl
                else:
                    num_val_episodes_actual = min(10, len(val_days))
                    val_cumulative_pnl_total += mean_val_pnl * num_val_episodes_actual
                
                val_metrics['val_cumulative_pnl'] = val_cumulative_pnl_total
                val_metrics['val_mean_pnl'] = mean_val_pnl  
                
                logger.log_metrics({
                    'val_cumulative_pnl': val_cumulative_pnl_total,
                    'val_mean_pnl': mean_val_pnl,
                    'val_episodes_count': len(val_pnl_list) if val_pnl_list else 0,
                }, step=step)
                
                current_val_pnl = val_cumulative_pnl_total
                current_mean_pnl = mean_val_pnl
                
                # early stopping: check improvement
                if current_val_pnl > best_val_cumulative_pnl:
                    best_val_cumulative_pnl = current_val_pnl
                    best_val_mean_pnl = current_mean_pnl
                    patience_counter = 0
                    
                    # save best checkpoint
                    checkpoint_dir = os.path.join(os.getcwd(), "checkpoints")
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    best_checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_best.pth")
                    checkpoint_data = {
                        'step': step,
                        'val_cumulative_pnl': current_val_pnl,
                        'val_mean_pnl': current_mean_pnl,
                        'model_state_dict': model.state_dict(),
                        'agent_state_dict': agent.model.state_dict(),
                    }
                    torch.save(checkpoint_data, best_checkpoint_path)
                    print(f"New best checkpoint! Val cumulative PNL: {current_val_pnl:.6f} (mean: {current_mean_pnl:.6f})")
                    print(f"   Saved to: {best_checkpoint_path}")
                    
                    if logger.exp:
                        logger.exp.log_model("best_model", best_checkpoint_path, overwrite=True)
                else:
                    patience_counter += 1
                    print(f"WARNING: Val cumulative PNL did not improve ({current_val_pnl:.6f} <= {best_val_cumulative_pnl:.6f})")
                    print(f"   Mean PNL: {current_mean_pnl:.6f} (best mean: {best_val_mean_pnl:.6f})")
                    print(f"   Patience: {patience_counter}/{patience}")
                    
                    if patience_counter >= patience:
                        print(f"\nEARLY STOPPING: Patience exhausted ({patience_counter}/{patience})")
                        print(f"   Best Val cumulative PNL: {best_val_cumulative_pnl:.6f}")
                        print(f"   Best Val mean PNL: {best_val_mean_pnl:.6f}")
                        print(f"   Stopping training at step {step}")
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