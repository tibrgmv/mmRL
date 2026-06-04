import os
import warnings
import numpy as np
import torch
import hydra
from omegaconf import DictConfig

warnings.filterwarnings('ignore', category=UserWarning)
os.environ['PYTHONWARNINGS'] = 'ignore'
np.seterr(all='ignore')

from utils.seed import set_seed
from utils.logger import Logger
from utils.metrics import nd_pnl, pnlmap, profit_ratio
from data.parser_csv import parse_split
from utils.dyn_features import stack_dynamic
from utils.normalization import fit_lob_znorm_stats
from data.dataset import make_loader
from env.mm_env import MMEnv
from model.attn_lob import AttnLOB
from agent.ppo import PPO
from train import (
    build_lob_windows_batch,
    build_agent_state,
    attach_dyn,
    apply_dyn_norm,
    fit_dyn_norm,
    env_reset_kwargs,
    get_device,
)

def run_test(agent, test_days, env, logger, cfg, norm_stats, levels, T, dyn_dim, device, checkpoint_path=None):
    """
    Runs test on test data.
    
    Args:
        agent:           Trained agent
        test_days:       List of test days
        env:             Environment
        logger:          Logger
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
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))

    # use all available test days
    num_test_days = min(len(test_days), 7)
    test_days = test_days[:num_test_days]
    
    print(f"\nRunning test on {len(test_days)} days")
    
    all_test_metrics = {
        'test_pnl': [],
        'test_nd_pnl': [],
        'test_pnlmap': [],
        'test_pr': [],
        'test_trades': [],
        'test_inv_mean': [],
        'test_inv_abs_mean': [],
        'test_fill_ratio': [],
        'test_partial_fill_rate': [],
        'test_liquidity_limited_rate': [],
    }
    
    all_test_prices = []  #
    all_test_trades = []
    all_test_fill = []
    
    with torch.no_grad():
        for day_idx, d in enumerate(test_days):
            print(f"   Testing day {day_idx + 1}/{len(test_days)}...")
            n = len(d["mid"])
            max_start = n - cfg.env.episode_len_events - 2
            
            if max_start <= T:
                print(f"   WARNING: Day {day_idx + 1} too short, skipping")
                continue
            
            # run several episodes on each day 
            num_episodes_per_day = 10  
            day_metrics = {
                'pnl': [],
                'nd_pnl': [],
                'pnlmap': [],
                'pr': [],
                'trades': [],
                'inv_mean': [],
                'inv_abs_mean': [],
                'fill_ratio': [],
                'partial_fill_rate': [],
                'liquidity_limited_rate': [],
            }
            
            episodes_run = 0
            episodes_skipped = 0
            
            valid_mask = d.get("valid_starts")
            if valid_mask is not None and valid_mask[T : max_start + 1].any():
                allowed_starts = np.flatnonzero(valid_mask[T : max_start + 1]) + T
            else:
                allowed_starts = None

            for ep in range(num_episodes_per_day):
                if allowed_starts is not None and len(allowed_starts) > 0:
                    t0 = int(np.random.choice(allowed_starts))
                else:
                    t0 = np.random.randint(T, max_start)
                sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)

                state = env.reset(**env_reset_kwargs(d, sl_env, vwap_levels=vwap_levels))
                inv_cur = float(state["inv"])
                
                episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
                if episode_len_actual <= 0:
                    episodes_skipped += 1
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

                    # evaluation: Beta mean (deterministic), not sampled actions
                    a, _, _ = agent.act(
                        dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec),
                        deterministic=True,
                    )
                    act_np = np.array(a.squeeze(0).cpu().detach().tolist(), dtype=np.float32)
                    state, r, done, info = env.step(act_np)
                    
                    inv_cur = float(state["inv"])
                    inv_buf.append(inv_cur)
                    
                    if day_idx == 0 and ep == 0:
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
                            'trades': [
                                {
                                    'side': trade[0],
                                    'price': trade[1],
                                    'volume': trade[2],
                                    **({'kind': trade[3]} if len(trade) > 3 else {}),
                                }
                                for trade in executed_trades
                            ]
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
                
                day_metrics['pnl'].append(pnl)
                day_metrics['nd_pnl'].append(nd_pnl(pnl, em["avg_spread"]))
                day_metrics['pnlmap'].append(pnlmap(pnl, em["mean_abs_pos"]))
                day_metrics['pr'].append(profit_ratio(pnl, em["gross_vol"]))
                day_metrics['trades'].append(n_trades)
                day_metrics['inv_mean'].append(np.mean(inv_buf) if inv_buf else 0.0)
                day_metrics['inv_abs_mean'].append(np.mean(np.abs(inv_buf)) if inv_buf else 0.0)
                day_metrics['fill_ratio'].append(em.get("fill_ratio", 0.0))
                day_metrics['partial_fill_rate'].append(em.get("partial_fill_rate", 0.0))
                day_metrics['liquidity_limited_rate'].append(em.get("liquidity_limited_rate", 0.0))
                
                episodes_run += 1
                
                # save prices for plot
                if day_idx == 0 and ep == 0 and len(prices_buf) > 0:
                    all_test_prices = prices_buf
                    all_test_trades = trades_buf
                    all_test_fill = fill_buf
            
            print(f"      Episodes run: {episodes_run}/{num_episodes_per_day}, skipped: {episodes_skipped}")
            
            if episodes_run == 0:
                print(f"      WARNING: No episodes completed for day {day_idx + 1}!")
                continue
                
            for key in day_metrics:
                if day_metrics[key]:
                    all_test_metrics[f'test_{key}'].append(np.mean(day_metrics[key]))
    
    # average metrics across all days
    final_test_metrics = {}
    cumulative_test_pnl = 0.0
    for key, values in all_test_metrics.items():
        if values:
            final_test_metrics[key] = np.mean(values)
            if key == 'test_pnl':
                cumulative_test_pnl = sum(values)  
    
    # cumulative PNL
    final_test_metrics['test_cumulative_pnl'] = cumulative_test_pnl
    
    logger.log_metrics(final_test_metrics, step=0)
    
    if len(all_test_prices) > 0:
        logger.log_prices_plot(all_test_prices, step=0, prefix="test_")
    if len(all_test_trades) > 0:
        logger.log_trades_plot(all_test_trades, step=0, prefix="test_")
    if len(all_test_fill) > 0:
        logger.log_fill_plot(all_test_fill, step=0, prefix="test_")
    
    print(f"\nTest results:")
    for key, value in final_test_metrics.items():
        print(f"   {key}: {value:.6f}")
    
    return final_test_metrics


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.train.seed)
    logger = Logger(cfg.logging)
    
    # load test data
    print("\n" + "="*60)
    print("LOADING DATA FOR TEST")
    test_days = parse_split(cfg.data, "test")
    train_days = parse_split(cfg.data, "train")  
    
    if cfg.data.features.use_dynamic:
        attach_dyn(train_days, cfg)
        attach_dyn(test_days, cfg)
        dyn_norm_stats = fit_dyn_norm(train_days)
        apply_dyn_norm(train_days + test_days, dyn_norm_stats)

    print(f"\nData loaded:")
    print(f"   TRAIN (for normalization): {len(train_days)} days")
    print(f"   TEST: {len(test_days)} days")
    print("="*60 + "\n")
    
    m, s = fit_lob_znorm_stats(train_days, cfg.data.levels, cfg.data.window_T)
    
    # check validity of normalization statistics
    if m is not None and (np.isnan(m).any() or np.isinf(m).any()):
        print("WARNING: Invalid normalization mean, replacing with zeros")
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    if s is not None and (np.isnan(s).any() or np.isinf(s).any() or (s <= 0).any()):
        print("WARNING: Invalid normalization std, replacing with 1.0")
        s = np.nan_to_num(s, nan=1.0, posinf=1.0, neginf=1.0)
        s = np.maximum(s, 1e-6)
    
    norm_stats = (m, s)
    levels = cfg.data.levels
    T = cfg.data.window_T
    dyn_dim = 0 if (len(train_days) == 0 or train_days[0].get("dyn") is None) else train_days[0]["dyn"].shape[1]
    
    device = get_device(cfg.train.device)
    print(f"Using device: {device}")
    
    # main -----------------------------------------------------
    model = AttnLOB(cfg.data.window_T, 2*cfg.data.levels+2*cfg.data.levels, cfg.model.hid, 
                   cfg.model.attn_heads, cfg.model.attn_dim, cfg.model.dropout, True, dyn_dim).to(device)
    agent = PPO(model, cfg.agent)
    env = MMEnv(cfg.env)
    
    checkpoint_path = getattr(cfg.train, 'checkpoint_path', None)
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print("ERROR: Checkpoint path not specified!")
        print("   Usage: python src/eval.py train.checkpoint_path=path/to/checkpoint.pth")
        return
    
    # test -----------------------------------------------------
    run_test(agent, test_days, env, logger, cfg, norm_stats, levels, T, dyn_dim, device, checkpoint_path)
    
    logger.close()
    print("\nTest completed!")


if __name__ == "__main__":
    main()
