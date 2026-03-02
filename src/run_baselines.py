import os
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


def run_episode(policy, day, env, cfg, t0, T):
    """Runs a single episode from t0."""
    n = len(day["mid"])
    max_start = n - cfg.env.episode_len_events - 2
    if max_start <= T or t0 >= max_start:
        return None
    
    sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
    state = env.reset(day["mid"][sl_env], day["bidp"][sl_env, 0], day["askp"][sl_env, 0])
    
    episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)
    if episode_len_actual <= 0:
        return None
    
    for t in range(episode_len_actual):
        action = policy.act(state, cfg.env)
        state, r, done, info = env.step(action)
        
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
        
        pnl = run_episode(policy, day, env, cfg, t0, T)
        
        if pnl is not None:
            pnl_list.append(pnl)
        
        if (run_idx + 1) % 10 == 0:
            print(f"{run_idx + 1}/{num_runs} ", end="", flush=True)
    
    return pnl_list


def plot_distributions(results_dict, output_dir):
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
            
            safe_name = name.replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace('=', '_')
            safe_name = ''.join(c if c.isalnum() or c in ('_', '-') else '_' for c in safe_name)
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
        SimpleFixedPolicy(bias_offset=0.2, spread_offset=0.2),
        SimpleFixedPolicy(bias_offset=0.0, spread_offset=0.3),  # Another fixed variant
        StoikovPolicy(inv_sensitivity=0.5, base_spread=0.3, max_inv_units=cfg.env.max_inventory_units),
        AvellanedaStoikovPolicy(gamma=1.0, kappa=0.5, sigma=0.02),  # Increased gamma and sigma for more visible adjustments
    ]
    
    # configuration
    num_runs = getattr(cfg.train, 'baseline_runs', 200)
    base_seed = cfg.train.seed if hasattr(cfg.train, 'seed') else 42
    
    print(f"Configuration:")
    print(f"   Test days: {len(test_days_to_use)}")
    print(f"   Strategies: {len(strategies)}")
    print(f"   Runs per strategy: {num_runs}")
    print(f"   → All strategies tested on random episodes with different seeds")
    print()
    
    # add random quoting strategy for comparison
    strategies.append(SimpleFixedPolicy(bias_offset=0.2, spread_offset=0.2, random_quote=True, random_scale=0.1))
    
    results_dict = {}
    
    for strategy_idx, strategy in enumerate(strategies):
        strategy_name = strategy.get_name()
        print(f"\nRunning strategy: {strategy_name}")
        
        # use different seeds for each strategy
        strategy_seeds = [base_seed + strategy_idx * 10000 + i for i in range(num_runs)]
        pnl_list = run_strategy(strategy, test_days_to_use, env, cfg, num_runs, T, strategy_seeds)
        
        if len(pnl_list) > 0:
            results_dict[strategy_name] = pnl_list
            print(f"\n   Completed: {len(pnl_list)} successful runs")
            print(f"   Mean PNL: {np.mean(pnl_list):.6f}")
            print(f"   Std PNL:  {np.std(pnl_list):.6f}")
            print(f"   Min PNL:  {np.min(pnl_list):.6f}")
            print(f"   Max PNL:  {np.max(pnl_list):.6f}")
        else:
            print(f"\n   WARNING: No successful runs!")
    
    output_dir = os.path.join(os.getcwd(), "baseline_results")
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60 + "\n")
    
    plot_distributions(results_dict, output_dir)
    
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
