#!/usr/bin/env python3
"""
Simple hypothesis tests for H1-H3 on backtest episode PnL data.

DRL agent: AttnLOB-PPO from checkpoints/checkpoint_best.pth.
H1/H3 read TrainedModel(*) episode PnL from pnl_data.json.
H2 (--collect-h2) loads the checkpoint and runs paired episodes in-process
(same day/t0 per run for DRL and baselines; paired one-sided t-test).

Usage:
  python src/test_hypotheses.py
  python src/test_hypotheses.py --collect-h2 --h2-runs 50
  python src/test_hypotheses.py --checkpoint checkpoints/checkpoint_best.pth
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

SRC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.metrics import pnlmap, profit_ratio

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "checkpoint_best.pth"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def find_latest_run(backtest_root: Path) -> Path:
    runs = sorted(backtest_root.glob("run_*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"No backtest runs in {backtest_root}")
    return runs[-1]


def load_pnl_data(path: Path) -> Dict[str, List[float]]:
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    return {name: [float(x) for x in values] for name, values in data.items()}


def find_drl_pnl_key(pnl_data: Dict[str, List[float]], checkpoint_path: Path) -> str:
    ckpt_name = checkpoint_path.name
    exact = f"TrainedModel({ckpt_name})"
    if exact in pnl_data:
        return exact
    trained = [k for k in pnl_data if k.startswith("TrainedModel(")]
    if len(trained) == 1:
        return trained[0]
    if trained:
        return trained[0]
    raise ValueError(
        f"No TrainedModel(*) entry in pnl_data.json for checkpoint {ckpt_name!r}. "
        "Include trained model in the backtest run."
    )


def split_strategies(
    pnl_data: Dict[str, List[float]],
    checkpoint_path: Path,
) -> Tuple[str, np.ndarray, Dict[str, np.ndarray]]:
    """Return (drl_label, drl_pnls, best baseline per family)."""
    drl_key = find_drl_pnl_key(pnl_data, checkpoint_path)
    drl_pnls = np.asarray(pnl_data[drl_key], dtype=float)
    drl_label = f"AttnLOB-PPO ({checkpoint_path.name})"

    baselines: Dict[str, List[Tuple[str, np.ndarray]]] = {
        "SimpleFixed": [],
        "Stoikov": [],
        "AvellanedaStoikov": [],
    }

    for name, values in pnl_data.items():
        if name.startswith("TrainedModel"):
            continue
        arr = np.asarray(values, dtype=float)
        if name.startswith("SimpleFixed") and "random=True" not in name:
            baselines["SimpleFixed"].append((name, arr))
        elif name.startswith("Stoikov"):
            baselines["Stoikov"].append((name, arr))
        elif name.startswith("AvellanedaStoikov") or name.startswith("Avellaneda"):
            baselines["AvellanedaStoikov"].append((name, arr))

    best_per_family: Dict[str, np.ndarray] = {}
    for family, candidates in baselines.items():
        if not candidates:
            continue
        _, best_arr = max(candidates, key=lambda item: item[1].mean())
        best_per_family[family] = best_arr

    if not best_per_family:
        raise ValueError("No baseline strategies found in pnl_data.json")

    return drl_label, drl_pnls, best_per_family


# ---------------------------------------------------------------------------
# Tail-risk helpers (H3)
# ---------------------------------------------------------------------------

def var_cvar(returns: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    """Historical VaR and CVaR at level alpha (loss tail, negative side)."""
    r = np.asarray(returns, dtype=float)
    q = np.quantile(r, alpha)
    tail = r[r <= q]
    cvar = float(tail.mean()) if len(tail) else q
    return float(q), cvar


def tail_diagnostics(returns: np.ndarray) -> dict:
    r = np.asarray(returns, dtype=float)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=True, bias=False))
    jb_stat, jb_p = stats.jarque_bera(r)
    return {
        "n": len(r),
        "mean": float(r.mean()),
        "std": float(r.std(ddof=1)),
        "skewness": skew,
        "excess_kurtosis": kurt,
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
        "var_5pct": var_cvar(r, 0.05)[0],
        "cvar_5pct": var_cvar(r, 0.05)[1],
    }


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def one_sided_greater_test(sample: np.ndarray, reference: np.ndarray) -> dict:
    """
    H0: mean(sample) <= mean(reference)
    H1: mean(sample) > mean(reference)
    Welch t-test (independent, unequal variance).
    """
    t_stat, p_two = stats.ttest_ind(sample, reference, equal_var=False)
    p_one = p_two / 2 if t_stat > 0 else 1.0 - p_two / 2
    return {
        "mean_sample": float(sample.mean()),
        "mean_reference": float(reference.mean()),
        "diff": float(sample.mean() - reference.mean()),
        "t_stat": float(t_stat),
        "p_value_one_sided": float(p_one),
        "reject_h0_05": p_one < 0.05,
    }


def one_sided_paired_greater_test(sample: np.ndarray, reference: np.ndarray) -> dict:
    """
    H0: mean(sample - reference) <= 0
    H1: mean(sample - reference) > 0
    Paired one-sided t-test on matched episodes (same day, t0).
    """
    sample = np.asarray(sample, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if sample.shape != reference.shape:
        raise ValueError(
            f"Paired H2 requires equal-length samples, got {len(sample)} vs {len(reference)}"
        )
    t_stat, p_one = stats.ttest_rel(sample, reference, alternative="greater")
    diff = sample - reference
    return {
        "mean_sample": float(sample.mean()),
        "mean_reference": float(reference.mean()),
        "diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "p_value_one_sided": float(p_one),
        "reject_h0_05": p_one < 0.05,
    }


def test_h1_profitability(drl: np.ndarray, baselines: Dict[str, np.ndarray]) -> dict:
    best_family = max(baselines, key=lambda k: baselines[k].mean())
    best_arr = baselines[best_family]
    per_baseline = {
        family: one_sided_greater_test(drl, arr)
        for family, arr in baselines.items()
    }
    vs_best = one_sided_greater_test(drl, best_arr)
    return {
        "best_baseline_family": best_family,
        "best_baseline_mean": float(best_arr.mean()),
        "drl_mean": float(drl.mean()),
        "vs_best_baseline": vs_best,
        "vs_each_baseline": per_baseline,
        "h1_supported": vs_best["reject_h0_05"] and vs_best["diff"] > 0,
    }


def test_h2_inventory_efficiency(
    drl_metrics: Dict[str, np.ndarray],
    baseline_metrics: Dict[str, Dict[str, np.ndarray]],
) -> dict:
    """H2 on PNL/MAP and Profit Ratio episode distributions."""
    results = {}
    for metric_key, label in [("pnlmap", "PNL/MAP"), ("pr", "Profit Ratio")]:
        drl_arr = drl_metrics[metric_key]
        best_family = max(
            baseline_metrics,
            key=lambda k: baseline_metrics[k][metric_key].mean(),
        )
        best_arr = baseline_metrics[best_family][metric_key]
        vs_best = one_sided_paired_greater_test(drl_arr, best_arr)
        results[metric_key] = {
            "label": label,
            "drl_mean": float(drl_arr.mean()),
            "best_baseline_family": best_family,
            "best_baseline_mean": float(best_arr.mean()),
            "vs_best": vs_best,
            "h2_supported": vs_best["reject_h0_05"] and vs_best["diff"] > 0,
        }
    return results


def test_h3_tail_risk(drl: np.ndarray, alpha: float = 0.05) -> dict:
    """
    H0: episode returns are not heavy-tailed (approx. normal).
    H1: heavy tails present.
    """
    diag = tail_diagnostics(drl)
    heavy_tailed = diag["excess_kurtosis"] > 0 and diag["jarque_bera_p"] < alpha
    return {
        **diag,
        "h3_supported": heavy_tailed,
        "interpretation": (
            "Heavy tails likely (non-normal, positive excess kurtosis)"
            if heavy_tailed
            else "No strong evidence of heavy tails at 5% level"
        ),
    }


# ---------------------------------------------------------------------------
# Checkpoint loading & H2 metric collection
# ---------------------------------------------------------------------------

def load_eval_context(checkpoint_path: Path):
    """Load cfg, data, AttnLOB-PPO agent, and LOB normalization stats."""
    from data.parser_csv import parse_split
    from omegaconf import OmegaConf
    from run_baselines import (
        _apply_dyn_norm,
        _fit_dyn_norm,
        _fit_lob_norm,
        _load_trained_agent,
        attach_dyn,
    )

    cfg_path = PROJECT_ROOT / "config"
    cfg = OmegaConf.load(cfg_path / "train" / "train.yaml")
    cfg.data = OmegaConf.load(cfg_path / "data" / "data.yaml")
    cfg.env = OmegaConf.load(cfg_path / "env" / "sim.yaml")

    train_days = parse_split(cfg.data, "train")
    test_days = parse_split(cfg.data, "test")
    levels = int(cfg.data.levels)
    T = int(cfg.data.window_T)

    dyn_dim = 0
    if cfg.data.features.use_dynamic:
        attach_dyn(train_days, cfg)
        attach_dyn(test_days, cfg)
        dyn_norm_stats = _fit_dyn_norm(train_days)
        _apply_dyn_norm(train_days + test_days, dyn_norm_stats)
        dyn_dim = int(train_days[0]["dyn"].shape[1]) if train_days else 0

    norm_stats = _fit_lob_norm(train_days, cfg)
    agent, device = _load_trained_agent(cfg, str(checkpoint_path.resolve()), dyn_dim)

    return cfg, test_days, T, levels, norm_stats, agent, device


def run_trained_episode_metrics(
    agent,
    day,
    env,
    cfg,
    t0: int,
    T: int,
    norm_stats,
    levels: int,
    device,
) -> Tuple[float, float]:
    """Run one episode with loaded checkpoint; return (PNL/MAP, Profit Ratio)."""
    from run_baselines import _model_action, env_reset_kwargs

    n = len(day["mid"])
    vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))
    sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
    state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))
    episode_len_actual = min(cfg.env.episode_len_events, n - t0 - 1)

    for local_t in range(episode_len_actual):
        idx = t0 + local_t
        action = _model_action(
            agent, day, idx, state, cfg, norm_stats, levels, T, device,
            episode_len_actual, local_t,
        )
        state, _, done, _ = env.step(action)
        if done:
            break

    em = env.episode_metrics()
    pnl = em["pnl"]
    return float(pnlmap(pnl, em["mean_abs_pos"])), float(profit_ratio(pnl, em["gross_vol"]))


def _sample_episode_start(day, cfg, T: int, rng: np.random.Generator) -> Optional[int]:
    n = len(day["mid"])
    max_start = n - cfg.env.episode_len_events - 2
    if max_start <= T:
        return None
    valid_mask = day.get("valid_starts")
    if valid_mask is not None and valid_mask[T: max_start + 1].any():
        allowed = np.flatnonzero(valid_mask[T: max_start + 1]) + T
        return int(rng.choice(allowed))
    return int(rng.integers(T, max_start))


def _sample_paired_episode(
    test_days: list,
    cfg,
    T: int,
    rng: np.random.Generator,
    max_attempts: int = 50,
) -> Optional[Tuple[object, int]]:
    """Draw one (day, t0) valid for all strategies on this run."""
    for _ in range(max_attempts):
        day = test_days[int(rng.integers(len(test_days)))]
        t0 = _sample_episode_start(day, cfg, T, rng)
        if t0 is not None:
            return day, t0
    return None


def collect_h2_metrics(
    checkpoint_path: Path,
    num_runs: int = 50,
    seed: int = 42,
) -> Tuple[dict, dict]:
    """
    Run paired episodes: per run_idx all strategies share the same (day, t0).

    PNL/MAP and Profit Ratio at index i are comparable across DRL and baselines.
    """
    from baselines.avellaneda_stoikov import AvellanedaStoikovPolicy
    from baselines.simple_fixed import SimpleFixedPolicy
    from baselines.stoikov import StoikovPolicy
    from env.mm_env import MMEnv
    from run_baselines import env_reset_kwargs

    cfg, test_days, T, levels, norm_stats, agent, device = load_eval_context(checkpoint_path)
    env = MMEnv(cfg.env)

    max_inv = int(getattr(cfg.env, "max_inventory_units", 10))
    baseline_policies = {
        "SimpleFixed(0.00/0.02)": SimpleFixedPolicy(bias_offset=0.00, spread_offset=0.02),
        "SimpleFixed(0.00/0.05)": SimpleFixedPolicy(bias_offset=0.00, spread_offset=0.05),
        "SimpleFixed(0.05/0.02)": SimpleFixedPolicy(bias_offset=0.05, spread_offset=0.02),
        "SimpleFixed(0.05/0.05)": SimpleFixedPolicy(bias_offset=0.05, spread_offset=0.05),
        "Stoikov": StoikovPolicy(
            inv_sensitivity=0.25, base_spread=0.06, max_inv_units=max_inv
        ),
        "AvellanedaStoikov": AvellanedaStoikovPolicy(gamma=0.35, kappa=0.50, sigma=0.01),
    }

    out: Dict[str, Dict[str, List[float]]] = {
        "drl": {"pnlmap": [], "pr": []},
        **{name: {"pnlmap": [], "pr": []} for name in baseline_policies},
    }

    def run_baseline_episode(policy, day, t0) -> Tuple[float, float]:
        n = len(day["mid"])
        vwap_levels = int(getattr(cfg.env, "vwap_levels", 5))
        sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
        state = env.reset(**env_reset_kwargs(day, sl_env, vwap_levels=vwap_levels))
        episode_len = min(cfg.env.episode_len_events, n - t0 - 1)
        for _ in range(episode_len):
            action = policy.act(state, cfg.env)
            state, _, done, _ = env.step(action)
            if done:
                break
        em = env.episode_metrics()
        pnl = em["pnl"]
        return float(pnlmap(pnl, em["mean_abs_pos"])), float(profit_ratio(pnl, em["gross_vol"]))

    rng = np.random.default_rng(seed)
    completed = 0
    while completed < num_runs:
        paired = _sample_paired_episode(test_days, cfg, T, rng)
        if paired is None:
            break
        day, t0 = paired

        pm, pr = run_trained_episode_metrics(
            agent, day, env, cfg, t0, T, norm_stats, levels, device,
        )
        out["drl"]["pnlmap"].append(pm)
        out["drl"]["pr"].append(pr)

        for name, policy in baseline_policies.items():
            pm, pr = run_baseline_episode(policy, day, t0)
            out[name]["pnlmap"].append(pm)
            out[name]["pr"].append(pr)

        completed += 1

    drl = {k: np.asarray(out["drl"][k], dtype=float) for k in ("pnlmap", "pr")}

    sf_candidates = {k: v for k, v in out.items() if k.startswith("SimpleFixed")}
    best_sf_key = max(sf_candidates, key=lambda k: np.mean(sf_candidates[k]["pnlmap"]))
    baselines = {
        "SimpleFixed": {k: np.asarray(sf_candidates[best_sf_key][k], dtype=float) for k in ("pnlmap", "pr")},
        "Stoikov": {k: np.asarray(out["Stoikov"][k], dtype=float) for k in ("pnlmap", "pr")},
        "AvellanedaStoikov": {k: np.asarray(out["AvellanedaStoikov"][k], dtype=float) for k in ("pnlmap", "pr")},
    }
    return drl, baselines


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.2e}"


def print_report(
    run_dir: Path,
    checkpoint_path: Path,
    drl_name: str,
    h1: dict,
    h2: Optional[dict],
    h3: dict,
    h2_source: str,
) -> None:
    print("=" * 72)
    print("HYPOTHESIS TESTS  (AttnLOB-PPO vs rule-based baselines)")
    print(f"Data: {run_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"DRL agent: {drl_name}")
    print("=" * 72)

    print("\n--- H1: Profitability ---")
    print(f"  mu_DRL     = {h1['drl_mean']:.6f}")
    print(f"  max_b mu_b = {h1['best_baseline_mean']:.6f}  ({h1['best_baseline_family']})")
    vb = h1["vs_best_baseline"]
    print(f"  delta mu        = {vb['diff']:+.6f}")
    print(f"  Welch t   = {vb['t_stat']:.3f},  p (one-sided) = {_fmt_p(vb['p_value_one_sided'])}")
    verdict = "SUPPORTED" if h1["h1_supported"] else "NOT SUPPORTED"
    print(f"  ==> H1 {verdict}  (need mu_DRL > max_b mu_b at alpha=0.05)")

    print("\n--- H2: Inventory efficiency (PNL/MAP, Profit Ratio) ---")
    if h2 is None:
        print(f"  Skipped — {h2_source}")
    else:
        print(f"  Source: {h2_source}")
        for key in ("pnlmap", "pr"):
            block = h2[key]
            vb = block["vs_best"]
            verdict = "SUPPORTED" if block["h2_supported"] else "NOT SUPPORTED"
            print(f"  [{block['label']}]")
            print(f"    Q_DRL = {block['drl_mean']:.6f},  max_b Q_b = {block['best_baseline_mean']:.6f} ({block['best_baseline_family']})")
            print(f"    p (one-sided) = {_fmt_p(vb['p_value_one_sided'])}  ==> H2 {verdict} for {block['label']}")

    print("\n--- H3: Tail risk (DRL episode returns) ---")
    print(f"  N               = {h3['n']}")
    print(f"  Skewness        = {h3['skewness']:.3f}")
    print(f"  Excess kurtosis = {h3['excess_kurtosis']:.3f}")
    print(f"  Jarque-Bera p   = {_fmt_p(h3['jarque_bera_p'])}")
    print(f"  VaR (5%)        = {h3['var_5pct']:.6f}")
    print(f"  CVaR (5%)       = {h3['cvar_5pct']:.6f}")
    verdict = "SUPPORTED" if h3["h3_supported"] else "NOT SUPPORTED"
    print(f"  ==> H3 {verdict}: {h3['interpretation']}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Test H1-H3 on backtest PnL data")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Backtest run directory with pnl_data.json (default: latest)",
    )
    parser.add_argument(
        "--pnl-json",
        type=Path,
        default=None,
        help="Direct path to pnl_data.json (overrides --run-dir)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"Path to PPO checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--collect-h2",
        action="store_true",
        help="Run episodes with checkpoint to collect PNL/MAP and Profit Ratio for H2",
    )
    parser.add_argument(
        "--h2-runs",
        type=int,
        default=50,
        help="Episodes per strategy when --collect-h2 (default: 50)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level (default: 0.05)",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if args.pnl_json:
        pnl_path = args.pnl_json
        run_dir = pnl_path.parent
    else:
        backtest_root = PROJECT_ROOT / "backtest_results"
        run_dir = args.run_dir or find_latest_run(backtest_root)
        pnl_path = run_dir / "pnl_data.json"

    if not pnl_path.exists():
        raise FileNotFoundError(f"Missing {pnl_path}")

    pnl_data = load_pnl_data(pnl_path)
    drl_name, drl_pnls, baselines = split_strategies(pnl_data, checkpoint_path)

    h1 = test_h1_profitability(drl_pnls, baselines)
    h3 = test_h3_tail_risk(drl_pnls, alpha=args.alpha)

    h2 = None
    h2_source = "pass --collect-h2 to evaluate PNL/MAP and Profit Ratio with checkpoint"
    metrics_path = run_dir / "metrics_data.json"
    ckpt_tag = str(checkpoint_path)
    metrics_ok = False

    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as fp:
            saved = json.load(fp)
        if saved.get("checkpoint") == ckpt_tag:
            drl_m = {k: np.asarray(saved["drl"][k], float) for k in ("pnlmap", "pr")}
            base_m = {
                fam: {k: np.asarray(saved["baselines"][fam][k], float) for k in ("pnlmap", "pr")}
                for fam in saved["baselines"]
            }
            h2 = test_h2_inventory_efficiency(drl_m, base_m)
            h2_source = (
                f"{metrics_path} (paired one-sided t, n={len(drl_m['pnlmap'])}, "
                f"protocol={saved.get('h2_protocol', 'paired')})"
            )
            metrics_ok = True

    if not metrics_ok and args.collect_h2:
        print(f"Loading checkpoint {checkpoint_path.name} …")
        print(f"Collecting H2 metrics ({args.h2_runs} episodes x strategies) …")
        drl_m, base_m = collect_h2_metrics(checkpoint_path, num_runs=args.h2_runs)
        h2 = test_h2_inventory_efficiency(drl_m, base_m)
        h2_source = (
            f"checkpoint {checkpoint_path.name} "
            f"({args.h2_runs} paired episodes, one-sided t-test)"
        )
        cache = {
            "checkpoint": ckpt_tag,
            "h2_protocol": "paired_one_sided_t_same_day_t0",
            "n_pairs": int(len(drl_m["pnlmap"])),
            "drl": {k: drl_m[k].tolist() for k in drl_m},
            "baselines": {
                fam: {k: base_m[fam][k].tolist() for k in base_m[fam]}
                for fam in base_m
            },
        }
        if h2 is not None:
            cache["h2_results"] = {
                key: {
                    "drl_mean": h2[key]["drl_mean"],
                    "best_baseline_family": h2[key]["best_baseline_family"],
                    "best_baseline_mean": h2[key]["best_baseline_mean"],
                    "p_value_one_sided": h2[key]["vs_best"]["p_value_one_sided"],
                    "h2_supported": h2[key]["h2_supported"],
                }
                for key in ("pnlmap", "pr")
            }
        with open(metrics_path, "w", encoding="utf-8") as fp:
            json.dump(cache, fp, indent=2)
        print(f"Saved metrics to {metrics_path}\n")

    print_report(run_dir, checkpoint_path, drl_name, h1, h2, h3, h2_source)


if __name__ == "__main__":
    main()
