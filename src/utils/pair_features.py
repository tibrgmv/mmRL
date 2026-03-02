"""
Utilities for computing cointegrated pair features
"""
import numpy as np
from scipy import stats

def compute_cointegration_beta(price1, price2, method='ols'):
    """
    Computes cointegration coefficient beta for a pair of assets
    
    Args:
        price1: prices of first asset
        price2: prices of second asset
        method: computation method ('ols' or 'ratio')
    
    Returns:
        beta: cointegration coefficient
    """
    if method == 'ols':
        # OLS regression: price1 = alpha + beta * price2 + epsilon
        # Use scipy for more stable computation
        slope, intercept, r_value, p_value, std_err = stats.linregress(price2, price1)
        return slope
    elif method == 'ratio':
        # Simple ratio of means
        mean1 = np.mean(price1)
        mean2 = np.mean(price2)
        if mean2 > 0:
            return mean1 / mean2
        else:
            return 1.0
    else:
        raise ValueError(f"Unknown method: {method}")

def compute_spread_features(mid1, mid2, beta=1.0, windows=[50, 200, 600]):
    """
    Computes spread features for cointegrated pair
    
    Args:
        mid1: mid prices of first asset
        mid2: mid prices of second asset
        beta: cointegration coefficient
        windows: windows for moving averages
    
    Returns:
        features: [n_samples, n_features] array of spread features
    """
    spread = mid1 - beta * mid2
    
    features = []
    
    # 1. Current spread
    features.append(spread)
    
    # 2. Percentage spread
    spread_pct = spread / (beta * mid2 + 1e-9)
    features.append(spread_pct)
    
    # 3. Z-score of spread (standardized spread)
    spread_mean = np.mean(spread)
    spread_std = np.std(spread)
    if spread_std > 0:
        spread_zscore = (spread - spread_mean) / spread_std
    else:
        spread_zscore = np.zeros_like(spread)
    features.append(spread_zscore)
    
    # 4. Moving averages of spread
    for w in windows:
        if len(spread) > w:
            ma = np.convolve(spread, np.ones(w) / w, mode='same')
            features.append(ma)
        else:
            features.append(np.zeros_like(spread))
    
    # 5. Deviation from moving averages
    for w in windows:
        if len(spread) > w:
            ma = np.convolve(spread, np.ones(w) / w, mode='same')
            deviation = spread - ma
            features.append(deviation)
        else:
            features.append(np.zeros_like(spread))
    
    # 6. Spread volatility
    spread_returns = np.diff(spread, prepend=spread[0])
    for w in windows:
        if len(spread_returns) > w:
            vol = np.sqrt(np.convolve(spread_returns**2, np.ones(w) / w, mode='same'))
            features.append(vol)
        else:
            features.append(np.zeros_like(spread))
    
    X = np.stack(features, axis=1).astype(np.float32)
    
    # Fill NaN values
    m = np.isnan(X)
    if m.any():
        for j in range(X.shape[1]):
            col = X[:, j]
            idx = np.where(~np.isnan(col))[0]
            if len(idx) == 0:
                col[:] = 0
            else:
                first = idx[0]
                col[:first] = col[first]
                for i in range(1, len(idx)):
                    col[idx[i-1]:idx[i]] = col[idx[i-1]]
                col[idx[-1]:] = col[idx[-1]]
            X[:, j] = col
    
    return X

def attach_pair_dyn(days, cfg):
    """
    Adds dynamic features for a pair of assets
    
    Args:
        days: list of dictionaries with pair data
        cfg: configuration
    """
    from utils.dyn_features import stack_dynamic
    
    for d in days:
        # Dynamic features for first asset
        dyn1 = stack_dynamic(
            d["mid1"], d["trade_dir1"], d["trade_size1"], 
            d["askv1"], d["bidv1"],
            cfg.data.features.rv_windows,
            cfg.data.features.rsi_windows,
            cfg.data.features.ofi_windows,
            cfg.data.features.osi_windows
        )
        
        # Dynamic features for second asset
        dyn2 = stack_dynamic(
            d["mid2"], d["trade_dir2"], d["trade_size2"],
            d["askv2"], d["bidv2"],
            cfg.data.features.rv_windows,
            cfg.data.features.rsi_windows,
            cfg.data.features.ofi_windows,
            cfg.data.features.osi_windows
        )
        
        # Spread features
        spread_feat = compute_spread_features(
            d["mid1"], d["mid2"],
            beta=getattr(cfg.data, 'cointegration_beta', 1.0),
            windows=cfg.data.features.get('spread_windows', [50, 200, 600])
        )
        
        d["dyn1"] = dyn1
        d["dyn2"] = dyn2
        d["spread_feat"] = spread_feat


