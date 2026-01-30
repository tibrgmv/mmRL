"""
Утилиты для вычисления признаков коинтегрированной пары
"""
import numpy as np
from scipy import stats

def compute_cointegration_beta(price1, price2, method='ols'):
    """
    Вычисляет коэффициент коинтеграции beta для пары активов
    
    Args:
        price1: цены первого актива
        price2: цены второго актива
        method: метод вычисления ('ols' или 'ratio')
    
    Returns:
        beta: коэффициент коинтеграции
    """
    if method == 'ols':
        # OLS регрессия: price1 = alpha + beta * price2 + epsilon
        # Используем scipy для более стабильного вычисления
        slope, intercept, r_value, p_value, std_err = stats.linregress(price2, price1)
        return slope
    elif method == 'ratio':
        # Простое отношение средних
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
    Вычисляет признаки спреда для коинтегрированной пары
    
    Args:
        mid1: средние цены первого актива
        mid2: средние цены второго актива
        beta: коэффициент коинтеграции
        windows: окна для скользящих средних
    
    Returns:
        features: [n_samples, n_features] массив признаков спреда
    """
    spread = mid1 - beta * mid2
    
    features = []
    
    # 1. Текущий спред
    features.append(spread)
    
    # 2. Процентный спред
    spread_pct = spread / (beta * mid2 + 1e-9)
    features.append(spread_pct)
    
    # 3. Z-score спреда (стандартизированный спред)
    spread_mean = np.mean(spread)
    spread_std = np.std(spread)
    if spread_std > 0:
        spread_zscore = (spread - spread_mean) / spread_std
    else:
        spread_zscore = np.zeros_like(spread)
    features.append(spread_zscore)
    
    # 4. Скользящие средние спреда
    for w in windows:
        if len(spread) > w:
            ma = np.convolve(spread, np.ones(w) / w, mode='same')
            features.append(ma)
        else:
            features.append(np.zeros_like(spread))
    
    # 5. Отклонение от скользящих средних
    for w in windows:
        if len(spread) > w:
            ma = np.convolve(spread, np.ones(w) / w, mode='same')
            deviation = spread - ma
            features.append(deviation)
        else:
            features.append(np.zeros_like(spread))
    
    # 6. Волатильность спреда
    spread_returns = np.diff(spread, prepend=spread[0])
    for w in windows:
        if len(spread_returns) > w:
            vol = np.sqrt(np.convolve(spread_returns**2, np.ones(w) / w, mode='same'))
            features.append(vol)
        else:
            features.append(np.zeros_like(spread))
    
    X = np.stack(features, axis=1).astype(np.float32)
    
    # Заполняем NaN значения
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
    Добавляет динамические признаки для пары активов
    
    Args:
        days: список словарей с данными пары
        cfg: конфигурация
    """
    from utils.dyn_features import stack_dynamic
    
    for d in days:
        # Динамические признаки для первого актива
        dyn1 = stack_dynamic(
            d["mid1"], d["trade_dir1"], d["trade_size1"], 
            d["askv1"], d["bidv1"],
            cfg.data.features.rv_windows,
            cfg.data.features.rsi_windows,
            cfg.data.features.ofi_windows,
            cfg.data.features.osi_windows
        )
        
        # Динамические признаки для второго актива
        dyn2 = stack_dynamic(
            d["mid2"], d["trade_dir2"], d["trade_size2"],
            d["askv2"], d["bidv2"],
            cfg.data.features.rv_windows,
            cfg.data.features.rsi_windows,
            cfg.data.features.ofi_windows,
            cfg.data.features.osi_windows
        )
        
        # Признаки спреда
        spread_feat = compute_spread_features(
            d["mid1"], d["mid2"],
            beta=getattr(cfg.data, 'cointegration_beta', 1.0),
            windows=cfg.data.features.get('spread_windows', [50, 200, 600])
        )
        
        d["dyn1"] = dyn1
        d["dyn2"] = dyn2
        d["spread_feat"] = spread_feat


