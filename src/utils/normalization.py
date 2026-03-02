import numpy as np
def fit_znorm(X, eps=1e-6):
    # check for NaN and inf in input data
    if np.isnan(X).any() or np.isinf(X).any():
        print("WARNING: NaN or inf detected in fit_znorm input, replacing with 0")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    m = X.mean(axis=0, keepdims=True)
    s = X.std(axis=0, keepdims=True) + eps
    
    # check for NaN and inf in mean
    if np.isnan(m).any() or np.isinf(m).any():
        print("WARNING: NaN or inf in mean, replacing with 0")
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    
    # check for NaN and inf in std
    if np.isnan(s).any() or np.isinf(s).any() or (s <= 0).any():
        print("WARNING: NaN, inf, or non-positive values in std, replacing with eps")
        s = np.nan_to_num(s, nan=eps, posinf=eps, neginf=eps)
        s = np.maximum(s, eps)  # Ensure all values >= eps
    
    return m, s

def apply_znorm(X, m, s, eps=1e-6):
    # check for NaN and inf in input data
    if np.isnan(X).any() or np.isinf(X).any():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # check for NaN and inf in mean
    if m is not None and (np.isnan(m).any() or np.isinf(m).any()):
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    
    # check for NaN and inf in std
    if s is not None:
        if np.isnan(s).any() or np.isinf(s).any() or (s <= 0).any():
            s = np.nan_to_num(s, nan=eps, posinf=eps, neginf=eps)
            s = np.maximum(s, eps)
    
    # final result
    result = (X - m) / s if (m is not None and s is not None) else X
    
    if np.isnan(result).any() or np.isinf(result).any():
        print("WARNING: NaN or inf in apply_znorm result, clipping values")
        result = np.nan_to_num(result, nan=0.0, posinf=10.0, neginf=-10.0)
        result = np.clip(result, -10.0, 10.0)  # Limit extreme values
    
    return result

def maxnorm(x, maxv=None, eps=1e-6):
    # check for NaN and inf in input data
    if np.isnan(x).any() or np.isinf(x).any():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    
    m = np.max(np.abs(x)) if maxv is None else maxv
    
    # check validity of maxv
    if np.isnan(m) or np.isinf(m) or m <= 0:
        m = eps
    
    result = x / (m + eps)
    
    # check result
    if np.isnan(result).any() or np.isinf(result).any():
        result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)
        result = np.clip(result, -1.0, 1.0)
    
    return result
