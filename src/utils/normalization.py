import numpy as np
def fit_znorm(X, eps=1e-6):
    m = X.mean(axis=0, keepdims=True); s = X.std(axis=0, keepdims=True)+eps
    return m, s
def apply_znorm(X, m, s): return (X-m)/s
def maxnorm(x, maxv=None, eps=1e-6):
    m = np.max(np.abs(x)) if maxv is None else maxv; return x/(m+eps)
