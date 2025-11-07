import numpy as np

def _rolling_sum(x, w):
    if w<=1: return x.copy()
    c = np.cumsum(x, dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    out[:w-1] = np.nan
    return out

def realized_vol(mid, w):
    r = np.diff(np.log(np.clip(mid,1e-9,None)), prepend=mid[:1])
    s = _rolling_sum(r*r, w)
    out = np.sqrt(s)
    return out

def rsi(mid, w):
    r = np.diff(mid, prepend=mid[:1])
    up = np.clip(r,0,None)
    dn = np.clip(-r,0,None)
    upw = _rolling_sum(up, w)
    dnw = _rolling_sum(dn, w)
    rs = upw/(dnw+1e-12)
    out = rs/(1+rs)
    return out

def ofi(trade_dir, trade_sz, w):
    x = np.sign(trade_dir.astype(np.float32))*trade_sz
    return _rolling_sum(x, w)

def osi_best(askv1, bidv1, w):
    x = bidv1 - askv1
    return _rolling_sum(x, w)

def stack_dynamic(mid, trade_dir, trade_size, askv, bidv, rv_ws, rsi_ws, ofi_ws, osi_ws):
    feats = []
    for w in rv_ws: feats.append(realized_vol(mid, w))
    for w in rsi_ws: feats.append(rsi(mid, w))
    for w in ofi_ws: feats.append(ofi(trade_dir, trade_size, w))
    for w in osi_ws: feats.append(osi_best(askv[:,0], bidv[:,0], w))
    X = np.stack(feats, axis=1).astype(np.float32)
    m = np.isnan(X)
    if m.any():
        for j in range(X.shape[1]):
            col = X[:,j]
            idx = np.where(~np.isnan(col))[0]
            if len(idx)==0:
                col[:] = 0
            else:
                first = idx[0]
                col[:first] = col[first]
                for i in range(1,len(idx)):
                    col[idx[i-1]:idx[i]] = col[idx[i-1]]
                col[idx[-1]:] = col[idx[-1]]
            X[:,j] = col
    return X
