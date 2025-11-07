import numpy as np
def osi(vol_buy, vol_sell):
    num=(vol_buy.sum()-vol_sell.sum())
    den=(vol_buy.sum()+vol_sell.sum()+1e-12)
    return num/den

def rsi(prices):
    diff=np.diff(prices, prepend=prices[:1])
    gain=np.clip(diff,0,None).sum()
    loss=np.clip(-diff,0,None).sum()+1e-12
    return gain/(gain+loss)

def realized_vol(prices):
    returns=np.diff(np.log(prices+1e-12), prepend=np.log(prices[:1]+1e-12))
    return np.sqrt(np.sum(returns**2))
