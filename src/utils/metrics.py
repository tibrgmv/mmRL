import numpy as np
def nd_pnl(pnl, avg_spread):
    return pnl/np.maximum(1e-12, avg_spread)

def pnlmap(pnl, mean_abs_pos):
    return pnl/np.maximum(1e-12, mean_abs_pos)

def profit_ratio(pnl, gross_volume):
    return pnl/np.maximum(1e-12, gross_volume)

def sharpe(returns):
    r=np.asarray(returns); m=r.mean(); s=r.std()+1e-12; return m/s
