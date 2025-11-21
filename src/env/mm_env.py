import numpy as np
class MMEnv:
    def __init__(self, cfg):
        self.min_unit = cfg.min_trade_unit
        self.max_units = cfg.max_inventory_units
        self.latency = cfg.latency_events
        self.episode_len = cfg.episode_len_events
        self.fees_bps = cfg.fees_bps
        self.eta = cfg.eta
        self.zeta = cfg.zeta
        self.max_bias = cfg.max_bias
        self.max_spread = cfg.max_spread
    def reset(self, mid, best_bid, best_ask):
        self.mid  = np.asarray(mid)
        self.bb   = np.asarray(best_bid)
        self.ba   = np.asarray(best_ask)
        self.t    = 0
        self.inv  = 0
        self.cash = 0.0
        self.avg_spread = 0.0
        self.gvol = 0.0
        self.posabs = 0.0
        return dict(t=self.t, mid=self.mid[self.t], inv=self.inv)
    def step(self, a):
        a1=float(np.clip(a[0],0,1))
        a2=float(np.clip(a[1],0,1))

        m  = self.mid[self.t]
        pr = m - np.sign(self.inv) * (a1*self.max_bias)
        sp = a2 * self.max_spread
        pa = pr+sp/2
        pb = pr-sp/2

        self.avg_spread += sp

        trade_pnl = 0.0
        if pb >= self.bb[self.t] and self.inv < self.max_units * self.min_unit:
            volume = self.min_unit
            self.inv  += volume
            self.cash -= volume * pb 
            self.gvol += volume
            trade_pnl += volume * (m-pb)

        if pa <= self.ba[self.t] and self.inv > -self.max_units * self.min_unit:
            volume    = self.min_unit
            self.inv  -= volume
            self.cash += volume * pa
            self.gvol += volume
            trade_pnl += -volume *(m-pa)

        prevv=self.cash+self.inv*(self.mid[self.t-1] if self.t>0 else m)
        currv=self.cash+self.inv*m
        dpnl=currv-prevv
        
        damp=dpnl-max(0.0,self.eta*dpnl)
        r=damp+trade_pnl-self.zeta*(self.inv**2)
        self.t+=1
        self.posabs+=abs(self.inv)
        done=self.t>=min(self.episode_len,len(self.mid)-1)
        if done and self.inv!=0:
            px=self.mid[self.t-1]; self.cash+=-self.inv*px; self.gvol+=abs(self.inv); self.inv=0
        info=dict(pnl=self.cash+self.inv*(self.mid[self.t-1] if self.t>0 else m))
        return dict(t=self.t, mid=self.mid[self.t-1], inv=self.inv), r, done, info
    def episode_metrics(self):
        k=max(1,self.t)
        return dict(avg_spread=self.avg_spread/k, mean_abs_pos=self.posabs/k, gross_vol=self.gvol, final_value=self.cash+self.inv*self.mid[self.t-1])
