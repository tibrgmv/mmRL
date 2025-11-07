# import numpy as np
# class MMEnv:
#     def __init__(self, cfg):
#         self.min_unit = cfg.min_trade_unit
#         self.max_units = cfg.max_inventory_units
#         self.latency = cfg.latency_events
#         self.episode_len = cfg.episode_len_events
#         self.fees_bps = cfg.fees_bps
#         self.eta = cfg.eta
#         self.zeta = cfg.zeta
#         self.max_bias = cfg.max_bias
#         self.max_spread = cfg.max_spread
#         self.t = 0
#         self.inv = 0
#         self.cash = 0.0
#         self.path_mid = None
#         self.avg_spread_acc = 0.0
#         self.gross_vol = 0.0
#         self.pos_abs_acc = 0.0
#     def reset(self, mids):
#         self.path_mid = np.asarray(mids)
#         self.t = 0; self.inv = 0; self.cash = 0.0
#         self.avg_spread_acc = 0.0; self.gross_vol = 0.0; self.pos_abs_acc = 0.0
#         return self._obs()
#     def _obs(self):
#         return dict(t=self.t, mid=self.path_mid[self.t], inv=self.inv)
#     def step(self, a1a2):
#         a1 = float(np.clip(a1a2[0],0,1)); a2 = float(np.clip(a1a2[1],0,1))
#         mid = self.path_mid[self.t]
#         bias = a1*self.max_bias
#         pr = mid - np.sign(self.inv)*bias
#         spread = a2*self.max_spread

#         pa = pr + spread/2.0
#         pb = pr - spread/2.0

#         self.avg_spread_acc += spread
#         buy_hit = pb >= self._best_bid(mid)
#         sell_hit = pa <= self._best_ask(mid)
#         trade_pnl = 0.0
        
#         if buy_hit and self.inv < self.max_units*self.min_unit:
#             vol = self.min_unit; self.inv += vol; self.cash -= vol*pb; self.gross_vol += vol; trade_pnl += vol*(mid - pb)
#         if sell_hit and self.inv > -self.max_units*self.min_unit:
#             vol = self.min_unit; self.inv -= vol; self.cash += vol*pa; self.gross_vol += vol; trade_pnl += -vol*(mid - pa)
#         dpnl = self._value(mid) - self._value(self.path_mid[max(0,self.t-1)])
#         damp = dpnl - max(0.0, self.eta*dpnl)
#         r = damp + trade_pnl - self.zeta*(self.inv**2)
#         self.t += 1
#         self.pos_abs_acc += abs(self.inv)
#         done = self.t >= min(self.episode_len, len(self.path_mid)-1)
#         if done and self.inv != 0:
#             side = -np.sign(self.inv); px = mid
#             self.cash += -self.inv*px; self.gross_vol += abs(self.inv); self.inv = 0
#         info = dict(mid=mid, pa=pa, pb=pb, pnl=self._value(self.path_mid[self.t-1]), trade_pnl=trade_pnl)
#         return self._obs(), r, done, info
#     def _value(self, mid):
#         return self.cash + self.inv*mid
#     def _best_ask(self, mid): return mid + 1e-6
#     def _best_bid(self, mid): return mid - 1e-6
#     def episode_metrics(self):
#         avg_spread = self.avg_spread_acc/max(1,self.t)
#         mean_abs_pos = self.pos_abs_acc/max(1,self.t)
#         return dict(avg_spread=avg_spread, mean_abs_pos=mean_abs_pos, gross_vol=self.gross_vol, final_value=self._value(self.path_mid[self.t-1]))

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
        self.mid = np.asarray(mid); self.bb = np.asarray(best_bid); self.ba = np.asarray(best_ask)
        self.t=0; self.inv=0; self.cash=0.0; self.avg_spread=0.0; self.gvol=0.0; self.posabs=0.0
        return dict(t=self.t, mid=self.mid[self.t], inv=self.inv)
    def step(self, a):
        a1=float(np.clip(a[0],0,1)); a2=float(np.clip(a[1],0,1))
        m=self.mid[self.t]; pr=m - np.sign(self.inv)*(a1*self.max_bias); sp=a2*self.max_spread
        pa=pr+sp/2; pb=pr-sp/2
        self.avg_spread+=sp
        trade_pnl=0.0
        if pb>=self.bb[self.t] and self.inv<self.max_units*self.min_unit:
            v=self.min_unit; self.inv+=v; self.cash-=v*pb; self.gvol+=v; trade_pnl+=v*(m-pb)
        if pa<=self.ba[self.t] and self.inv>-self.max_units*self.min_unit:
            v=self.min_unit; self.inv-=v; self.cash+=v*pa; self.gvol+=v; trade_pnl+=-v*(m-pa)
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
