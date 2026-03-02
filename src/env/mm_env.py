import numpy as np
class MMEnv:
    def __init__(self, cfg):
        # parameters for market making environment ----------------------------
        self.min_unit = cfg.min_trade_unit
        self.max_units = cfg.max_inventory_units
        self.latency = cfg.latency_events
        self.episode_len = cfg.episode_len_events
        self.fees_bps = cfg.fees_bps           # fees in basis points
        self.eta = cfg.eta                     # damping factor for PNL
        self.zeta = cfg.zeta                   # inventory penalty
        self.max_bias = cfg.max_bias
        self.max_spread = cfg.max_spread
        self.tick_size = getattr(cfg, "tick_size", 0.01)
        
        # P&L time-based discounting parameters ----------------------------
        self.pnl_time_discount = getattr(cfg, "pnl_time_discount", False)
        self.pnl_discount_type = getattr(cfg, "pnl_discount_type", "exponential")  
        self.pnl_discount_rate = getattr(cfg, "pnl_discount_rate", 0.001)
        self.pnl_max_hold_time = getattr(cfg, "pnl_max_hold_time", 100)
        
        # risk-adjusted PnL parameters ---------------------------------------
        self.risk_time1 = getattr(cfg, "risk_time1", 60.0)      # minimum time for risk adjustment (in time steps)
        self.risk_time2 = getattr(cfg, "risk_time2", 900.0)     # maximum time for risk adjustment (in time steps)
        self.risk_curve_prof = getattr(cfg, "risk_curve_prof", 2.5)     # exponential weight for profits
        self.risk_curve_loss = getattr(cfg, "risk_curve_loss", 0.75)    # exponential weight for losses
        
        # inventory and idle penalties --------------------------------------
        self.lambda_inventory = getattr(cfg, "lambda_inventory", 0.1)   # inventory exposure penalty
        self.lambda_idle = getattr(cfg, "lambda_idle", 0.25)            # idle position penalty
        self.grace_per = getattr(cfg, "grace_per", 0.1)                 # grace period for exposure (10%)
        self.gamma_inv = getattr(cfg, "gamma_inv", 1.5)                 # power for exposure penalty
        
        # deep quote parameters ---------------------------------------------
        self.allow_deep_quotes = getattr(cfg, "allow_deep_quotes", True)    # allow very deep quotes (0.3-1%)
        self.allow_no_quote = getattr(cfg, "allow_no_quote", True)          # allow not quoting on a side
        self.deep_spread_min = getattr(cfg, "deep_spread_min", 0.003)       # 0.3% minimum for deep quotes
        self.deep_spread_max = getattr(cfg, "deep_spread_max", 0.01)        # 1% maximum for deep quotes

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
        self.initial_portfolio_value = 0.0              
        self.initial_price = float(self.mid[0]) if len(self.mid) > 0 else 1.0 
        
        self.long_positions = []    # [(time_opened, volume, entry_price)]
        self.short_positions = []   # [(time_opened, volume, entry_price)]
        
        self.total_periods = 0
        self.active_periods = 0  
        self.filled_periods = 0  
        
        self.prev_unrealized_pnl = 0.0
        
        return dict(t=self.t, mid=self.mid[self.t], inv=self.inv)

    def _calculate_discount_factor(self, hold_time):
        if hold_time > 0:
            if self.pnl_discount_type == "exponential":
                return np.exp(-self.pnl_discount_rate * hold_time)
            else:  # linear
                return max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
        else:
            return 1.0
    
    def _risk_adj_close_at(self, u_ts, u_px, entry_ts, entry_px, tick_price, size, entry_money):
        dt = float(u_ts - entry_ts)
        if dt < 0.0:
            dt = 0.0
        
        r = np.clip((dt - self.risk_time1) / self.risk_time2, 0.0, 1.0)
        raw = float(u_px) * tick_price * float(size) + entry_money
        
        if raw < 0.0:
            w = np.exp(+self.risk_curve_loss * r)
        elif raw > 0.0:
            w = np.exp(-self.risk_curve_prof * r)
        else:
            w = 1.0
        
        return raw * w

    def step(self, a):
        a1 = float(np.clip(a[0], 0, 1))
        a2 = float(np.clip(a[1], 0, 1))

        m  = self.mid[self.t]
        bias = a1 * self.max_bias * m
        
        min_spread_absolute = 2 * self.tick_size    
        min_spread_relative = m * 0.0001            
        min_spread = max(min_spread_absolute, min_spread_relative)
        
        if self.allow_deep_quotes:
            if a2 < 0.3:
                desired_spread = (a2 / 0.3) * self.max_spread * m
            elif a2 < 0.7:
                deep_factor = (a2 - 0.3) / 0.4  
                desired_spread = self.deep_spread_min * m + deep_factor * (self.deep_spread_max - self.deep_spread_min) * m
            else:
                very_deep_factor = (a2 - 0.7) / 0.3  
                desired_spread = self.deep_spread_max * m + very_deep_factor * (0.01 - self.deep_spread_max) * m
        else:
            desired_spread = a2 * self.max_spread * m
        
        sp = max(desired_spread, min_spread) if desired_spread > 0 else 0
        
        pr = m - np.sign(self.inv) * bias
        
        quote_bid = True
        quote_ask = True
        
        if self.allow_no_quote:
            if a2 < 0.01:
                if self.inv > 0:
                    quote_bid = False  
                elif self.inv < 0:
                    quote_ask = False  
        
        if quote_bid and quote_ask and sp > 0:
            pa = pr + sp/2
            pb = pr - sp/2
        elif quote_bid and not quote_ask:
            pb = pr - sp/2 if sp > 0 else pr - min_spread/2
            pa = None  
        elif quote_ask and not quote_bid:
            pa = pr + sp/2 if sp > 0 else pr + min_spread/2
            pb = None  
        else:
            # Don't quote at all
            pa = None
            pb = None
        
        # round prices to multiples of tick_size 
        if pa is not None:
            pa = round(pa / self.tick_size) * self.tick_size
        if pb is not None:
            pb = round(pb / self.tick_size) * self.tick_size
        
        # check for negative spread 
        if pa is not None and pb is not None:
            actual_spread = pa - pb
            if actual_spread < min_spread_absolute and (quote_bid and quote_ask):
                pr_rounded = round(pr / self.tick_size) * self.tick_size
                # set spread exactly to 2 ticks
                pa = pr_rounded + min_spread_absolute
                pb = pr_rounded
                pa = round(pa / self.tick_size) * self.tick_size
                pb = round(pb / self.tick_size) * self.tick_size
                if pa <= pb:
                    pa = pb + min_spread_absolute
                actual_spread = pa - pb
            
            if quote_bid and quote_ask:
                assert actual_spread >= min_spread_absolute, f"Spread became zero: pa={pa}, pb={pb}, spread={actual_spread}"
        else:
            actual_spread = min_spread_absolute

        self.avg_spread += sp

        # trading logic --------------------------------------------
        trade_pnl = 0.0
        n_trades_step = 0

        buy_condition = (quote_bid and 
                         pb is not None and
                         pb >= self.bb[self.t] and 
                         pb <= m and  
                         self.inv < self.max_units * self.min_unit and 
                         (actual_spread >= min_spread if quote_bid and quote_ask else True))

        sell_condition = (quote_ask and 
                          pa is not None and
                          pa <= self.ba[self.t] and 
                          pa >= m and  
                          self.inv > -self.max_units * self.min_unit and 
                          (actual_spread >= min_spread if quote_bid and quote_ask else True))
        
        if buy_condition and sell_condition:
            if self.inv > 0:
                # priority to sell - close long position
                sell_condition = True
                buy_condition = False
            elif self.inv < 0:
                # priority to buy  - close short position
                buy_condition = True
                sell_condition = False
            else:
                # inventory = 0, choose by better spread
                buy_spread_advantage = pb - self.bb[self.t]  
                sell_spread_advantage = self.ba[self.t] - pa  
                if sell_spread_advantage >= buy_spread_advantage:
                    sell_condition = True
                    buy_condition = False
                else:
                    buy_condition = True
                    sell_condition = False
        
        # for realized PNL calculation
        inv_before = self.inv
        
        # Track executed trades for visualization
        executed_trades = []  # List of (price, side, volume) tuples
        
        # buy logic ----------------------------------------------
        if buy_condition:
            volume = self.min_unit
            self.inv  += volume
            entry_money = -volume * pb
            self.cash += entry_money
            self.gvol += volume
            executed_trades.append(('buy', pb, volume))  
            
            # track position opening time and apply risk-adjusted PnL
            if inv_before < 0:
                # Closing short positions (FIFO) with risk-adjusted PnL
                closed_volume = min(volume, abs(inv_before))
                remaining_volume = volume - closed_volume
                
                total_risk_adj_pnl = 0.0
                total_closed_volume = 0.0

                # close short positions (FIFO)
                while closed_volume > 0 and len(self.short_positions) > 0:
                    time_opened, pos_volume, entry_px = self.short_positions.pop(0)
                    hold_time = self.t - time_opened
                    close_vol = min(closed_volume, pos_volume)
                    
                    entry_money_short = close_vol * entry_px
                    risk_adj_pnl_close = self._risk_adj_close_at(
                        self.t, pb, time_opened, entry_px, 1.0, -close_vol, entry_money_short
                    )
                    total_risk_adj_pnl += risk_adj_pnl_close
                    total_closed_volume += close_vol
                    
                    closed_volume -= close_vol
                    if pos_volume > close_vol:
                        self.short_positions.insert(0, (time_opened, pos_volume - close_vol, entry_px))
                
                trade_pnl += total_risk_adj_pnl
                new_long_volume = remaining_volume
            else:
                # no short positions to close - opening new long position
                new_long_volume = volume
            
            # add new long position if any
            if new_long_volume > 0:
                self.long_positions.append((self.t, new_long_volume, pb))
                # No immediate PnL for opening position, will be calculated on close
            
            self.filled_periods += 1
            n_trades_step += 1

        # sell logic ----------------------------------------------
        if sell_condition:
            volume    = self.min_unit
            self.inv  -= volume
            entry_money = volume * pa
            self.cash += entry_money
            self.gvol += volume
            executed_trades.append(('sell', pa, volume))  # Track executed sell trade
            
            # track position opening time and apply risk-adjusted PnL
            if inv_before > 0:
                # Closing long positions (FIFO) with risk-adjusted PnL
                closed_volume = min(volume, inv_before)
                remaining_volume = volume - closed_volume
                
                total_risk_adj_pnl = 0.0
                total_closed_volume = 0.0
                
                while closed_volume > 0 and len(self.long_positions) > 0:
                    time_opened, pos_volume, entry_px = self.long_positions.pop(0)
                    hold_time = self.t - time_opened
                    close_vol = min(closed_volume, pos_volume)
                    
                    entry_money_long = -close_vol * entry_px
                    risk_adj_pnl_close = self._risk_adj_close_at(
                        self.t, pa, time_opened, entry_px, 1.0, close_vol, entry_money_long
                    )
                    total_risk_adj_pnl += risk_adj_pnl_close
                    total_closed_volume += close_vol
                    
                    closed_volume -= close_vol
                    if pos_volume > close_vol:
                        self.long_positions.insert(0, (time_opened, pos_volume - close_vol, entry_px))
                
                trade_pnl += total_risk_adj_pnl
                new_short_volume = remaining_volume
            else:
                new_short_volume = volume
            
            # add new short position if any
            if new_short_volume > 0:
                self.short_positions.append((self.t, new_short_volume, pa))
                # No immediate PnL for opening position, will be calculated on close
            
            self.filled_periods += 1
            n_trades_step += 1
        

        price_scale = max(m, 1.0)
        
        self.total_periods += 1
        if abs(self.inv) > 0:
            self.active_periods += 1
        
        trade_pnl_normalized = trade_pnl / price_scale
        
        curr_unrealized_pnl = 0.0
        
        for time_opened, pos_volume, entry_px in self.long_positions:
            entry_money = -pos_volume * entry_px
            curr_unrealized_pnl += self._risk_adj_close_at(
                self.t, m, time_opened, entry_px, 1.0, pos_volume, entry_money
            )
        
        for time_opened, pos_volume, entry_px in self.short_positions:
            entry_money = pos_volume * entry_px
            curr_unrealized_pnl += self._risk_adj_close_at(
                self.t, m, time_opened, entry_px, 1.0, -pos_volume, entry_money
            )
        
        unrealized_pnl_change = (curr_unrealized_pnl - self.prev_unrealized_pnl) / price_scale
        self.prev_unrealized_pnl = curr_unrealized_pnl  # Update for next step
        
        max_inv_units = self.max_units * self.min_unit
        exposure = abs(self.inv) / max_inv_units if max_inv_units > 0 else 0.0
        exposure = np.clip(exposure, 0.0, 1.0)
        
        expo_pen = 0.0
        if exposure > self.grace_per:
            z = (exposure - self.grace_per) / (1.0 - self.grace_per)
            if z > 0.0:
                expo_pen = np.power(z, self.gamma_inv)
        
        exposure_penalty = self.lambda_inventory * expo_pen
        
        if self.active_periods > 0:
            idle_ratio = max(0.0, (self.active_periods - self.filled_periods) / max(1, self.active_periods))
        else:
            idle_ratio = 0.0
        
        idle_penalty = self.lambda_idle * idle_ratio
        
        activity_share = self.active_periods / max(1, self.total_periods)
        
        base_score = trade_pnl_normalized + unrealized_pnl_change - exposure_penalty - idle_penalty
        
        mom_scale = max(1.0, abs(base_score) * 2.0) if base_score != 0 else 1.0
        normalized_score = np.arcsinh(base_score / mom_scale) * mom_scale * np.sqrt(activity_share)
        
        self.t += 1
        self.posabs += abs(self.inv)
        done = self.t >= min(self.episode_len, len(self.mid) - 1)

        liquidation_penalty = 0.0
        if done and self.inv != 0:
            px = self.mid[self.t - 1] if self.t > 0 else m
            px_scale = max(px, 1.0)
            
            total_liquidation_pnl = 0.0
            for time_opened, pos_volume, entry_px in self.long_positions:
                entry_money = -pos_volume * entry_px
                total_liquidation_pnl += self._risk_adj_close_at(
                    self.t, px, time_opened, entry_px, 1.0, pos_volume, entry_money
                )
            
            for time_opened, pos_volume, entry_px in self.short_positions:
                entry_money = pos_volume * entry_px
                total_liquidation_pnl += self._risk_adj_close_at(
                    self.t, px, time_opened, entry_px, 1.0, -pos_volume, entry_money
                )
            
            self.cash += -self.inv * px
            
            liquidation_penalty = (total_liquidation_pnl - (-self.inv * px)) / px_scale
            self.gvol += abs(self.inv)
            self.inv = 0
            self.long_positions = []
            self.short_positions = []
        
        r = normalized_score - liquidation_penalty

        current_price = self.mid[self.t - 1] if self.t > 0 else m


        # for visualization ---------------------------------------------------------
        market_bid = self.bb[self.t - 1] if self.t > 0 else self.bb[0]
        market_ask = self.ba[self.t - 1] if self.t > 0 else self.ba[0]
        info = dict(pnl=self.cash + self.inv * current_price,
                    n_trades_step=n_trades_step,
                    mid_price=current_price,
                    agent_bid=pb,  
                    agent_ask=pa,  
                    market_bid=market_bid,
                    market_ask=market_ask,
                    quote_bid=quote_bid,  
                    quote_ask=quote_ask, 
                    executed_trades=executed_trades)  
        return dict(t=self.t, mid=current_price, inv=self.inv), r, done, info

    def episode_metrics(self):
        k = max(1, self.t)
        
        final_price = self.mid[self.t - 1] if self.t > 0 else self.mid[0]
        final_portfolio_value = self.cash + self.inv * final_price
        
        pnl = np.clip(
            (final_portfolio_value - self.initial_portfolio_value) / max(self.initial_price, 1.0),
            -self.min_unit * 10,
            self.min_unit * 10
        )
        
        return dict(
            avg_spread=self.avg_spread/k,
            mean_abs_pos=self.posabs/k,
            gross_vol=self.gvol,
            final_value=final_portfolio_value,
            pnl=pnl
        )
