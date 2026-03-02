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
        self.initial_portfolio_value = 0.0              # cash (0) + inv (0) * initial price = 0
        self.initial_price = float(self.mid[0]) if len(self.mid) > 0 else 1.0 
        
        self.long_positions = []
        self.short_positions = []
        
        return dict(t=self.t, mid=self.mid[self.t], inv=self.inv)

    def _calculate_discount_factor(self, hold_time):
        if hold_time > 0:
            if self.pnl_discount_type == "exponential":
                return np.exp(-self.pnl_discount_rate * hold_time)
            else:  # linear
                return max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
        else:
            return 1.0

    def step(self, a):
        a1 = float(np.clip(a[0],0,1))
        a2 = float(np.clip(a[1],0,1))

        m  = self.mid[self.t]
        bias = a1 * self.max_bias * m
        
        # compute spread --------------------------------------------
        min_spread_absolute = 2 * self.tick_size    # Minimum 2 ticks
        min_spread_relative = m * 0.0001            # Minimum 0.01% of price 
        min_spread = max(min_spread_absolute, min_spread_relative)
        desired_spread = a2 * self.max_spread * m
        sp = max(desired_spread, min_spread)        # guarantee minimum spread
        
        # compute prices --------------------------------------------
        pr = m - np.sign(self.inv) * bias
        pa = pr + sp/2
        pb = pr - sp/2
        
        # round prices to multiples of tick_size
        pa = round(pa / self.tick_size) * self.tick_size
        pb = round(pb / self.tick_size) * self.tick_size
        
        # check for negative spread
        actual_spread = pa - pb
        if actual_spread < min_spread_absolute:
            pr_rounded = round(pr / self.tick_size) * self.tick_size
            # set spread exactly to 2 ticks
            pa = pr_rounded + min_spread_absolute
            pb = pr_rounded
            pa = round(pa / self.tick_size) * self.tick_size
            pb = round(pb / self.tick_size) * self.tick_size
            if pa <= pb:
                pa = pb + min_spread_absolute
            actual_spread = pa - pb
        
        assert actual_spread >= min_spread_absolute, f"Spread became zero: pa={pa}, pb={pb}, spread={actual_spread}"

        self.avg_spread += sp

        # trading logic --------------------------------------------
        trade_pnl = 0.0
        n_trades_step = 0

        buy_condition = (pb >= self.bb[self.t] and 
                         pb <= m and  
                         self.inv < self.max_units * self.min_unit and 
                         actual_spread >= min_spread)

        sell_condition = (pa <= self.ba[self.t] and 
                          pa >= m and  
                          self.inv > -self.max_units * self.min_unit and 
                          actual_spread >= min_spread)
        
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
        
        # buy logic ----------------------------------------------
        if buy_condition:
            volume = self.min_unit
            self.inv  += volume
            self.cash -= volume * pb 
            self.gvol += volume
            
            base_trade_pnl = volume * (m - pb)
            
            # track position opening time and apply discounting
            if self.pnl_time_discount:
                if inv_before < 0:
                    closed_volume = min(volume, abs(inv_before))
                    remaining_volume = volume - closed_volume
                    
                    total_discount = 0.0
                    total_closed_volume = 0.0

                    # close short positions (FIFO)
                    while closed_volume > 0 and len(self.short_positions) > 0:
                        time_opened, pos_volume = self.short_positions.pop(0)
                        hold_time = self.t - time_opened
                        close_vol = min(closed_volume, pos_volume)
                        discount_factor = self._calculate_discount_factor(hold_time)
                        total_discount += discount_factor * close_vol
                        total_closed_volume += close_vol
                        
                        closed_volume -= close_vol
                        if pos_volume > close_vol:
                            self.short_positions.insert(0, (time_opened, pos_volume - close_vol))
                    
                    # apply weighted discount to closed portion
                    if total_closed_volume > 0:
                        avg_discount = total_discount / total_closed_volume
                        closed_pnl = (total_closed_volume * (m - pb)) * avg_discount
                        trade_pnl += closed_pnl
                    
                    new_long_volume = remaining_volume
                else:
                    # no short positions to close - opening new long position
                    new_long_volume = volume
                
                # add new long position if any (no discount for new positions)
                if new_long_volume > 0:
                    self.long_positions.append((self.t, new_long_volume))
                    trade_pnl += new_long_volume * (m - pb)

            # still track positions even if discounting is disabled 
            else:
                self.long_positions.append((self.t, volume))
                trade_pnl += base_trade_pnl
            
            n_trades_step += 1

        # sell logic ----------------------------------------------
        if sell_condition:
            volume    = self.min_unit
            self.inv  -= volume
            self.cash += volume * pa
            self.gvol += volume
            
            base_trade_pnl = -volume * (m - pa)
            
            if self.pnl_time_discount:
                if inv_before > 0:
                    closed_volume = min(volume, inv_before)
                    remaining_volume = volume - closed_volume
                    
                    total_discount = 0.0
                    total_closed_volume = 0.0
                    while closed_volume > 0 and len(self.long_positions) > 0:
                        time_opened, pos_volume = self.long_positions.pop(0)
                        hold_time = self.t - time_opened
                        close_vol = min(closed_volume, pos_volume)
                        discount_factor = self._calculate_discount_factor(hold_time)
                        total_discount += discount_factor * close_vol
                        total_closed_volume += close_vol
                        
                        closed_volume -= close_vol
                        if pos_volume > close_vol:
                            self.long_positions.insert(0, (time_opened, pos_volume - close_vol))
                    
                    if total_closed_volume > 0:
                        avg_discount = total_discount / total_closed_volume
                        closed_pnl = (-total_closed_volume * (m - pa)) * avg_discount
                        trade_pnl += closed_pnl
                    
                    new_short_volume = remaining_volume
                else:
                    new_short_volume = volume
                
                if new_short_volume > 0:
                    self.short_positions.append((self.t, new_short_volume))
                    trade_pnl += -new_short_volume * (m - pa)
            else:
                self.short_positions.append((self.t, volume))
                trade_pnl += base_trade_pnl
            
            n_trades_step += 1
        

        # parts of reward function ----------------------------------------------

        # 1 - dpnl - penalty for unrealized PNL from price changes (discourages holding inventory)
        prev_price = self.mid[self.t-1] if self.t > 0 else m
        prevv = self.cash + self.inv * prev_price   # previous portfolio value
        currv = self.cash + self.inv * m            # current portfolio value
        dpnl = currv - prevv                        # change in portfolio value
        
        price_scale = max(m, 1.0) 
        
        # limit dpnl to avoid huge jumps from price changes
        max_dpnl_per_step = price_scale * self.min_unit * 0.01  
        dpnl_clipped = np.clip(dpnl, -max_dpnl_per_step, max_dpnl_per_step)
        damp = dpnl_clipped - max(0.0, self.eta * dpnl_clipped)
        damp_normalized = (damp / price_scale) * 0.05
        
        # 2 - main reward: profit from trades 
        trade_pnl_normalized = trade_pnl / price_scale
        
        # 3 - small bonus for trading activity (encourages trading)
        trade_bonus = 0.005 * n_trades_step
          
        # 4 - reward for using larger spread (more profit potential)
        spread_usage_reward = 0.01 * (a2 - 0.3)  
        spread_usage_reward = max(0.0, spread_usage_reward)  
        spread_usage_reward = spread_usage_reward / price_scale  
        
        # 5 - quadratic penalty for inventory (encourages staying near zero)
        inventory_penalty = (self.zeta * 0.5 * (self.inv**2)) / price_scale 
        
        # 6 - additional penalty when inventory approaches maximum (risk management)
        max_inv_units = self.max_units * self.min_unit
        inv_ratio = abs(self.inv) / max_inv_units if max_inv_units > 0 else 0
        max_inv_penalty = (0.5 * (inv_ratio ** 2) * max_inv_units) / price_scale if inv_ratio > 0.3 else 0  
        
        # 7 - small reward for maintaining low inventory (incentivizes inventory control)
        inv_reward = (-0.02 * abs(self.inv)) / price_scale if abs(self.inv) < max_inv_units * 0.2 else 0  
        
        self.t += 1
        self.posabs += abs(self.inv)
        done = self.t >= min(self.episode_len, len(self.mid) - 1)

        # 8 - liquidation penalty 
        liquidation_penalty = 0.0
        if done and self.inv != 0:
            px = self.mid[self.t - 1] if self.t > 0 else m
            px_scale = max(px, 1.0)
            
            if self.pnl_time_discount and (len(self.long_positions) > 0 or len(self.short_positions) > 0):
                total_volume = 0.0
                total_weighted_discount = 0.0
                
                for time_opened, pos_volume in self.long_positions:
                    hold_time = self.t - time_opened
                    discount_factor = self._calculate_discount_factor(hold_time)
                    total_weighted_discount += discount_factor * pos_volume
                    total_volume += pos_volume
                
                for time_opened, pos_volume in self.short_positions:
                    hold_time = self.t - time_opened
                    discount_factor = self._calculate_discount_factor(hold_time)
                    total_weighted_discount += discount_factor * pos_volume
                    total_volume += pos_volume
                
                # apply average discount to liquidation (in reward calculation, not in cash)
                if total_volume > 0:
                    avg_discount = total_weighted_discount / total_volume
                    actual_liquidation_value = -self.inv * px
                    discounted_liquidation_value = actual_liquidation_value * avg_discount
                    self.cash += actual_liquidation_value
                else:
                    self.cash += -self.inv * px

            else: # No discounting
                self.cash += -self.inv * px
            
            # reduce penalty - agent already lost on liquidation through cash
            liquidation_penalty = (0.1 * abs(self.inv) * px) / px_scale  
            self.gvol += abs(self.inv)
            self.inv = 0
            self.long_positions = []
            self.short_positions = []
        
        r = damp_normalized + trade_pnl_normalized + trade_bonus + spread_usage_reward - inventory_penalty - max_inv_penalty + inv_reward - liquidation_penalty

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
                    market_ask=market_ask)
        return dict(t=self.t, mid=current_price, inv=self.inv), r, done, info

    def episode_metrics(self):
        k = max(1, self.t)
        
        final_price = self.mid[self.t - 1] if self.t > 0 else self.mid[0]
        final_portfolio_value = self.cash + self.inv * final_price
        
        # normalize and clip PNL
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
