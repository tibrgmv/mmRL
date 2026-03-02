#     НА ЭТАПЕ РАЗРАБОТКИ
"""
Environment for market making of cointegrated pair of assets
Trading a pair means: long one asset, short the other (market neutral position)
"""
import numpy as np

class PairMMEnv:
    def __init__(self, cfg):
        self.min_unit = cfg.min_trade_unit
        self.max_units = cfg.max_inventory_units  # maximum position per asset
        self.latency = cfg.latency_events
        self.episode_len = cfg.episode_len_events
        self.fees_bps = cfg.fees_bps
        self.eta = cfg.eta
        self.zeta = cfg.zeta
        self.max_bias = cfg.max_bias
        self.max_spread = cfg.max_spread
        self.tick_size = getattr(cfg, "tick_size", 0.01)
        
        # Cointegration coefficient (beta) - can be configured or computed dynamically
        self.beta = getattr(cfg, "cointegration_beta", 1.0)
        
        # P&L time-based discounting parameters
        self.pnl_time_discount = getattr(cfg, "pnl_time_discount", False)
        self.pnl_discount_type = getattr(cfg, "pnl_discount_type", "exponential")  # "linear" or "exponential"
        self.pnl_discount_rate = getattr(cfg, "pnl_discount_rate", 0.001)
        self.pnl_max_hold_time = getattr(cfg, "pnl_max_hold_time", 100)
        
    def reset(self, mid1, mid2, best_bid1, best_ask1, best_bid2, best_ask2, 
              spread=None, timestamps=None):
        """
        Initialize environment with data for two assets
        
        Args:
            mid1, mid2: mid prices of assets
            best_bid1, best_ask1: best bid/ask of first asset
            best_bid2, best_ask2: best bid/ask of second asset
            spread: historical spread (optional, for computing beta)
            timestamps: timestamps
        """
        self.mid1 = np.asarray(mid1)
        self.mid2 = np.asarray(mid2)
        self.bb1 = np.asarray(best_bid1)
        self.ba1 = np.asarray(best_ask1)
        self.bb2 = np.asarray(best_bid2)
        self.ba2 = np.asarray(best_ask2)
        self.timestamps = timestamps
        
        # Compute pair spread
        self.spread = self.mid1 - self.beta * self.mid2
        
        # If historical spread is provided, can compute beta dynamically
        if spread is not None:
            # Simple method: beta = mean(mid1) / mean(mid2)
            # More advanced: OLS regression mid1 ~ beta * mid2
            mean1 = np.mean(self.mid1)
            mean2 = np.mean(self.mid2)
            if mean2 > 0:
                self.beta = mean1 / mean2
        
        self.t = 0
        self.inv1 = 0  # inventory of first asset (long = positive)
        self.inv2 = 0  # inventory of second asset (short = negative, or vice versa)
        self.cash = 0.0
        self.avg_spread = 0.0
        self.gvol = 0.0
        self.posabs = 0.0
        self.n_buys1 = 0
        self.n_sells1 = 0
        self.n_buys2 = 0
        self.n_sells2 = 0
        self.trades_log = []
        
        # Track position holding times for P&L discounting
        # For asset1: long and short positions
        self.long_positions1 = []  # List of (time_opened, volume) for long positions
        self.short_positions1 = []  # List of (time_opened, volume) for short positions
        # For asset2: long and short positions
        self.long_positions2 = []  # List of (time_opened, volume) for long positions
        self.short_positions2 = []  # List of (time_opened, volume) for short positions
        
        return dict(
            t=self.t, 
            mid1=self.mid1[self.t], 
            mid2=self.mid2[self.t],
            spread=self.spread[self.t],
            inv1=self.inv1,
            inv2=self.inv2
        )
    
    def step(self, a):
        """
        Environment step
        
        Args:
            a: actions [a1_bias, a1_spread, a2_bias, a2_spread]
               or [a1_bias, a1_spread] if same parameters for both assets
        
        Returns:
            state, reward, done, info
        """
        # Support both 4-dimensional and 2-dimensional action vectors
        if len(a) == 2:
            # Apply same parameters to both assets
            a1_bias, a1_spread = float(np.clip(a[0], 0, 1)), float(np.clip(a[1], 0, 1))
            a2_bias, a2_spread = a1_bias, a1_spread
        else:
            a1_bias = float(np.clip(a[0], 0, 1))
            a1_spread = float(np.clip(a[1], 0, 1))
            a2_bias = float(np.clip(a[2], 0, 1))
            a2_spread = float(np.clip(a[3], 0, 1))
        
        m1 = self.mid1[self.t]
        m2 = self.mid2[self.t]
        current_spread = m1 - self.beta * m2
        
        # Compute prices for first asset
        bias1 = a1_bias * self.max_bias * m1
        sp1 = a1_spread * self.max_spread * m1
        pr1 = m1 - np.sign(self.inv1) * bias1
        pa1 = pr1 + sp1 / 2
        pb1 = pr1 - sp1 / 2
        
        # Compute prices for second asset
        bias2 = a2_bias * self.max_bias * m2
        sp2 = a2_spread * self.max_spread * m2
        pr2 = m2 - np.sign(self.inv2) * bias2
        pa2 = pr2 + sp2 / 2
        pb2 = pr2 - sp2 / 2
        
        # Round to tick_size
        pa1 = round(pa1 / self.tick_size) * self.tick_size
        pb1 = round(pb1 / self.tick_size) * self.tick_size
        pa2 = round(pa2 / self.tick_size) * self.tick_size
        pb2 = round(pb2 / self.tick_size) * self.tick_size
        
        # Check minimum spread
        min_spread = self.tick_size
        actual_spread1 = pa1 - pb1
        actual_spread2 = pa2 - pb2
        
        if actual_spread1 < min_spread:
            pr1_rounded = round(pr1 / self.tick_size) * self.tick_size
            pa1 = pr1_rounded + min_spread / 2
            pb1 = pr1_rounded - min_spread / 2
            pa1 = round(pa1 / self.tick_size) * self.tick_size
            pb1 = round(pb1 / self.tick_size) * self.tick_size
            if pa1 <= pb1:
                pa1 = pb1 + min_spread
            actual_spread1 = pa1 - pb1
        
        if actual_spread2 < min_spread:
            pr2_rounded = round(pr2 / self.tick_size) * self.tick_size
            pa2 = pr2_rounded + min_spread / 2
            pb2 = pr2_rounded - min_spread / 2
            pa2 = round(pa2 / self.tick_size) * self.tick_size
            pb2 = round(pb2 / self.tick_size) * self.tick_size
            if pa2 <= pb2:
                pa2 = pb2 + min_spread
            actual_spread2 = pa2 - pb2
        
        self.avg_spread += (sp1 + sp2) / 2
        
        trade_pnl = 0.0
        n_trades_step = 0
        
        # Trading first asset
        buy1_condition = (pb1 >= self.bb1[self.t] and pb1 <= m1 and 
                         self.inv1 < self.max_units * self.min_unit and 
                         actual_spread1 >= min_spread)
        sell1_condition = (pa1 <= self.ba1[self.t] and pa1 >= m1 and 
                          self.inv1 > -self.max_units * self.min_unit and 
                          actual_spread1 >= min_spread)
        
        if buy1_condition and sell1_condition:
            if self.inv1 > 0:
                sell1_condition, buy1_condition = True, False
            elif self.inv1 < 0:
                buy1_condition, sell1_condition = True, False
            else:
                buy_spread_adv = pb1 - self.bb1[self.t]
                sell_spread_adv = self.ba1[self.t] - pa1
                if sell_spread_adv >= buy_spread_adv:
                    sell1_condition, buy1_condition = True, False
                else:
                    buy1_condition, sell1_condition = True, False
        
        # Save inventory before trading for discounting
        inv1_before = self.inv1
        
        if buy1_condition:
            volume = self.min_unit
            self.inv1 += volume
            self.cash -= volume * pb1
            self.gvol += volume
            
            base_trade_pnl = volume * (m1 - pb1)
            
            if self.pnl_time_discount:
                if inv1_before < 0:
                    # Close short positions (FIFO)
                    closed_volume = min(volume, abs(inv1_before))
                    remaining_volume = volume - closed_volume
                    
                    total_discount = 0.0
                    total_closed_volume = 0.0
                    while closed_volume > 0 and len(self.short_positions1) > 0:
                        time_opened, pos_volume = self.short_positions1.pop(0)
                        hold_time = self.t - time_opened
                        close_vol = min(closed_volume, pos_volume)
                        
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        
                        total_discount += discount_factor * close_vol
                        total_closed_volume += close_vol
                        closed_volume -= close_vol
                        if pos_volume > close_vol:
                            self.short_positions1.insert(0, (time_opened, pos_volume - close_vol))
                    
                    if total_closed_volume > 0:
                        avg_discount = total_discount / total_closed_volume
                        closed_pnl = (total_closed_volume * (m1 - pb1)) * avg_discount
                        trade_pnl += closed_pnl
                    
                    if remaining_volume > 0:
                        self.long_positions1.append((self.t, remaining_volume))
                        trade_pnl += remaining_volume * (m1 - pb1)
                else:
                    self.long_positions1.append((self.t, volume))
                    trade_pnl += base_trade_pnl
            else:
                trade_pnl += base_trade_pnl
            
            n_trades_step += 1
            self.n_buys1 += 1
        
        if sell1_condition:
            volume = self.min_unit
            self.inv1 -= volume
            self.cash += volume * pa1
            self.gvol += volume
            
            base_trade_pnl = -volume * (m1 - pa1)
            
            if self.pnl_time_discount:
                if inv1_before > 0:
                    # Close long positions (FIFO)
                    closed_volume = min(volume, inv1_before)
                    remaining_volume = volume - closed_volume
                    
                    total_discount = 0.0
                    total_closed_volume = 0.0
                    while closed_volume > 0 and len(self.long_positions1) > 0:
                        time_opened, pos_volume = self.long_positions1.pop(0)
                        hold_time = self.t - time_opened
                        close_vol = min(closed_volume, pos_volume)
                        
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        
                        total_discount += discount_factor * close_vol
                        total_closed_volume += close_vol
                        closed_volume -= close_vol
                        if pos_volume > close_vol:
                            self.long_positions1.insert(0, (time_opened, pos_volume - close_vol))
                    
                    if total_closed_volume > 0:
                        avg_discount = total_discount / total_closed_volume
                        closed_pnl = (-total_closed_volume * (m1 - pa1)) * avg_discount
                        trade_pnl += closed_pnl
                    
                    if remaining_volume > 0:
                        self.short_positions1.append((self.t, remaining_volume))
                        trade_pnl += -remaining_volume * (m1 - pa1)
                else:
                    self.short_positions1.append((self.t, volume))
                    trade_pnl += base_trade_pnl
            else:
                trade_pnl += base_trade_pnl
            
            n_trades_step += 1
            self.n_sells1 += 1
        
        # Trading second asset
        buy2_condition = (pb2 >= self.bb2[self.t] and pb2 <= m2 and 
                         self.inv2 < self.max_units * self.min_unit and 
                         actual_spread2 >= min_spread)
        sell2_condition = (pa2 <= self.ba2[self.t] and pa2 >= m2 and 
                          self.inv2 > -self.max_units * self.min_unit and 
                          actual_spread2 >= min_spread)
        
        if buy2_condition and sell2_condition:
            if self.inv2 > 0:
                sell2_condition, buy2_condition = True, False
            elif self.inv2 < 0:
                buy2_condition, sell2_condition = True, False
            else:
                buy_spread_adv = pb2 - self.bb2[self.t]
                sell_spread_adv = self.ba2[self.t] - pa2
                if sell_spread_adv >= buy_spread_adv:
                    sell2_condition, buy2_condition = True, False
                else:
                    buy2_condition, sell2_condition = True, False
        
        # Save inventory before trading for discounting
        inv2_before = self.inv2
        
        if buy2_condition:
            volume = self.min_unit
            self.inv2 += volume
            self.cash -= volume * pb2
            self.gvol += volume
            
            base_trade_pnl = volume * (m2 - pb2)
            
            if self.pnl_time_discount:
                if inv2_before < 0:
                    # Close short positions (FIFO)
                    closed_volume = min(volume, abs(inv2_before))
                    remaining_volume = volume - closed_volume
                    
                    total_discount = 0.0
                    total_closed_volume = 0.0
                    while closed_volume > 0 and len(self.short_positions2) > 0:
                        time_opened, pos_volume = self.short_positions2.pop(0)
                        hold_time = self.t - time_opened
                        close_vol = min(closed_volume, pos_volume)
                        
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        
                        total_discount += discount_factor * close_vol
                        total_closed_volume += close_vol
                        closed_volume -= close_vol
                        if pos_volume > close_vol:
                            self.short_positions2.insert(0, (time_opened, pos_volume - close_vol))
                    
                    if total_closed_volume > 0:
                        avg_discount = total_discount / total_closed_volume
                        closed_pnl = (total_closed_volume * (m2 - pb2)) * avg_discount
                        trade_pnl += closed_pnl
                    
                    if remaining_volume > 0:
                        self.long_positions2.append((self.t, remaining_volume))
                        trade_pnl += remaining_volume * (m2 - pb2)
                else:
                    self.long_positions2.append((self.t, volume))
                    trade_pnl += base_trade_pnl
            else:
                trade_pnl += base_trade_pnl
            
            n_trades_step += 1
            self.n_buys2 += 1
        
        if sell2_condition:
            volume = self.min_unit
            self.inv2 -= volume
            self.cash += volume * pa2
            self.gvol += volume
            
            base_trade_pnl = -volume * (m2 - pa2)
            
            if self.pnl_time_discount:
                if inv2_before > 0:
                    # Close long positions (FIFO)
                    closed_volume = min(volume, inv2_before)
                    remaining_volume = volume - closed_volume
                    
                    total_discount = 0.0
                    total_closed_volume = 0.0
                    while closed_volume > 0 and len(self.long_positions2) > 0:
                        time_opened, pos_volume = self.long_positions2.pop(0)
                        hold_time = self.t - time_opened
                        close_vol = min(closed_volume, pos_volume)
                        
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        
                        total_discount += discount_factor * close_vol
                        total_closed_volume += close_vol
                        closed_volume -= close_vol
                        if pos_volume > close_vol:
                            self.long_positions2.insert(0, (time_opened, pos_volume - close_vol))
                    
                    if total_closed_volume > 0:
                        avg_discount = total_discount / total_closed_volume
                        closed_pnl = (-total_closed_volume * (m2 - pa2)) * avg_discount
                        trade_pnl += closed_pnl
                    
                    if remaining_volume > 0:
                        self.short_positions2.append((self.t, remaining_volume))
                        trade_pnl += -remaining_volume * (m2 - pa2)
                else:
                    self.short_positions2.append((self.t, volume))
                    trade_pnl += base_trade_pnl
            else:
                trade_pnl += base_trade_pnl
            
            n_trades_step += 1
            self.n_sells2 += 1
        
        # Trade logging
        real_timestamp = (self.timestamps[self.t] 
                         if self.timestamps is not None and self.t < len(self.timestamps) 
                         else None)
        
        if buy1_condition:
            self.trades_log.append({
                'timestamp': self.t,
                'real_timestamp': real_timestamp,
                'asset': 'asset1',
                'type': 'BUY',
                'price': pb1,
                'volume': self.min_unit,
                'market_price': m1,
                'inv1_after': self.inv1,
                'inv2_after': self.inv2,
                'cash': self.cash
            })
        
        if sell1_condition:
            self.trades_log.append({
                'timestamp': self.t,
                'real_timestamp': real_timestamp,
                'asset': 'asset1',
                'type': 'SELL',
                'price': pa1,
                'volume': self.min_unit,
                'market_price': m1,
                'inv1_after': self.inv1,
                'inv2_after': self.inv2,
                'cash': self.cash
            })
        
        if buy2_condition:
            self.trades_log.append({
                'timestamp': self.t,
                'real_timestamp': real_timestamp,
                'asset': 'asset2',
                'type': 'BUY',
                'price': pb2,
                'volume': self.min_unit,
                'market_price': m2,
                'inv1_after': self.inv1,
                'inv2_after': self.inv2,
                'cash': self.cash
            })
        
        if sell2_condition:
            self.trades_log.append({
                'timestamp': self.t,
                'real_timestamp': real_timestamp,
                'asset': 'asset2',
                'type': 'SELL',
                'price': pa2,
                'volume': self.min_unit,
                'market_price': m2,
                'inv1_after': self.inv1,
                'inv2_after': self.inv2,
                'cash': self.cash
            })
        
        # Compute PnL
        prevv = (self.cash + 
                self.inv1 * (self.mid1[self.t-1] if self.t > 0 else m1) +
                self.inv2 * (self.mid2[self.t-1] if self.t > 0 else m2))
        currv = self.cash + self.inv1 * m1 + self.inv2 * m2
        dpnl = currv - prevv
        
        # Reward includes:
        # 1. damped PnL
        # 2. trade PnL
        # 3. Penalty for position imbalance (for pair it's important to maintain balance)
        # 4. Bonus for trading based on spread (cointegration)
        damp = dpnl - max(0.0, self.eta * dpnl)
        
        # Penalty for imbalance: if inv1 and inv2 differ significantly, it's bad for pair
        # For cointegrated pair usually inv1 ≈ -inv2 (or inv1 ≈ beta * inv2)
        position_imbalance = abs(self.inv1 + self.beta * self.inv2)  # ideally should be 0
        
        # Bonus for trading based on spread deviation from mean
        spread_deviation = abs(current_spread - np.mean(self.spread[:self.t+1])) if self.t > 0 else 0
        
        r = (damp + trade_pnl - 
             self.zeta * (self.inv1**2 + self.inv2**2) -
             0.01 * position_imbalance +  # penalty for imbalance
             0.001 * spread_deviation)  # bonus for trading on spread
        
        self.t += 1
        self.posabs += (abs(self.inv1) + abs(self.inv2)) / 2
        
        done = self.t >= min(self.episode_len, len(self.mid1) - 1)
        
        if done and (self.inv1 != 0 or self.inv2 != 0):
            # Close positions at current prices
            px1 = self.mid1[self.t-1]
            px2 = self.mid2[self.t-1]
            
            # Apply time-based discounting to liquidation if enabled
            if self.pnl_time_discount:
                # Calculate average discount for asset1
                if len(self.long_positions1) > 0 or len(self.short_positions1) > 0:
                    total_volume1 = 0.0
                    total_weighted_discount1 = 0.0
                    for time_opened, pos_volume in self.long_positions1:
                        hold_time = self.t - time_opened
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        total_weighted_discount1 += discount_factor * pos_volume
                        total_volume1 += pos_volume
                    for time_opened, pos_volume in self.short_positions1:
                        hold_time = self.t - time_opened
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        total_weighted_discount1 += discount_factor * pos_volume
                        total_volume1 += pos_volume
                    
                    # Calculate average discount for asset2
                    total_volume2 = 0.0
                    total_weighted_discount2 = 0.0
                    for time_opened, pos_volume in self.long_positions2:
                        hold_time = self.t - time_opened
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        total_weighted_discount2 += discount_factor * pos_volume
                        total_volume2 += pos_volume
                    for time_opened, pos_volume in self.short_positions2:
                        hold_time = self.t - time_opened
                        if hold_time > 0:
                            if self.pnl_discount_type == "exponential":
                                discount_factor = np.exp(-self.pnl_discount_rate * hold_time)
                            else:  # linear
                                discount_factor = max(0.0, 1.0 - (hold_time / self.pnl_max_hold_time) * self.pnl_discount_rate)
                        else:
                            discount_factor = 1.0
                        total_weighted_discount2 += discount_factor * pos_volume
                        total_volume2 += pos_volume
                    
                    # Note: discount is applied in reward, not in cash
                    # Cash reflects actual liquidation value
                    self.cash += -self.inv1 * px1 - self.inv2 * px2
                else:
                    self.cash += -self.inv1 * px1 - self.inv2 * px2
            else:
                self.cash += -self.inv1 * px1 - self.inv2 * px2
            
            self.gvol += abs(self.inv1) + abs(self.inv2)
            self.inv1 = 0
            self.inv2 = 0
            # Clear position tracking
            self.long_positions1 = []
            self.short_positions1 = []
            self.long_positions2 = []
            self.short_positions2 = []
        
        info = dict(
            pnl=self.cash + self.inv1 * (self.mid1[self.t-1] if self.t > 0 else m1) + 
                 self.inv2 * (self.mid2[self.t-1] if self.t > 0 else m2),
            n_trades_step=n_trades_step,
            n_buys1=self.n_buys1,
            n_sells1=self.n_sells1,
            n_buys2=self.n_buys2,
            n_sells2=self.n_sells2
        )
        
        return dict(
            t=self.t,
            mid1=self.mid1[self.t-1] if self.t > 0 else m1,
            mid2=self.mid2[self.t-1] if self.t > 0 else m2,
            spread=self.spread[self.t-1] if self.t > 0 else current_spread,
            inv1=self.inv1,
            inv2=self.inv2
        ), r, done, info
    
    def episode_metrics(self):
        k = max(1, self.t)
        return dict(
            avg_spread=self.avg_spread / k,
            mean_abs_pos=self.posabs / k,
            gross_vol=self.gvol,
            final_value=(self.cash + 
                        self.inv1 * self.mid1[self.t-1] + 
                        self.inv2 * self.mid2[self.t-1]),
            n_buys1=self.n_buys1,
            n_sells1=self.n_sells1,
            n_buys2=self.n_buys2,
            n_sells2=self.n_sells2,
            trades_log=self.trades_log
        )


