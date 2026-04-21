import time
import numpy as np
from utils.validation import validate_env_step
from utils.dashboard_stream import make_dashboard_writer

class MMEnv:
    def __init__(self, cfg):
        # parameters for market making environment ----------------------------
        # Fill volume is expressed in data volume units (for HYDR setup: lots).
        self.min_unit = cfg.min_trade_unit
        self.max_units = cfg.max_inventory_units
        self.latency = int(max(0, getattr(cfg, "latency_events", 0)))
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
        self.max_tob_volume = getattr(cfg, "max_tob_volume", None)           # optional cap for best-level market volumes
        self.reward_mode = getattr(cfg, "reward_mode", "full")
        self.reward_penalty_scale = float(getattr(cfg, "reward_penalty_scale", 1.0))
        self.dashboard_writer = make_dashboard_writer(cfg)
        self.dashboard_episode_id = 0
        self.dashboard_stream_idx = 0

    def reset(self, mid, best_bid, best_ask, trade_price=None, best_bid_vol=None, best_ask_vol=None):
        self.mid  = np.asarray(mid)
        self.bb   = np.asarray(best_bid)
        self.ba   = np.asarray(best_ask)
        self.tp   = np.asarray(trade_price) if trade_price is not None else None
        # best-level volumes are used to cap realistic fill size
        self.bbv  = np.asarray(best_bid_vol) if best_bid_vol is not None else np.full_like(self.bb, np.inf, dtype=np.float32)
        self.bav  = np.asarray(best_ask_vol) if best_ask_vol is not None else np.full_like(self.ba, np.inf, dtype=np.float32)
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
        self.fill_requested_volume = 0.0
        self.fill_executed_volume = 0.0
        self.fill_attempts = 0
        self.partial_fills = 0
        self.liquidity_limited_fills = 0

        # exchange-side quote state (changes only after latency passes)
        self.exchange_bid = None
        self.exchange_ask = None
        self.exchange_quote_bid = False
        self.exchange_quote_ask = False
        self.quote_request_queue = []  # items: {apply_t, quote_bid, quote_ask, bid, ask}

        self.dashboard_episode_id += 1
        self._write_dashboard_reset_event()
        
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

    def _set_exchange_quote_state(self, quote_bid, quote_ask, bid_px, ask_px):
        """Apply quote state on exchange book."""
        self.exchange_quote_bid = bool(quote_bid and bid_px is not None)
        self.exchange_quote_ask = bool(quote_ask and ask_px is not None)
        self.exchange_bid = float(bid_px) if self.exchange_quote_bid else None
        self.exchange_ask = float(ask_px) if self.exchange_quote_ask else None

    def _enqueue_quote_request(self, quote_bid, quote_ask, bid_px, ask_px):
        """Schedule add/move/cancel request to be applied at t + latency."""
        apply_t = self.t + self.latency
        self.quote_request_queue.append(
            dict(
                apply_t=apply_t,
                quote_bid=bool(quote_bid),
                quote_ask=bool(quote_ask),
                bid=float(bid_px) if bid_px is not None else None,
                ask=float(ask_px) if ask_px is not None else None,
            )
        )
        return apply_t

    def _apply_due_quote_requests(self):
        """Apply all requests whose apply_t <= current t; last one wins."""
        last_applied = None
        pending = []
        for req in self.quote_request_queue:
            if req["apply_t"] <= self.t:
                self._set_exchange_quote_state(req["quote_bid"], req["quote_ask"], req["bid"], req["ask"])
                last_applied = req
            else:
                pending.append(req)
        self.quote_request_queue = pending
        return last_applied

    def step(self, a):
        a1 = float(np.clip(a[0], 0, 1))
        a2 = float(np.clip(a[1], 0, 1))

        # basic data validation for current step -----------------------------
        validate_env_step(self.mid, self.bb, self.ba, self.t)

        # 1) build agent quotes at time t
        m = float(self.mid[self.t])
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

        request_apply_t = self._enqueue_quote_request(quote_bid, quote_ask, pb, pa)
        applied_request = self._apply_due_quote_requests()

        active_quote_bid = self.exchange_quote_bid
        active_quote_ask = self.exchange_quote_ask
        active_pb = self.exchange_bid
        active_pa = self.exchange_ask

        self.avg_spread += sp

        # 2) passive execution at time t against exchange-side active orders
        executed_trades = []        # (side, price, volume) 
        trade_pnl = 0.0
        transaction_cost = 0.0
        n_trades_step = 0
        step_requested_volume = 0.0
        step_executed_volume = 0.0

        inv_before = self.inv

        bb_t = float(self.bb[self.t])
        ba_t = float(self.ba[self.t])
        bbv_t = float(self.bbv[self.t]) if self.t < len(self.bbv) else 0.0
        bav_t = float(self.bav[self.t]) if self.t < len(self.bav) else 0.0
        if not np.isfinite(bbv_t) or bbv_t < 0:
            bbv_t = 0.0
        if not np.isfinite(bav_t) or bav_t < 0:
            bav_t = 0.0
        if self.max_tob_volume is not None:
            tob_cap = float(self.max_tob_volume)
            if np.isfinite(tob_cap) and tob_cap > 0:
                bbv_t = min(bbv_t, tob_cap)
                bav_t = min(bav_t, tob_cap)

        tp_t = None
        if self.tp is not None and self.t < len(self.tp):
            tp_val = float(self.tp[self.t])
            if np.isfinite(tp_val) and tp_val > 0:
                tp_t = tp_val

        max_inv_units = self.max_units * self.min_unit

        def _crossed_for_buy(px):
            crossed = (ba_t <= px)
            if tp_t is not None:
                crossed = crossed or (tp_t <= px)
            return crossed

        def _crossed_for_sell(px):
            crossed = (bb_t >= px)
            if tp_t is not None:
                crossed = crossed or (tp_t >= px)
            return crossed

        buy_condition = (
            active_quote_bid
            and (active_pb is not None)
            and (self.inv < max_inv_units)
            and (bav_t > 0)
            and _crossed_for_buy(float(active_pb))
        )
        sell_condition = (
            active_quote_ask
            and (active_pa is not None)
            and (self.inv > -max_inv_units)
            and (bbv_t > 0)
            and _crossed_for_sell(float(active_pa))
        )

        # if both sides cross in one tick - prioritize reducing inventory
        if buy_condition and sell_condition:
            if inv_before > 0:
                sell_condition = True
                buy_condition = False
            elif inv_before < 0:
                buy_condition = True
                sell_condition = False
            else:
                pb_f = float(active_pb)
                pa_f = float(active_pa)
                buy_strength = max(0.0, pb_f - ba_t)
                sell_strength = max(0.0, bb_t - pa_f)
                if sell_strength >= buy_strength:
                    sell_condition = True
                    buy_condition = False
                else:
                    buy_condition = True
                    sell_condition = False

        # execute fills at agent quote price (not at market price)
        if buy_condition:
            pb_fill = float(active_pb)
            inventory_headroom = max(0.0, max_inv_units - self.inv)
            requested_volume = min(float(self.min_unit), inventory_headroom)
            self.fill_attempts += 1
            self.fill_requested_volume += requested_volume
            step_requested_volume += requested_volume
            volume = min(requested_volume, float(bav_t))
            if volume <= 0:
                buy_condition = False
            else:
                self.fill_executed_volume += volume
                step_executed_volume += volume
                if volume < requested_volume:
                    self.partial_fills += 1
                    self.liquidity_limited_fills += 1
        
        if buy_condition:
            self.inv += volume
            entry_money = -volume * pb_fill
            self.cash += entry_money
            self.gvol += volume
            transaction_cost += pb_fill * volume * (self.fees_bps * 1e-4)
            executed_trades.append(("buy", pb_fill, volume))

            if inv_before < 0:
                closed_volume = min(volume, abs(inv_before))
                remaining_volume = volume - closed_volume

                total_risk_adj_pnl = 0.0
                while closed_volume > 0 and len(self.short_positions) > 0:
                    time_opened, pos_volume, entry_px = self.short_positions.pop(0)
                    close_vol = min(closed_volume, pos_volume)

                    entry_money_short = close_vol * entry_px
                    total_risk_adj_pnl += self._risk_adj_close_at(
                        self.t, pb_fill, time_opened, entry_px, 1.0, -close_vol, entry_money_short
                    )

                    closed_volume -= close_vol
                    if pos_volume > close_vol:
                        self.short_positions.insert(0, (time_opened, pos_volume - close_vol, entry_px))

                trade_pnl += total_risk_adj_pnl
                new_long_volume = remaining_volume
            else:
                new_long_volume = volume

            if new_long_volume > 0:
                self.long_positions.append((self.t, new_long_volume, pb_fill))

            self.filled_periods += 1
            n_trades_step += 1

        if sell_condition:
            pa_fill = float(active_pa)
            inventory_headroom = max(0.0, max_inv_units + self.inv)
            requested_volume = min(float(self.min_unit), inventory_headroom)
            self.fill_attempts += 1
            self.fill_requested_volume += requested_volume
            step_requested_volume += requested_volume
            volume = min(requested_volume, float(bbv_t))
            if volume <= 0:
                sell_condition = False
            else:
                self.fill_executed_volume += volume
                step_executed_volume += volume
                if volume < requested_volume:
                    self.partial_fills += 1
                    self.liquidity_limited_fills += 1
        
        if sell_condition:
            self.inv -= volume
            entry_money = volume * pa_fill
            self.cash += entry_money
            self.gvol += volume
            transaction_cost += pa_fill * volume * (self.fees_bps * 1e-4)
            executed_trades.append(("sell", pa_fill, volume))

            if inv_before > 0:
                closed_volume = min(volume, inv_before)
                remaining_volume = volume - closed_volume

                total_risk_adj_pnl = 0.0
                while closed_volume > 0 and len(self.long_positions) > 0:
                    time_opened, pos_volume, entry_px = self.long_positions.pop(0)
                    close_vol = min(closed_volume, pos_volume)

                    entry_money_long = -close_vol * entry_px
                    total_risk_adj_pnl += self._risk_adj_close_at(
                        self.t, pa_fill, time_opened, entry_px, 1.0, close_vol, entry_money_long
                    )

                    closed_volume -= close_vol
                    if pos_volume > close_vol:
                        self.long_positions.insert(0, (time_opened, pos_volume - close_vol, entry_px))

                trade_pnl += total_risk_adj_pnl
                new_short_volume = remaining_volume
            else:
                new_short_volume = volume

            if new_short_volume > 0:
                self.short_positions.append((self.t, new_short_volume, pa_fill))

            self.filled_periods += 1
            n_trades_step += 1

        price_scale = max(m, 1.0)
        
        self.total_periods += 1
        if abs(self.inv) > 0:
            self.active_periods += 1
        
        trade_pnl_normalized = trade_pnl / price_scale
        transaction_cost_normalized = transaction_cost / price_scale
        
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
        pnl_score = trade_pnl_normalized + unrealized_pnl_change - transaction_cost_normalized

        if self.reward_mode == "pnl_only":
            normalized_score = pnl_score
        else:
            scaled_penalty = self.reward_penalty_scale * (exposure_penalty + idle_penalty)
            base_score = pnl_score - scaled_penalty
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
                    agent_bid=active_pb,
                    agent_ask=active_pa,
                    market_bid=market_bid,
                    market_ask=market_ask,
                    quote_bid=active_quote_bid,
                    quote_ask=active_quote_ask,
                    requested_bid=pb,
                    requested_ask=pa,
                    requested_quote_bid=quote_bid,
                    requested_quote_ask=quote_ask,
                    request_apply_t=request_apply_t,
                    request_applied_now=applied_request is not None,
                    executed_trades=executed_trades,
                    step_requested_volume=step_requested_volume,
                    step_executed_volume=step_executed_volume,
                    step_fill_ratio=(step_executed_volume / max(step_requested_volume, 1e-8) if step_requested_volume > 0 else 0.0),
                    fill_requested_volume=self.fill_requested_volume,
                    fill_executed_volume=self.fill_executed_volume,
                    reward_mode=self.reward_mode,
                    pnl_score=pnl_score,
                    transaction_cost=transaction_cost_normalized,
                    exposure_penalty=exposure_penalty,
                    idle_penalty=idle_penalty)  
        self._write_dashboard_step_event(r, info)
        return dict(t=self.t, mid=current_price, inv=self.inv), r, done, info

    def episode_metrics(self):
        k = max(1, self.t)
        
        final_price = self.mid[self.t - 1] if self.t > 0 else self.mid[0]
        final_portfolio_value = self.cash + self.inv * final_price

        # raw PnL (for logging/metrics)
        pnl = (final_portfolio_value - self.initial_portfolio_value) / max(self.initial_price, 1.0)

        # clipped PnL 
        pnl_clipped = np.clip(pnl, -self.min_unit * 10, self.min_unit * 10)
        fill_ratio = self.fill_executed_volume / max(self.fill_requested_volume, 1e-8)
        partial_fill_rate = self.partial_fills / max(1, self.fill_attempts)
        liquidity_limited_rate = self.liquidity_limited_fills / max(1, self.fill_attempts)
        
        return dict(
            avg_spread=self.avg_spread/k,
            mean_abs_pos=self.posabs/k,
            gross_vol=self.gvol,
            final_value=final_portfolio_value,
            pnl=pnl,
            pnl_clipped=pnl_clipped,
            fill_ratio=fill_ratio,
            partial_fill_rate=partial_fill_rate,
            liquidity_limited_rate=liquidity_limited_rate,
        )

    def _write_dashboard_reset_event(self):
        if self.dashboard_writer is None:
            return
        if len(self.mid) == 0:
            return

        self.dashboard_writer.write(
            {
                "type": "episode_start",
                "ts": float(time.time()),
                "episode_id": int(self.dashboard_episode_id),
                "step": int(self.t),
                "mid": float(self.mid[self.t]),
                "inventory": float(self.inv),
                "cash": float(self.cash),
                "initial_price": float(self.initial_price),
            },
            force_flush=True,
        )

    def _write_dashboard_step_event(self, reward, info):
        if self.dashboard_writer is None:
            return

        def _to_float_or_none(value):
            if value is None:
                return None
            try:
                if np.isfinite(float(value)):
                    return float(value)
            except (TypeError, ValueError):
                return None
            return None

        executed = []
        for side, price, volume in info.get("executed_trades", []):
            executed.append(
                {
                    "side": str(side),
                    "price": float(price),
                    "volume": float(volume),
                }
            )

        self.dashboard_writer.write(
            {
                "type": "step",
                "ts": float(time.time()),
                "stream_idx": int(self.dashboard_stream_idx),
                "episode_id": int(self.dashboard_episode_id),
                "step": int(self.t),
                "reward": float(reward),
                "inventory": float(self.inv),
                "pnl": float(info.get("pnl", 0.0)),
                "mid_price": float(info.get("mid_price", np.nan)),
                "market_bid": float(info.get("market_bid", np.nan)),
                "market_ask": float(info.get("market_ask", np.nan)),
                "agent_bid": _to_float_or_none(info.get("agent_bid")),
                "agent_ask": _to_float_or_none(info.get("agent_ask")),
                "quote_bid": bool(info.get("quote_bid", False)),
                "quote_ask": bool(info.get("quote_ask", False)),
                "requested_bid": _to_float_or_none(info.get("requested_bid")),
                "requested_ask": _to_float_or_none(info.get("requested_ask")),
                "n_trades_step": int(info.get("n_trades_step", 0)),
                "step_requested_volume": float(info.get("step_requested_volume", 0.0)),
                "step_executed_volume": float(info.get("step_executed_volume", 0.0)),
                "step_fill_ratio": float(info.get("step_fill_ratio", 0.0)),
                "executed_trades": executed,
                "exposure_penalty": float(info.get("exposure_penalty", 0.0)),
                "idle_penalty": float(info.get("idle_penalty", 0.0)),
                "pnl_score": float(info.get("pnl_score", 0.0)),
                "transaction_cost": float(info.get("transaction_cost", 0.0)),
            }
        )
        self.dashboard_stream_idx += 1

    def __del__(self):
        if self.dashboard_writer is not None:
            self.dashboard_writer.close()
