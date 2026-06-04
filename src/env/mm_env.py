import math
import time
import numpy as np
from utils.validation import validate_env_step
from utils.dashboard_stream import make_dashboard_writer
from utils.dashboard_codec import encode_episode_start_event, encode_step_event


class MMEnv:
    """
    Market-making environment.

    Execution model (passive maker, latency-aware):
    - Action submitted at tick t becomes ACTIVE on the exchange at tick t + latency_events.
    - Once active, the quote is matched against the market state at the NEXT ticks
      (not the same tick on which it was submitted).
    - Three fill modes per side, in order of precedence:
        1. ACTIVE (VWAP cross): if agent's price crosses the volume-weighted average
           of the first 'vwap_levels' levels on the opposite side, fill at VWAP for
           min(min_unit, sum of those levels' volumes).
        2. PASSIVE (best-level cross): if best opposite quote crosses agent's quote,
           fill at agent's quote price, volume capped by best-level volume.
        3. PASSIVE (trade-price cross): if a recorded trade at this tick crossed
           agent's quote, fill at agent's price, volume capped by trade_size.

    Reward = realized_pnl + unrealized_pnl_weight * unrealized_change - fees 

    """

    def __init__(self, cfg):
        # action / quote constraints --------------------------------------
        self.min_unit = cfg.min_trade_unit
        self.max_units = cfg.max_inventory_units
        self.latency = int(max(0, getattr(cfg, "latency_events", 0)))
        self.episode_len = cfg.episode_len_events
        self.fees_bps = cfg.fees_bps
        self.eta = cfg.eta
        self.zeta = cfg.zeta
        self.max_bias = cfg.max_bias
        self.max_spread = cfg.max_spread
        self.tick_size = getattr(cfg, "tick_size", 0.01)
        self.min_spread_ticks = int(getattr(cfg, "min_spread_ticks", 2))
        self.min_spread_bps = float(getattr(cfg, "min_spread_bps", 1.0))
        self.no_quote_threshold = float(getattr(cfg, "no_quote_threshold", 0.1))

        # reward shaping --------------------------------------------------
        self.reward_mode = getattr(cfg, "reward_mode", "full")
        self.reward_penalty_scale = float(getattr(cfg, "reward_penalty_scale", 1.0))
        self.unrealized_pnl_weight = float(getattr(cfg, "unrealized_pnl_weight", 0.1))
        self.quote_bonus = float(getattr(cfg, "quote_bonus", 0.0))
        self.fill_bonus = float(getattr(cfg, "fill_bonus", 0.0))

        # inventory / idle penalties --------------------------------------
        self.lambda_inventory = getattr(cfg, "lambda_inventory", 0.1)
        self.lambda_idle = getattr(cfg, "lambda_idle", 0.25)
        self.grace_per = getattr(cfg, "grace_per", 0.1)
        self.gamma_inv = getattr(cfg, "gamma_inv", 1.5)

        # deep quote options ----------------------------------------------
        self.allow_deep_quotes = getattr(cfg, "allow_deep_quotes", True)
        self.allow_no_quote = getattr(cfg, "allow_no_quote", True)
        self.deep_spread_min = getattr(cfg, "deep_spread_min", 0.003)
        self.deep_spread_max = getattr(cfg, "deep_spread_max", 0.01)
        self.max_tob_volume = getattr(cfg, "max_tob_volume", None)

        # active VWAP execution -------------------------------------------
        self.vwap_levels = int(getattr(cfg, "vwap_levels", 5))
        self.allow_active_vwap = bool(getattr(cfg, "allow_active_vwap", True))

        # legacy risk-adjusted PnL (off by default) ------------------------
        self.use_risk_adjustment = bool(getattr(cfg, "use_risk_adjustment", False))
        self.pnl_time_discount = getattr(cfg, "pnl_time_discount", False)
        self.pnl_discount_type = getattr(cfg, "pnl_discount_type", "exponential")
        self.pnl_discount_rate = getattr(cfg, "pnl_discount_rate", 0.001)
        self.pnl_max_hold_time = getattr(cfg, "pnl_max_hold_time", 100)
        self.risk_time1 = getattr(cfg, "risk_time1", 60.0)
        self.risk_time2 = getattr(cfg, "risk_time2", 900.0)
        self.risk_curve_prof = getattr(cfg, "risk_curve_prof", 2.5)
        self.risk_curve_loss = getattr(cfg, "risk_curve_loss", 0.75)

        # realtime dashboard -----------------------------------------------
        self.dashboard_writer = make_dashboard_writer(cfg)
        self.dashboard_episode_id = 0
        self.dashboard_stream_idx = 0
        self.dashboard_cumulative_pnl_offset = 0.0
        self.dashboard_last_episode_pnl = 0.0
        self.dashboard_has_episode = False

    # ----------------------------------------------------------------- reset
    def reset(
        self,
        mid,
        best_bid,
        best_ask,
        trade_price=None,
        best_bid_vol=None,
        best_ask_vol=None,
        data_ts=None,
        ask_prices=None,
        ask_volumes=None,
        bid_prices=None,
        bid_volumes=None,
        trade_size=None,
    ):
        if self.dashboard_has_episode:
            self.dashboard_cumulative_pnl_offset += float(self.dashboard_last_episode_pnl)
            self.dashboard_last_episode_pnl = 0.0
        else:
            self.dashboard_has_episode = True

        self.mid = np.asarray(mid, dtype=np.float64)
        self.bb = np.asarray(best_bid, dtype=np.float64)
        self.ba = np.asarray(best_ask, dtype=np.float64)
        self.tp = np.asarray(trade_price, dtype=np.float64) if trade_price is not None else None

        self.bbv = np.asarray(best_bid_vol, dtype=np.float64) if best_bid_vol is not None else np.full_like(self.bb, np.inf)
        self.bav = np.asarray(best_ask_vol, dtype=np.float64) if best_ask_vol is not None else np.full_like(self.ba, np.inf)

        # multi-level ladders (optional, enable VWAP active strategy)
        self.ask_prices = np.asarray(ask_prices, dtype=np.float64) if ask_prices is not None else None
        self.ask_volumes = np.asarray(ask_volumes, dtype=np.float64) if ask_volumes is not None else None
        self.bid_prices = np.asarray(bid_prices, dtype=np.float64) if bid_prices is not None else None
        self.bid_volumes = np.asarray(bid_volumes, dtype=np.float64) if bid_volumes is not None else None
        self.trade_sizes = np.asarray(trade_size, dtype=np.float64) if trade_size is not None else None

        self.data_ts = np.asarray(data_ts, dtype=np.float64) if data_ts is not None else None

        self.t = 0
        self.inv = 0.0
        self.cash = 0.0
        self.avg_spread = 0.0
        self.gvol = 0.0
        self.posabs = 0.0
        self.initial_portfolio_value = 0.0
        self.initial_price = float(self.mid[0]) if len(self.mid) > 0 else 1.0

        self.long_positions = []   # list of [time_opened, volume, entry_price]
        self.short_positions = []  # list of [time_opened, volume, entry_price]

        self.total_periods = 0
        self.active_periods = 0
        self.filled_periods = 0

        self.prev_unrealized_pnl = 0.0
        self.prev_portfolio_value = 0.0
        self.fill_requested_volume = 0.0
        self.fill_executed_volume = 0.0
        self.fill_attempts = 0
        self.partial_fills = 0
        self.liquidity_limited_fills = 0


        self.quote_obs_count = 0          
        self.quote_cross_count = 0        
        self.quote_touch_count = 0        
        self.quote_bid_dist_sum = 0.0     
        self.quote_ask_dist_sum = 0.0     

        # exchange-side quote state 
        self.exchange_bid = None
        self.exchange_ask = None
        self.exchange_quote_bid = False
        self.exchange_quote_ask = False
        self.quote_request_queue = []

        self.dashboard_episode_id += 1
        self._write_dashboard_reset_event()

        return dict(t=self.t, mid=self.mid[self.t], inv=self.inv)

    # --------------------------------------------------------- quote queue
    def _set_exchange_quote_state(self, quote_bid, quote_ask, bid_px, ask_px):
        self.exchange_quote_bid = bool(quote_bid and bid_px is not None)
        self.exchange_quote_ask = bool(quote_ask and ask_px is not None)
        self.exchange_bid = float(bid_px) if self.exchange_quote_bid else None
        self.exchange_ask = float(ask_px) if self.exchange_quote_ask else None

    def _enqueue_quote_request(self, quote_bid, quote_ask, bid_px, ask_px):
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

    # ------------------------------------------------ legacy risk-adj close
    def _risk_adj_close_at(self, u_ts, u_px, entry_ts, entry_px, tick_price, size, entry_money):
        dt = max(0.0, float(u_ts - entry_ts))
        r = float(np.clip((dt - self.risk_time1) / max(self.risk_time2, 1e-8), 0.0, 1.0))
        raw = float(u_px) * tick_price * float(size) + entry_money
        if raw < 0.0:
            w = float(np.exp(+self.risk_curve_loss * r))
        elif raw > 0.0:
            w = float(np.exp(-self.risk_curve_prof * r))
        else:
            w = 1.0
        return raw * w

    def _calculate_discount_factor(self, hold_time):
        if hold_time <= 0:
            return 1.0
        if self.pnl_discount_type == "exponential":
            return float(np.exp(-self.pnl_discount_rate * hold_time))
        return max(0.0, 1.0 - (hold_time / max(self.pnl_max_hold_time, 1)) * self.pnl_discount_rate)

    # ------------------------------------------------ market-data helpers
    def _vwap_crossed(self, prices, volumes, agent_px, side):
        """
        Walk the ladder up to vwap_levels and accumulate the levels actually
        crossed by 'agent_px'.  Returns (vwap_price, total_volume, n_crossed)
        across the crossed levels only.

        side='buy': crossed if level price <= agent_px (ascending asks).
        side='sell': crossed if level price >= agent_px (descending bids).
        """
        if prices is None or volumes is None or agent_px is None:
            return None, 0.0, 0
        n = min(self.vwap_levels, len(prices), len(volumes))
        if n <= 0:
            return None, 0.0, 0
        notional = 0.0
        total_vol = 0.0
        n_crossed = 0
        ap = float(agent_px)
        for i in range(n):
            px = float(prices[i])
            vv = float(volumes[i])
            if not (np.isfinite(px) and np.isfinite(vv) and px > 0 and vv > 0):
                continue
            crosses = (px <= ap) if side == "buy" else (px >= ap)
            if not crosses:
                break
            notional += px * vv
            total_vol += vv
            n_crossed += 1
        if total_vol <= 0 or n_crossed == 0:
            return None, 0.0, 0
        return float(notional / total_vol), float(total_vol), n_crossed

    @staticmethod
    def _safe_volume(value, cap=None):
        if not np.isfinite(value) or value < 0:
            return 0.0
        v = float(value)
        if cap is not None and np.isfinite(cap) and cap > 0:
            v = min(v, float(cap))
        return v

    # ---------------------------------------------------- FIFO position ops
    def _close_short_fifo(self, vol_to_close, fill_price):
        """Close shorts at fill_price (we are buying). Returns realized PnL."""
        realized = 0.0
        while vol_to_close > 0 and self.short_positions:
            time_opened, pos_volume, entry_px = self.short_positions[0]
            close_vol = min(vol_to_close, pos_volume)
            if self.use_risk_adjustment:
                entry_money = close_vol * entry_px
                realized += self._risk_adj_close_at(self.t, fill_price, time_opened, entry_px, 1.0, -close_vol, entry_money)
            else:
                realized += (entry_px - fill_price) * close_vol
            vol_to_close -= close_vol
            if pos_volume > close_vol:
                self.short_positions[0] = (time_opened, pos_volume - close_vol, entry_px)
            else:
                self.short_positions.pop(0)
        return realized

    def _close_long_fifo(self, vol_to_close, fill_price):
        """Close longs at fill_price (we are selling). Returns realized PnL."""
        realized = 0.0
        while vol_to_close > 0 and self.long_positions:
            time_opened, pos_volume, entry_px = self.long_positions[0]
            close_vol = min(vol_to_close, pos_volume)
            if self.use_risk_adjustment:
                entry_money = -close_vol * entry_px
                realized += self._risk_adj_close_at(self.t, fill_price, time_opened, entry_px, 1.0, close_vol, entry_money)
            else:
                realized += (fill_price - entry_px) * close_vol
            vol_to_close -= close_vol
            if pos_volume > close_vol:
                self.long_positions[0] = (time_opened, pos_volume - close_vol, entry_px)
            else:
                self.long_positions.pop(0)
        return realized

    # ---------------------------------------------------- unrealized P&L
    def _compute_unrealized(self, mid_now):
        if self.use_risk_adjustment:
            total = 0.0
            for time_opened, pos_volume, entry_px in self.long_positions:
                entry_money = -pos_volume * entry_px
                total += self._risk_adj_close_at(self.t, mid_now, time_opened, entry_px, 1.0, pos_volume, entry_money)
            for time_opened, pos_volume, entry_px in self.short_positions:
                entry_money = pos_volume * entry_px
                total += self._risk_adj_close_at(self.t, mid_now, time_opened, entry_px, 1.0, -pos_volume, entry_money)
            return total
        total = 0.0
        for _, pos_volume, entry_px in self.long_positions:
            total += (mid_now - entry_px) * pos_volume
        for _, pos_volume, entry_px in self.short_positions:
            total += (entry_px - mid_now) * pos_volume
        return total

    # ------------------------------------------------------ quote building
    def _build_quote(self, a1, a2, m):
        # min spread floor: max of (N ticks, M bps of mid). Configurable so we
        # can force the agent off the BBO where fees+adverse selection eat the
        # whole captured spread.
        min_spread_absolute = self.min_spread_ticks * self.tick_size
        min_spread_relative = m * (self.min_spread_bps * 1e-4)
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

        sp = max(desired_spread, min_spread) if desired_spread > 0 else min_spread

        #сap inventory skew (a1) to half the spread so quotes never cross; positive inv shifts pr down (sell), negative up (buy).
        raw_bias = a1 * self.max_bias * m
        bias = min(raw_bias, max(sp / 2 - self.tick_size, 0.0))
        pr = m - np.sign(self.inv) * bias

        quote_bid = True
        quote_ask = True
        if self.allow_no_quote and a2 < self.no_quote_threshold:
            # a2 below threshold = "be cautious / sit in cash"
            # Flat: drop both sides; with inventory, keep only the closing side
            if self.inv > 0:
                quote_bid = False
            elif self.inv < 0:
                quote_ask = False
            else:
                quote_bid = False
                quote_ask = False

        if quote_bid and quote_ask and sp > 0:
            pa = pr + sp / 2
            pb = pr - sp / 2
        elif quote_bid and not quote_ask:
            pb = pr - (sp / 2 if sp > 0 else min_spread / 2)
            pa = None
        elif quote_ask and not quote_bid:
            pa = pr + (sp / 2 if sp > 0 else min_spread / 2)
            pb = None
        else:
            pa, pb = None, None

        # Round to tick grid spread: ask is rounded UP, bid is rounded DOWN
        if pa is not None:
            pa = math.ceil(pa / self.tick_size) * self.tick_size
        if pb is not None:
            pb = math.floor(pb / self.tick_size) * self.tick_size

        #last check for min spread
        if pa is not None and pb is not None and quote_bid and quote_ask:
            if pa - pb < min_spread:
                half_ticks = max(int(math.ceil(min_spread / (2 * self.tick_size))), 1)
                half = half_ticks * self.tick_size
                pr_rounded = round(pr / self.tick_size) * self.tick_size
                pa = pr_rounded + half
                pb = pr_rounded - half
                if pa - pb < min_spread:
                    needed = max(min_spread, self.tick_size)
                    pa = pb + math.ceil(needed / self.tick_size) * self.tick_size

        return pb, pa, quote_bid, quote_ask, sp

    # ------------------------------------------------------------- step
    def step(self, a):
        a1 = float(np.clip(a[0], 0, 1))
        a2 = float(np.clip(a[1], 0, 1))

        validate_env_step(self.mid, self.bb, self.ba, self.t)

        # 1) build agent quotes at time t -------------------------------------
        m = float(self.mid[self.t])
        pb, pa, quote_bid, quote_ask, sp = self._build_quote(a1, a2, m)

        request_apply_t = self._enqueue_quote_request(quote_bid, quote_ask, pb, pa)
        applied_request = self._apply_due_quote_requests()

        active_quote_bid = self.exchange_quote_bid
        active_quote_ask = self.exchange_quote_ask
        active_pb = self.exchange_bid
        active_pa = self.exchange_ask

        self.avg_spread += sp

        # update quote-placement diagnostics based on the CURRENTLY ACTIVE
        # quote vs the touch this tick (after latency has applied)
        if active_quote_bid and active_quote_ask and active_pb is not None and active_pa is not None:
            self.quote_obs_count += 1
            bb_now = float(self.bb[self.t])
            ba_now = float(self.ba[self.t])
            crosses = (active_pb >= ba_now) or (active_pa <= bb_now)
            if crosses:
                self.quote_cross_count += 1
            elif active_pb >= bb_now or active_pa <= ba_now:
                # at-or-inside touch (would be best-of-book or join the BBO)
                self.quote_touch_count += 1
            self.quote_bid_dist_sum += max(bb_now - float(active_pb), 0.0)
            self.quote_ask_dist_sum += max(float(active_pa) - ba_now, 0.0)

        # 2) match active quotes against market at tick t ---------------------
        bb_t = float(self.bb[self.t])
        ba_t = float(self.ba[self.t])
        bbv_t = self._safe_volume(
            self.bid_volumes[self.t, 0] if self.bid_volumes is not None else self.bbv[self.t],
            cap=self.max_tob_volume,
        )
        bav_t = self._safe_volume(
            self.ask_volumes[self.t, 0] if self.ask_volumes is not None else self.bav[self.t],
            cap=self.max_tob_volume,
        )

        tp_t = None
        if self.tp is not None and self.t < len(self.tp):
            tp_val = float(self.tp[self.t])
            if np.isfinite(tp_val) and tp_val > 0:
                tp_t = tp_val
        ts_t = 0.0
        if self.trade_sizes is not None and self.t < len(self.trade_sizes):
            ts_val = float(self.trade_sizes[self.t])
            if np.isfinite(ts_val) and ts_val > 0:
                ts_t = ts_val

        max_inv_units = self.max_units * self.min_unit
        inv_before = self.inv

        # decide fill (price, volume, kind) for each side
        buy_fill = self._decide_buy(active_quote_bid, active_pb, ba_t, bav_t, tp_t, ts_t, max_inv_units)
        sell_fill = self._decide_sell(active_quote_ask, active_pa, bb_t, bbv_t, tp_t, ts_t, max_inv_units)

        if buy_fill is not None and sell_fill is not None:
            if inv_before > 0:
                buy_fill = None
            elif inv_before < 0:
                sell_fill = None
            else:
                # pick the side with stronger crossing strength
                buy_strength = max(0.0, float(active_pb) - ba_t) if active_pb is not None else 0.0
                sell_strength = max(0.0, bb_t - float(active_pa)) if active_pa is not None else 0.0
                if sell_strength >= buy_strength:
                    buy_fill = None
                else:
                    sell_fill = None

        trade_pnl = 0.0
        transaction_cost = 0.0
        n_trades_step = 0
        step_requested_volume = 0.0
        step_executed_volume = 0.0
        executed_trades = []

        if buy_fill is not None:
            trade_pnl += self._execute_buy(*buy_fill, executed_trades=executed_trades)
            step_requested_volume += buy_fill[3]
            step_executed_volume += buy_fill[1]
            transaction_cost += buy_fill[0] * buy_fill[1] * (self.fees_bps * 1e-4)
            n_trades_step += 1

        if sell_fill is not None:
            trade_pnl += self._execute_sell(*sell_fill, executed_trades=executed_trades)
            step_requested_volume += sell_fill[3]
            step_executed_volume += sell_fill[1]
            transaction_cost += sell_fill[0] * sell_fill[1] * (self.fees_bps * 1e-4)
            n_trades_step += 1

        self.cash -= transaction_cost

        self.total_periods += 1
        if abs(self.inv) > 0:
            self.active_periods += 1

        # 3) PnL components ---------------------------------------------------
        price_scale = max(self.initial_price, 1.0)
        realized_norm = trade_pnl / price_scale
        transaction_cost_normalized = transaction_cost / price_scale

        curr_unrealized = self._compute_unrealized(m)
        unrealized_change = (curr_unrealized - self.prev_unrealized_pnl) / price_scale
        self.prev_unrealized_pnl = curr_unrealized

        # 4) penalties --------------------------------------------------------
        exposure = abs(self.inv) / max_inv_units if max_inv_units > 0 else 0.0
        exposure = float(np.clip(exposure, 0.0, 1.0))
        expo_pen = 0.0
        if exposure > self.grace_per:
            z = (exposure - self.grace_per) / max(1.0 - self.grace_per, 1e-8)
            if z > 0.0:
                expo_pen = float(np.power(z, self.gamma_inv))
        exposure_penalty = self.lambda_inventory * expo_pen

        if self.active_periods > 0:
            idle_ratio = max(0.0, (self.active_periods - self.filled_periods) / max(1, self.active_periods))
        else:
            idle_ratio = 0.0
        idle_penalty = self.lambda_idle * idle_ratio

        # 5) advance time + episode termination -------------------------------
        self.t += 1
        self.posabs += abs(self.inv)
        done = self.t >= min(self.episode_len, len(self.mid) - 1)

        liquidation_penalty_value = 0.0
        if done and self.inv != 0:
            px = self.mid[self.t - 1] if self.t > 0 else m
            px_scale = max(px, 1.0)

            if self.use_risk_adjustment:
                pre_unrealized = self._compute_unrealized(px)

            if self.inv > 0:
                liq_pnl = self._close_long_fifo(abs(self.inv), float(px))
            else:
                liq_pnl = self._close_short_fifo(abs(self.inv), float(px))
            trade_pnl += liq_pnl
            realized_norm += liq_pnl / price_scale

            extra_cost = abs(self.inv) * float(px) * (self.fees_bps * 1e-4)
            transaction_cost += extra_cost
            transaction_cost_normalized += extra_cost / price_scale

            if self.use_risk_adjustment:
                liquidation_penalty_value = (pre_unrealized - liq_pnl) / px_scale

            self.cash += self.inv * float(px) - extra_cost
            self.gvol += abs(self.inv)
            self.inv = 0.0
            self.long_positions = []
            self.short_positions = []
            self.prev_unrealized_pnl = 0.0

        # 6) reward ----------------------------------------------------------
        quote_bonus_value = 0.0
        if self.quote_bonus > 0.0:
            if active_quote_bid:
                quote_bonus_value += self.quote_bonus
            if active_quote_ask:
                quote_bonus_value += self.quote_bonus
        fill_bonus_value = self.fill_bonus * float(n_trades_step) if self.fill_bonus > 0.0 else 0.0
        shaping_value = quote_bonus_value + fill_bonus_value

        pnl_score = realized_norm + unrealized_change - transaction_cost_normalized
        pnl_signal = realized_norm + self.unrealized_pnl_weight * unrealized_change - transaction_cost_normalized

        if self.reward_mode == "pnl_only":
            r = pnl_signal + shaping_value - liquidation_penalty_value
        else:
            scaled_penalty = self.reward_penalty_scale * (exposure_penalty + idle_penalty)
            r = pnl_signal + shaping_value - scaled_penalty - liquidation_penalty_value

        # 7) portfolio state + info ------------------------------------------
        current_price = self.mid[self.t - 1] if self.t > 0 else m
        portfolio_value_now = self.cash + self.inv * current_price
        self.prev_portfolio_value = portfolio_value_now

        market_bid = self.bb[self.t - 1] if self.t > 0 else self.bb[0]
        market_ask = self.ba[self.t - 1] if self.t > 0 else self.ba[0]
        info = dict(
            pnl=portfolio_value_now,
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
            idle_penalty=idle_penalty,
        )
        self._write_dashboard_step_event(r, info)
        return dict(t=self.t, mid=current_price, inv=self.inv), r, done, info

    # ------------------------------------------------ fill decision helpers
    def _decide_buy(self, active_quote_bid, active_pb, ba_t, bav_t, tp_t, ts_t, max_inv_units):
        """
        Return (fill_price, volume, kind, requested_volume) or None.

        Three fill modes, in priority order:
          1. ACTIVE VWAP: agent's bid crosses at least 2 ask levels.
             Fill at VWAP of crossed levels (realistic market-taking impact).
          2. PASSIVE BBO: agent's bid crosses only the best ask (1 level).
             Fill at agent's price (maker semantics with latency >= 1).
          3. PASSIVE trade-price cross: fill at agent's price, vol = trade_size.
        """
        if not (active_quote_bid and active_pb is not None and self.inv < max_inv_units):
            return None
        room = max(0.0, max_inv_units - self.inv)
        desired = min(float(self.min_unit), room)
        if desired <= 0:
            return None

        if self.allow_active_vwap and self.ask_prices is not None and self.ask_volumes is not None:
            vwap_px, vwap_vol, n_crossed = self._vwap_crossed(
                self.ask_prices[self.t], self.ask_volumes[self.t], active_pb, side="buy"
            )
            if n_crossed >= 2 and vwap_vol > 0:
                vol = min(desired, vwap_vol)
                if vol > 0:
                    return (float(vwap_px), float(vol), "active", desired)

        if bav_t > 0 and ba_t <= float(active_pb):
            vol = min(desired, bav_t)
            if vol > 0:
                return (float(active_pb), float(vol), "passive_bbo", desired)

        if tp_t is not None and ts_t > 0 and tp_t <= float(active_pb):
            vol = min(desired, ts_t)
            if vol > 0:
                return (float(active_pb), float(vol), "passive_tp", desired)

        return None

    def _decide_sell(self, active_quote_ask, active_pa, bb_t, bbv_t, tp_t, ts_t, max_inv_units):
        if not (active_quote_ask and active_pa is not None and self.inv > -max_inv_units):
            return None
        room = max(0.0, max_inv_units + self.inv)
        desired = min(float(self.min_unit), room)
        if desired <= 0:
            return None

        if self.allow_active_vwap and self.bid_prices is not None and self.bid_volumes is not None:
            vwap_px, vwap_vol, n_crossed = self._vwap_crossed(
                self.bid_prices[self.t], self.bid_volumes[self.t], active_pa, side="sell"
            )
            if n_crossed >= 2 and vwap_vol > 0:
                vol = min(desired, vwap_vol)
                if vol > 0:
                    return (float(vwap_px), float(vol), "active", desired)

        if bbv_t > 0 and bb_t >= float(active_pa):
            vol = min(desired, bbv_t)
            if vol > 0:
                return (float(active_pa), float(vol), "passive_bbo", desired)

        if tp_t is not None and ts_t > 0 and tp_t >= float(active_pa):
            vol = min(desired, ts_t)
            if vol > 0:
                return (float(active_pa), float(vol), "passive_tp", desired)

        return None

    # ------------------------------------------------------ fill execution
    def _execute_buy(self, price, volume, kind, requested_volume, executed_trades):
        self.fill_attempts += 1
        self.fill_requested_volume += requested_volume
        self.fill_executed_volume += volume
        if volume < requested_volume:
            self.partial_fills += 1
            self.liquidity_limited_fills += 1

        inv_before = self.inv
        self.inv += volume
        self.cash -= volume * price
        self.gvol += volume
        self.filled_periods += 1
        executed_trades.append(("buy", float(price), float(volume), str(kind)))

        if inv_before < 0:
            closing = min(volume, abs(inv_before))
            realized = self._close_short_fifo(closing, price)
            remaining = volume - closing
            if remaining > 0:
                self.long_positions.append((self.t, remaining, price))
            return realized
        else:
            self.long_positions.append((self.t, volume, price))
            return 0.0

    def _execute_sell(self, price, volume, kind, requested_volume, executed_trades):
        self.fill_attempts += 1
        self.fill_requested_volume += requested_volume
        self.fill_executed_volume += volume
        if volume < requested_volume:
            self.partial_fills += 1
            self.liquidity_limited_fills += 1

        inv_before = self.inv
        self.inv -= volume
        self.cash += volume * price
        self.gvol += volume
        self.filled_periods += 1
        executed_trades.append(("sell", float(price), float(volume), str(kind)))

        if inv_before > 0:
            closing = min(volume, inv_before)
            realized = self._close_long_fifo(closing, price)
            remaining = volume - closing
            if remaining > 0:
                self.short_positions.append((self.t, remaining, price))
            return realized
        else:
            self.short_positions.append((self.t, volume, price))
            return 0.0

    # ---------------------------------------------------- episode metrics
    def episode_metrics(self):
        k = max(1, self.t)
        final_price = self.mid[self.t - 1] if self.t > 0 else self.mid[0]
        final_portfolio_value = self.cash + self.inv * final_price
        pnl = (final_portfolio_value - self.initial_portfolio_value) / max(self.initial_price, 1.0)
        pnl_clipped = float(np.clip(pnl, -self.min_unit * 10, self.min_unit * 10))
        fill_ratio = self.fill_executed_volume / max(self.fill_requested_volume, 1e-8)
        partial_fill_rate = self.partial_fills / max(1, self.fill_attempts)
        liquidity_limited_rate = self.liquidity_limited_fills / max(1, self.fill_attempts)

        qn = max(1, self.quote_obs_count)
        cross_rate = self.quote_cross_count / qn
        touch_rate = self.quote_touch_count / qn
        
        mean_dist_raw = (self.quote_bid_dist_sum + self.quote_ask_dist_sum) / (2.0 * qn)
        price_scale = max(self.initial_price, 1.0)
        mean_dist_bps = mean_dist_raw / price_scale * 1e4
        avg_spread_raw = self.avg_spread / k
        avg_spread_bps = avg_spread_raw / price_scale * 1e4

        return dict(
            avg_spread=avg_spread_raw,
            avg_spread_bps=avg_spread_bps,
            mean_abs_pos=self.posabs / k,
            gross_vol=self.gvol,
            final_value=final_portfolio_value,
            pnl=pnl,
            pnl_clipped=pnl_clipped,
            fill_ratio=fill_ratio,
            partial_fill_rate=partial_fill_rate,
            liquidity_limited_rate=liquidity_limited_rate,
            quote_cross_rate=cross_rate,
            quote_touch_rate=touch_rate,
            quote_mean_dist_ticks=mean_dist_raw,
            quote_mean_dist_bps=mean_dist_bps,
            quote_obs_count=int(self.quote_obs_count),
        )

    # ---------------------------------------------------- dashboard io
    def _data_ts_at(self, idx):
        if self.data_ts is None or idx is None or idx < 0 or idx >= len(self.data_ts):
            return None
        value = float(self.data_ts[idx])
        return value if np.isfinite(value) else None

    def _write_dashboard_reset_event(self):
        if self.dashboard_writer is None or len(self.mid) == 0:
            return
        market_ts = self._data_ts_at(self.t)
        baseline_cumulative_pnl = float(self.dashboard_cumulative_pnl_offset)
        writer = self.dashboard_writer
        if getattr(writer, "_compact_format", False):
            payload = encode_episode_start_event(
                episode_id=int(self.dashboard_episode_id),
                data_ts=market_ts,
                mid=float(self.mid[self.t]),
                inventory=float(self.inv),
                cumulative_pnl=baseline_cumulative_pnl,
            )
        else:
            payload = {
                "type": "episode_start",
                "ts": float(time.time()),
                "data_ts": market_ts,
                "episode_id": int(self.dashboard_episode_id),
                "step": int(self.t),
                "mid": float(self.mid[self.t]),
                "inventory": float(self.inv),
                "cash": float(self.cash),
                "initial_price": float(self.initial_price),
            }
        writer.write(payload, force_flush=True)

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

        trade_data_ts = self._data_ts_at(self.t - 1)
        executed = []
        for trade in info.get("executed_trades", []):
            side, price, volume = trade[:3]
            kind = trade[3] if len(trade) > 3 else None
            executed.append(
                {
                    "side": str(side),
                    "price": float(price),
                    "volume": float(volume),
                    "data_ts": trade_data_ts,
                    "kind": str(kind) if kind is not None else None,
                }
            )

        # Dashboard PnL = full mark-to-market portfolio (cash + inv * mid).
        # This is intentional: it shows whether the agent is making money overall,
        # including unrealized PnL while holding inventory.
        portfolio_value = float(info.get("pnl", 0.0))
        pnl_value = portfolio_value
        cumulative_pnl_value = float(self.dashboard_cumulative_pnl_offset + pnl_value)
        self.dashboard_last_episode_pnl = pnl_value

        writer = self.dashboard_writer
        if getattr(writer, "_compact_format", False):
            payload = encode_step_event(
                stream_idx=int(self.dashboard_stream_idx),
                episode_id=int(self.dashboard_episode_id),
                data_ts=self._data_ts_at(self.t - 1),
                reward=float(reward),
                inventory=float(self.inv),
                pnl=pnl_value,
                cumulative_pnl=cumulative_pnl_value,
                mid_price=float(info.get("mid_price", np.nan)),
                market_bid=float(info.get("market_bid", np.nan)),
                market_ask=float(info.get("market_ask", np.nan)),
                agent_bid=_to_float_or_none(info.get("agent_bid")),
                agent_ask=_to_float_or_none(info.get("agent_ask")),
                step_requested_volume=float(info.get("step_requested_volume", 0.0)),
                step_executed_volume=float(info.get("step_executed_volume", 0.0)),
                step_fill_ratio=float(info.get("step_fill_ratio", 0.0)),
                n_trades_step=int(info.get("n_trades_step", 0)),
                executed_trades=executed,
            )
        else:
            payload = {
                "type": "step",
                "ts": float(time.time()),
                "data_ts": self._data_ts_at(self.t - 1),
                "stream_idx": int(self.dashboard_stream_idx),
                "episode_id": int(self.dashboard_episode_id),
                "step": int(self.t),
                "reward": float(reward),
                "inventory": float(self.inv),
                "pnl": pnl_value,
                "cumulative_pnl": cumulative_pnl_value,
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
        writer.write(payload)
        self.dashboard_stream_idx += 1

    def __del__(self):
        if getattr(self, "dashboard_writer", None) is not None:
            self.dashboard_writer.close()
