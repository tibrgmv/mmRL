"""
Окружение для маркет-мейкинга коинтегрированной пары активов
Торговля парой означает: long один актив, short другой (нейтральная позиция по рынку)
"""
import numpy as np

class PairMMEnv:
    def __init__(self, cfg):
        self.min_unit = cfg.min_trade_unit
        self.max_units = cfg.max_inventory_units  # максимальная позиция по каждому активу
        self.latency = cfg.latency_events
        self.episode_len = cfg.episode_len_events
        self.fees_bps = cfg.fees_bps
        self.eta = cfg.eta
        self.zeta = cfg.zeta
        self.max_bias = cfg.max_bias
        self.max_spread = cfg.max_spread
        self.tick_size = getattr(cfg, "tick_size", 0.01)
        
        # Коэффициент коинтеграции (beta) - можно настроить или вычислить динамически
        self.beta = getattr(cfg, "cointegration_beta", 1.0)
        
    def reset(self, mid1, mid2, best_bid1, best_ask1, best_bid2, best_ask2, 
              spread=None, timestamps=None):
        """
        Инициализация окружения с данными двух активов
        
        Args:
            mid1, mid2: средние цены активов
            best_bid1, best_ask1: лучшие bid/ask первого актива
            best_bid2, best_ask2: лучшие bid/ask второго актива
            spread: исторический спред (опционально, для вычисления beta)
            timestamps: таймстампы
        """
        self.mid1 = np.asarray(mid1)
        self.mid2 = np.asarray(mid2)
        self.bb1 = np.asarray(best_bid1)
        self.ba1 = np.asarray(best_ask1)
        self.bb2 = np.asarray(best_bid2)
        self.ba2 = np.asarray(best_ask2)
        self.timestamps = timestamps
        
        # Вычисляем спред пары
        self.spread = self.mid1 - self.beta * self.mid2
        
        # Если передан исторический спред, можно вычислить beta динамически
        if spread is not None:
            # Простой способ: beta = mean(mid1) / mean(mid2)
            # Более продвинутый: OLS регрессия mid1 ~ beta * mid2
            mean1 = np.mean(self.mid1)
            mean2 = np.mean(self.mid2)
            if mean2 > 0:
                self.beta = mean1 / mean2
        
        self.t = 0
        self.inv1 = 0  # инвентарь первого актива (long = положительный)
        self.inv2 = 0  # инвентарь второго актива (short = отрицательный, или наоборот)
        self.cash = 0.0
        self.avg_spread = 0.0
        self.gvol = 0.0
        self.posabs = 0.0
        self.n_buys1 = 0
        self.n_sells1 = 0
        self.n_buys2 = 0
        self.n_sells2 = 0
        self.trades_log = []
        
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
        Шаг окружения
        
        Args:
            a: действия [a1_bias, a1_spread, a2_bias, a2_spread]
               или [a1_bias, a1_spread] если одинаковые параметры для обоих активов
        
        Returns:
            state, reward, done, info
        """
        # Поддерживаем как 4-мерный, так и 2-мерный вектор действий
        if len(a) == 2:
            # Применяем одинаковые параметры к обоим активам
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
        
        # Вычисляем цены для первого актива
        bias1 = a1_bias * self.max_bias * m1
        sp1 = a1_spread * self.max_spread * m1
        pr1 = m1 - np.sign(self.inv1) * bias1
        pa1 = pr1 + sp1 / 2
        pb1 = pr1 - sp1 / 2
        
        # Вычисляем цены для второго актива
        bias2 = a2_bias * self.max_bias * m2
        sp2 = a2_spread * self.max_spread * m2
        pr2 = m2 - np.sign(self.inv2) * bias2
        pa2 = pr2 + sp2 / 2
        pb2 = pr2 - sp2 / 2
        
        # Округляем до tick_size
        pa1 = round(pa1 / self.tick_size) * self.tick_size
        pb1 = round(pb1 / self.tick_size) * self.tick_size
        pa2 = round(pa2 / self.tick_size) * self.tick_size
        pb2 = round(pb2 / self.tick_size) * self.tick_size
        
        # Проверяем минимальный спред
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
        
        # Торговля первым активом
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
        
        if buy1_condition:
            volume = self.min_unit
            self.inv1 += volume
            self.cash -= volume * pb1
            self.gvol += volume
            trade_pnl += volume * (m1 - pb1)
            n_trades_step += 1
            self.n_buys1 += 1
        
        if sell1_condition:
            volume = self.min_unit
            self.inv1 -= volume
            self.cash += volume * pa1
            self.gvol += volume
            trade_pnl += -volume * (m1 - pa1)
            n_trades_step += 1
            self.n_sells1 += 1
        
        # Торговля вторым активом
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
        
        if buy2_condition:
            volume = self.min_unit
            self.inv2 += volume
            self.cash -= volume * pb2
            self.gvol += volume
            trade_pnl += volume * (m2 - pb2)
            n_trades_step += 1
            self.n_buys2 += 1
        
        if sell2_condition:
            volume = self.min_unit
            self.inv2 -= volume
            self.cash += volume * pa2
            self.gvol += volume
            trade_pnl += -volume * (m2 - pa2)
            n_trades_step += 1
            self.n_sells2 += 1
        
        # Логирование сделок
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
        
        # Вычисляем PnL
        prevv = (self.cash + 
                self.inv1 * (self.mid1[self.t-1] if self.t > 0 else m1) +
                self.inv2 * (self.mid2[self.t-1] if self.t > 0 else m2))
        currv = self.cash + self.inv1 * m1 + self.inv2 * m2
        dpnl = currv - prevv
        
        # Награда включает:
        # 1. damped PnL
        # 2. trade PnL
        # 3. Штраф за дисбаланс позиций (для пары важно поддерживать баланс)
        # 4. Бонус за торговлю на основе спреда (коинтеграция)
        damp = dpnl - max(0.0, self.eta * dpnl)
        
        # Штраф за дисбаланс: если inv1 и inv2 сильно различаются, это плохо для пары
        # Для коинтегрированной пары обычно inv1 ≈ -inv2 (или inv1 ≈ beta * inv2)
        position_imbalance = abs(self.inv1 + self.beta * self.inv2)  # идеально должно быть 0
        
        # Бонус за торговлю на основе отклонения спреда от среднего
        spread_deviation = abs(current_spread - np.mean(self.spread[:self.t+1])) if self.t > 0 else 0
        
        r = (damp + trade_pnl - 
             self.zeta * (self.inv1**2 + self.inv2**2) -
             0.01 * position_imbalance +  # штраф за дисбаланс
             0.001 * spread_deviation)  # бонус за торговлю на спреде
        
        self.t += 1
        self.posabs += (abs(self.inv1) + abs(self.inv2)) / 2
        
        done = self.t >= min(self.episode_len, len(self.mid1) - 1)
        
        if done and (self.inv1 != 0 or self.inv2 != 0):
            # Закрываем позиции по текущим ценам
            px1 = self.mid1[self.t-1]
            px2 = self.mid2[self.t-1]
            self.cash += -self.inv1 * px1 - self.inv2 * px2
            self.gvol += abs(self.inv1) + abs(self.inv2)
            self.inv1 = 0
            self.inv2 = 0
        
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


