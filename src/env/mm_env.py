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
        # Минимальный шаг цены (tick size)
        # Если не указан в конфиге, используем 0.01 по умолчанию
        self.tick_size = getattr(cfg, "tick_size", 0.01)
    def reset(self, mid, best_bid, best_ask, timestamps=None):
        self.mid  = np.asarray(mid)
        self.bb   = np.asarray(best_bid)
        self.ba   = np.asarray(best_ask)
        self.timestamps = timestamps  # реальные таймстампы из данных
        self.t    = 0
        self.inv  = 0
        self.cash = 0.0
        self.avg_spread = 0.0
        self.gvol = 0.0
        self.posabs = 0.0
        self.n_buys = 0  # счетчик покупок
        self.n_sells = 0  # счетчик продаж
        self.trades_log = []  # список для логирования сделок
        return dict(t=self.t, mid=self.mid[self.t], inv=self.inv)
    def step(self, a):
        a1=float(np.clip(a[0],0,1))
        a2=float(np.clip(a[1],0,1))

        m  = self.mid[self.t]
        # max_bias и max_spread интерпретируются как доли от цены
        # Например, 0.001 = 0.1% от цены, 0.01 = 1% от цены
        bias = a1 * self.max_bias * m
        sp = a2 * self.max_spread * m
        
        pr = m - np.sign(self.inv) * bias
        pa = pr+sp/2
        pb = pr-sp/2
        
        # Округляем цены до кратных tick_size
        # Используем round для округления до ближайшего кратного tick_size
        pa = round(pa / self.tick_size) * self.tick_size
        pb = round(pb / self.tick_size) * self.tick_size
        
        # КРИТИЧНО: Проверяем, что после округления spread не стал нулевым или отрицательным
        # Если spread меньше tick_size, то после округления pa и pb могут совпасть
        # В этом случае не имеет смысла торговать - нет прибыли
        actual_spread = pa - pb
        min_spread = self.tick_size  # Минимальный спред должен быть хотя бы 1 tick
        
        # Если спред слишком маленький или нулевой, увеличиваем до минимума
        # Это предотвращает торговлю по одной цене без прибыли
        if actual_spread < min_spread:
            # Пересчитываем с минимальным спредом
            pr_rounded = round(pr / self.tick_size) * self.tick_size
            pa = pr_rounded + min_spread / 2
            pb = pr_rounded - min_spread / 2
            # Округляем еще раз после корректировки
            pa = round(pa / self.tick_size) * self.tick_size
            pb = round(pb / self.tick_size) * self.tick_size
            # Гарантируем, что спред хотя бы tick_size
            if pa <= pb:
                pa = pb + min_spread
            # Пересчитываем actual_spread после исправления
            actual_spread = pa - pb

        self.avg_spread += sp

        trade_pnl = 0.0
        n_trades_step = 0
        n_buys_step = 0
        n_sells_step = 0
        
        # Сохраняем начальное состояние для логирования
        cash_before = self.cash
        inv_before = self.inv

        # print(
        #     f"t={self.t}, inv_before={self.inv}, "
        #     f"pb={pb:.2f}, bb={self.bb[self.t]:.2f}, "
        #     f"pa={pa:.2f}, ba={self.ba[self.t]:.2f}"
        # )


        # Логика маркет-мейкера: проверяем условия покупки и продажи
        # ВАЖНО: В реальной торговле по одному таймстампу не может быть одновременно покупка и продажа
        # Если оба условия выполняются, выбираем приоритет или делаем последовательно
        
        # ВАЖНО: Не торгуем, если спред меньше tick_size - нет смысла торговать без прибыли
        # КРИТИЧНО: Покупка должна быть по цене не выше mid, иначе мы покупаем дороже рыночной
        # Продажа должна быть по цене не ниже mid, иначе мы продаем дешевле рыночной
        buy_condition = (pb >= self.bb[self.t] and pb <= m and 
                        self.inv < self.max_units * self.min_unit and actual_spread >= min_spread)
        sell_condition = (pa <= self.ba[self.t] and pa >= m and 
                         self.inv > -self.max_units * self.min_unit and actual_spread >= min_spread)
        
        # Если оба условия выполняются, выбираем приоритет:
        # 1. Если инвентарь положительный - приоритет продаже (закрыть позицию)
        # 2. Если инвентарь отрицательный - приоритет покупке (закрыть позицию)
        # 3. Если инвентарь нулевой - выбираем по более выгодному спреду
        
        if buy_condition and sell_condition:
            # Оба условия выполнены - выбираем приоритет
            if self.inv > 0:
                # Приоритет продаже - закрываем длинную позицию
                sell_condition = True
                buy_condition = False
            elif self.inv < 0:
                # Приоритет покупке - закрываем короткую позицию
                buy_condition = True
                sell_condition = False
            else:
                # Инвентарь = 0, выбираем по более выгодному спреду
                buy_spread_advantage = pb - self.bb[self.t]  # насколько выгодно купить
                sell_spread_advantage = self.ba[self.t] - pa  # насколько выгодно продать
                if sell_spread_advantage >= buy_spread_advantage:
                    # Продажа более выгодна
                    sell_condition = True
                    buy_condition = False
                else:
                    # Покупка более выгодна
                    buy_condition = True
                    sell_condition = False
        
        if buy_condition:
            # Покупка: наша bid цена лучше или равна рыночной
            volume = self.min_unit
            self.inv  += volume
            self.cash -= volume * pb 
            self.gvol += volume
            trade_pnl += volume * (m-pb)
            n_trades_step += 1
            n_buys_step += 1
            self.n_buys += 1

        if sell_condition:
            # Продажа: наша ask цена лучше или равна рыночной
            volume    = self.min_unit
            self.inv  -= volume
            self.cash += volume * pa
            self.gvol += volume
            trade_pnl += -volume *(m-pa)
            n_trades_step += 1
            n_sells_step += 1
            self.n_sells += 1
        
        # Логируем сделки после всех операций в шаге
        # Это показывает итоговое состояние после всех сделок
        real_timestamp = self.timestamps[self.t] if self.timestamps is not None and self.t < len(self.timestamps) else None
        
        if n_buys_step > 0:
            # Логируем покупку с итоговым cash после всех сделок в шаге
            self.trades_log.append({
                'timestamp': self.t,
                'real_timestamp': real_timestamp,
                'type': 'BUY',
                'price': pb,
                'volume': self.min_unit,
                'market_price': m,
                'inv_after': self.inv,
                'cash': self.cash,  # итоговый cash после всех сделок
                'cash_change': -self.min_unit * pb  # изменение cash от этой покупки
            })

        if n_sells_step > 0:
            # Логируем продажу с итоговым cash после всех сделок в шаге
            self.trades_log.append({
                'timestamp': self.t,
                'real_timestamp': real_timestamp,
                'type': 'SELL',
                'price': pa,
                'volume': self.min_unit,
                'market_price': m,
                'inv_after': self.inv,
                'cash': self.cash,  # итоговый cash после всех сделок
                'cash_change': self.min_unit * pa  # изменение cash от этой продажи
            })

        # print(f"  trades_step={n_trades_step}, inv_after={self.inv}")
        with open("mm_debug.txt", "a") as f:
            f.write(
                f"t={self.t} "
                f"a1={a1:.3f} a2={a2:.3f} "
                f"pb={pb:.2f} bb={self.bb[self.t]:.2f} "
                f"pa={pa:.2f} ba={self.ba[self.t]:.2f} "
                f"inv_after={self.inv} "
                f"trades_step={n_trades_step}\n"
            )
        # <<<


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

        info = dict(pnl=self.cash+self.inv*(self.mid[self.t-1] if self.t>0 else m),
                    n_trades_step = n_trades_step,
                    n_buys_step = n_buys_step,
                    n_sells_step = n_sells_step)
        return dict(t=self.t, mid=self.mid[self.t-1], inv=self.inv), r, done, info
    def episode_metrics(self):
        k=max(1,self.t)
        return dict(avg_spread=self.avg_spread/k, mean_abs_pos=self.posabs/k, gross_vol=self.gvol, 
                   final_value=self.cash+self.inv*self.mid[self.t-1],
                   n_buys=self.n_buys, n_sells=self.n_sells,
                   trades_log=self.trades_log)
