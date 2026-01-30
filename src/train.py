import os, numpy as np, torch, hydra
from omegaconf import DictConfig
from utils.seed import set_seed
from utils.logger import Logger
from utils.metrics import nd_pnl, pnlmap, profit_ratio
from data.parser_csv import parse_split
from utils.dyn_features import stack_dynamic
from utils.normalization import fit_znorm, apply_znorm, maxnorm
from data.dataset import make_loader
from env.mm_env import MMEnv
from model.attn_lob import AttnLOB
from agent.ppo import PPO

DEBUG_SIMPLE_POLICY = False  # Установлено False для реального обучения модели 

def attach_dyn(days, cfg):
    for d in days:
        d["dyn"] = stack_dynamic(d["mid"], d["trade_dir"], d["trade_size"], d["askv"], d["bidv"],
                                 cfg.data.features.rv_windows, cfg.data.features.rsi_windows,
                                 cfg.data.features.ofi_windows, cfg.data.features.osi_windows)
        
def build_lob_window(day, idx, levels, T, norm_stats, device):
    n = len(day["mid"])

    start = idx - T + 1
    if start < 0:
        start = 0
    end = start + T
    if end > n:
        end = n
        start = end - T
    sl = slice(start, end)

    lob = np.concatenate(
        [
            day["askp"][sl, :levels],
            day["askv"][sl, :levels],
            day["bidp"][sl, :levels],
            day["bidv"][sl, :levels],
        ],
        axis=1,
    )

    lobp = np.diff(
        np.log(np.clip(lob[:, :levels] + 1e-9, 1e-9, None)),
        axis=0,
        prepend=lob[:1, :levels],
    )
    lobv = maxnorm(lob[:, levels:], None, 1e-6)
    X = np.concatenate([lobp, lobv], axis=1)

    if norm_stats is not None:
        m, s = norm_stats
        X = apply_znorm(X, m, s)

    lob_seq = torch.from_numpy(X.astype(np.float32)).unsqueeze(0).to(device)

    dyn_vec = None
    if day.get("dyn") is not None:
        dyn_arr = day["dyn"][idx]              # как dyn[i+T-1] в Dataset
        dyn_vec = torch.from_numpy(dyn_arr.astype(np.float32)).unsqueeze(0).to(device)

    return lob_seq, dyn_vec

def build_agent_state(inv, t, cfg, device):
    episode_len = cfg.env.episode_len_events
    time_left = (episode_len - t) / episode_len
    agent_state = torch.tensor([[inv, time_left]], dtype=torch.float32, device=device)
    return agent_state


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.train.seed)
    logger = Logger(cfg.logging, max_updates=cfg.train.max_updates)
    train_days = parse_split(cfg.data, "train")
    val_days   = parse_split(cfg.data, "val")
    if cfg.data.features.use_dynamic:
        attach_dyn(train_days, cfg)
        attach_dyn(val_days, cfg)

    print(f"Train days: {len(train_days)}, Val days: {len(val_days)} ================ ")
    if DEBUG_SIMPLE_POLICY:
        print("⚠️DEBUG_SIMPLE_POLICY = True - модель НЕ обучается, используется фиксированная политика!")
    else:
        print("✅ Режим обучения активен")

    # фитим нормализацию только на train
    X_samp = []
    for d in train_days:
        L = cfg.data.levels
        T = cfg.data.window_T

        n = len(d["mid"])
        if n>T+1:
            sl   = slice(0,T)
            lob  = np.concatenate([d["askp"][sl,:L], d["askv"][sl,:L], d["bidp"][sl,:L], d["bidv"][sl,:L]], axis=1)
            lobp = np.diff(np.log(np.clip(lob[:,:L]+1e-9,1e-9,None)), axis=0, prepend=lob[:1,:L])
            lobv = np.clip(lob[:,L:], -1e9, 1e9)
            X_samp.append(np.concatenate([lobp, lobv], 1))
    m,s = fit_znorm(np.concatenate(X_samp,0)) if X_samp else (None,None)
    # print(m, s, "===========MS")

    train_loader = make_loader(train_days, cfg.data.levels, cfg.data.window_T, cfg.data.batch_size, cfg.data.num_workers, (m,s))
    val_loader   = make_loader(val_days,   cfg.data.levels, cfg.data.window_T, cfg.data.batch_size, cfg.data.num_workers, (m,s))

    dyn_dim = 0 if (len(train_days)==0 or train_days[0].get("dyn") is None) else train_days[0]["dyn"].shape[1]
    model = AttnLOB(cfg.data.window_T, 2*cfg.data.levels+2*cfg.data.levels, cfg.model.hid, cfg.model.attn_heads, cfg.model.attn_dim, cfg.model.dropout, True, dyn_dim).to(cfg.train.device)
    agent = PPO(model, cfg.agent)
    env = MMEnv(cfg.env)

    device = cfg.train.device
    step = 0
    cumulative_pnl = 0.0  # Накопленный PNL для графика cumulative PNL
    norm_stats = (m, s)
    levels = cfg.data.levels
    T = cfg.data.window_T
    dyn_dim = 0 if (len(train_days)==0 or train_days[0].get("dyn") is None) else train_days[0]["dyn"].shape[1]

    for upd in range(cfg.train.max_updates):
        d = np.random.choice(train_days)
        n = len(d["mid"])
        max_start = n - cfg.env.episode_len_events - 2
        if max_start <= T:
            continue

        t0 = np.random.randint(T, max_start)
        sl_env = slice(t0, t0 + cfg.env.episode_len_events + 1)
        
        # Передаем таймстампы в окружение, если они есть
        timestamps = d.get("timestamps")
        timestamps_slice = timestamps[sl_env] if timestamps is not None else None

        state = env.reset(d["mid"][sl_env], d["bidp"][sl_env, 0], d["askp"][sl_env, 0], timestamps=timestamps_slice)
        inv_cur = float(state["inv"])
        total_trades_ep = 0

        lob_buf = []
        agent_buf = []
        dyn_buf = []
        act_buf = []
        rew_buf = []
        val_buf = []
        done_buf = []
        inv_buf = []

        open("mm_debug.txt", "w").close()


        for t in range(cfg.env.episode_len_events):
            idx_global = t0 + t
            lob_seq, dyn_vec = build_lob_window(d, idx_global, levels, T, norm_stats, device)
            agent_state = build_agent_state(inv_cur, t, cfg, device)

            if DEBUG_SIMPLE_POLICY: # Простейшая ручная политика:
                a = torch.tensor([[0.2, 0.2]], dtype=torch.float32, device=device)
                v = torch.zeros((1, 1), dtype=torch.float32, device=device)

            else:
                with torch.no_grad():
                    a, _, v = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec))

            act_np = a.squeeze(0).cpu().numpy()
            state, r, done, info = env.step(act_np)

            n_trades_step = info.get("n_trades_step", 0)
            n_buys_step = info.get("n_buys_step", 0)
            n_sells_step = info.get("n_sells_step", 0)
            total_trades_ep += n_trades_step

            inv_cur = float(state["inv"])     
            inv_buf.append(inv_cur)

            lob_buf.append(lob_seq.squeeze(0))          # [T, F]
            agent_buf.append(agent_state.squeeze(0))    # [2]

            if dyn_vec is None:
                if dyn_dim > 0:
                    dyn_buf.append(torch.zeros(dyn_dim, device=device))
                else:
                    dyn_buf.append(torch.zeros(0, device=device))
            else:
                dyn_buf.append(dyn_vec.squeeze(0))       # [dyn_dim]

            act_buf.append(a.squeeze(0))                # [2]
            rew_buf.append(torch.tensor(r, dtype=torch.float32, device=device))
            val_buf.append(v.squeeze(0))                # scalar
            done_buf.append(done)

            if done:
                break

        if len(rew_buf) == 0:
            continue

        lob_tensor = torch.stack(lob_buf, dim=0)        # [N, T, F]
        agent_tensor = torch.stack(agent_buf, dim=0)    # [N, 2]
        dyn_tensor = torch.stack(dyn_buf, dim=0)        # [N, dyn_dim or 0]
        act_tensor = torch.stack(act_buf, dim=0)        # [N, 2]
        rew_tensor = torch.stack(rew_buf, dim=0)        # [N]
        val_tensor = torch.stack(val_buf, dim=0)        # [N]
        done_tensor = torch.tensor(done_buf, dtype=torch.bool, device=device)

        if done_tensor[-1]:
            next_v = torch.tensor(0.0, device=device)
        else:
            next_v = val_tensor[-1]

        adv_tensor, ret_tensor = agent.compute_gae(rew_tensor, val_tensor, done_tensor, next_v)

        batch = {
            "lob": lob_tensor,
            "agent": agent_tensor,
            "dyn": dyn_tensor,
            "act": act_tensor,
            "adv": adv_tensor,
            "ret": ret_tensor,
        }

        inv_tensor = torch.tensor(inv_buf, device=device)
        inv_mean = inv_tensor.mean().item()
        inv_std = inv_tensor.std().item() if len(inv_tensor) > 1 else 0.0
        inv_last = inv_tensor[-1].item()
        inv_abs_mean = inv_tensor.abs().mean().item()


        # ==== logs
        with torch.no_grad():
            acts = act_tensor.detach().cpu()
            a1 = acts[:, 0]
            a2 = acts[:, 1]

            # print(acts)

            logger.log_metrics(
                {
                    "a1_mean": a1.mean().item(),
                    "a1_std": a1.std().item(),
                    "a1_min": a1.min().item(),
                    "a1_max": a1.max().item(),
                    "a2_mean": a2.mean().item(),
                    "a2_std": a2.std().item(),
                    "a2_min": a2.min().item(),
                    "a2_max": a2.max().item(),
                },
                step=step,
            )

            # Добавляем дополнительную информацию об инвентаре для диагностики
            inv_max = inv_tensor.abs().max().item()
            inv_nonzero_steps = (inv_tensor.abs() > 0.1).sum().item()  # шаги с ненулевым инвентарем
            
            logger.log_metrics(
                {
                    "inv_mean": inv_mean,
                    "inv_abs_mean": inv_abs_mean,
                    "inv_std": inv_std,
                    "inv_last": inv_last,
                    "inv_max": inv_max,  # максимальная абсолютная позиция
                    "inv_nonzero_pct": inv_nonzero_steps / len(inv_buf) if len(inv_buf) > 0 else 0.0,  # % шагов с ненулевым инвентарем
                    "trades": total_trades_ep,
                },
                step=step,
            )

        if not DEBUG_SIMPLE_POLICY:
            agent.update(batch, cfg.agent.epochs, cfg.agent.minibatch_size)

        em = env.episode_metrics()
        n_trades = em["gross_vol"] / env.min_unit
        n_buys = em.get("n_buys", 0)
        n_sells = em.get("n_sells", 0)
        trades_log = em.get("trades_log", [])
        
        # Сохраняем логи сделок в файл с красивым форматированием
        if trades_log:
            log_filename = f"trades_log_step_{step}.csv"
            log_path = os.path.join("outputs", log_filename)
            os.makedirs("outputs", exist_ok=True)
            
            with open(log_path, "w") as f:
                # Заголовок CSV с комментариями для читаемости
                f.write("# ==========================================\n")
                f.write("# Trading Log - Training Step {}\n".format(step))
                f.write("# ==========================================\n")
                f.write("# Columns:\n")
                f.write("#   step: Step number in episode\n")
                f.write("#   timestamp: Real timestamp from data\n")
                f.write("#   type: BUY or SELL\n")
                f.write("#   price: Execution price\n")
                f.write("#   volume: Trade volume (units)\n")
                f.write("#   market_price: Market mid price\n")
                f.write("#   inv_after: Inventory after trade\n")
                f.write("#   cash: Total cash after all trades in step\n")
                f.write("#   cash_change: Cash change from this trade\n")
                f.write("# ==========================================\n")
                f.write("\n")
                f.write("step,timestamp,type,price,volume,market_price,inv_after,cash,cash_change\n")
                
                # Записываем все сделки с группировкой по шагам
                prev_step = None
                for trade in trades_log:
                    current_step = trade['timestamp']
                    
                    # Добавляем пустую строку между разными шагами для читаемости
                    if prev_step is not None and current_step != prev_step:
                        f.write("\n")
                    
                    real_ts = trade.get('real_timestamp', '')
                    # Если таймстамп есть, используем его, иначе пустая строка
                    ts_str = f'"{real_ts}"' if real_ts else ''
                    cash_change = trade.get('cash_change', 0.0)
                    
                    # Форматируем числа для лучшей читаемости
                    f.write(f"{current_step},{ts_str},{trade['type']},{trade['price']:.4f},"
                           f"{trade['volume']:.0f},{trade['market_price']:.4f},"
                           f"{trade['inv_after']:.2f},{trade['cash']:.4f},{cash_change:.4f}\n")
                    
                    prev_step = current_step
        
        # Добавляем avg_spread в логи для отладки
        avg_spread_val = em["avg_spread"]
        nd_pnl_val = nd_pnl(em["final_value"], avg_spread_val)
        
        # PNL/MAP: прибыль на единицу средней абсолютной позиции (в рублях)
        # Это метрика эффективности использования капитала
        # Если позиция очень маленькая или 0, метрика не информативна
        # В таком случае используем альтернативу: PNL на единицу объема торговли
        if len(inv_buf) > 0:
            mid_prices_ep = d["mid"][t0:t0+len(inv_buf)]
            mean_price_ep = mid_prices_ep.mean()
            mean_abs_pos_units = em["mean_abs_pos"]
            mean_abs_pos_rubles = mean_abs_pos_units * mean_price_ep
            
            # Используем стандартную метрику только если позиция достаточно большая
            # Минимум 10% от минимальной единицы торговли (min_unit)
            min_pos_threshold = env.min_unit * mean_price_ep * 0.1
            
            if mean_abs_pos_rubles > min_pos_threshold:
                pnlmap_val = pnlmap(em["final_value"], mean_abs_pos_rubles)
            else:
                # Альтернатива: PNL на единицу объема торговли
                # Это более стабильная метрика для маркет-мейкеров с малыми позициями
                gross_vol_rubles = em["gross_vol"] * mean_price_ep
                if gross_vol_rubles > 0:
                    # Это фактически profit_ratio, но оставляем для совместимости
                    pnlmap_val = profit_ratio(em["final_value"], gross_vol_rubles)
                else:
                    pnlmap_val = 0.0
        else:
            pnlmap_val = 0.0

        # Обновляем cumulative PNL (накопленный PNL от начала обучения)
        cumulative_pnl += em["final_value"]
        
        logger.log_metrics(
            dict(
                pnl=em["final_value"],  # PNL за текущий эпизод
                cumulative_pnl=cumulative_pnl,  # Накопленный PNL от начала обучения
                nd_pnl=nd_pnl_val,
                pnlmap=pnlmap_val,
                pr=profit_ratio(em["final_value"], em["gross_vol"]),
                trades = n_trades,
                n_buys = n_buys,  # количество покупок
                n_sells = n_sells,  # количество продаж
                avg_spread=avg_spread_val,  # Добавляем для отладки
            ),
            step=step,
        )
        step += 1
    
    logger.close()


if __name__ == "__main__": 
    main()