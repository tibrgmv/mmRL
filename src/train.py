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


# def build_agent_state(env, t, cfg, device):
#     inv = float(getattr(env, "inv", 555.0))
#     episode_len = cfg.env.episode_len_events
#     time_left = (episode_len - t) / episode_len
#     agent_state = torch.tensor([[inv, time_left]], dtype=torch.float32, device=device)
#     return agent_state

def build_agent_state(inv, t, cfg, device):
    episode_len = cfg.env.episode_len_events
    time_left = (episode_len - t) / episode_len
    agent_state = torch.tensor([[inv, time_left]], dtype=torch.float32, device=device)
    return agent_state



@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.train.seed)
    logger = Logger(cfg.logging)
    train_days = parse_split(cfg.data, "train")
    val_days   = parse_split(cfg.data, "val")
    if cfg.data.features.use_dynamic:
        attach_dyn(train_days, cfg)
        attach_dyn(val_days, cfg)

    print(f"Train days: {len(train_days)}, Val days: {len(val_days)} ================ ")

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

    # step=0
    # for upd in range(cfg.train.max_updates):
    #     for lob, agent_state, dyn in train_loader:
    #         lob, agent_state = lob.to(cfg.train.device), agent_state.to(cfg.train.device)
    #         dyn = None if dyn.numel()==0 else dyn.to(cfg.train.device)
    #         with torch.no_grad():
    #             a, _, _ = agent.act(dict(lob_seq=lob, agent_state=agent_state, dyn=dyn))
    #         acts = a.clamp(0,1).cpu().numpy()
    #         d = np.random.choice(train_days)
    #         n = len(d["mid"])
    #         t0 = np.random.randint(0, n - cfg.env.episode_len_events - 2)
    #         sl = slice(t0, t0+cfg.env.episode_len_events+1)
    #         env.reset(d["mid"][sl], d["bidp"][sl,0], d["askp"][sl,0])
    #         rews=[]
    #         for t in range(cfg.env.episode_len_events):
    #             _, r, done, _ = env.step(acts[min(t, len(acts)-1)])
    #             rews.append(r)
    #             if done: break
    #         em = env.episode_metrics()
    #         logger.log_metrics(dict(pnl=em["final_value"], nd_pnl=nd_pnl(em["final_value"], em["avg_spread"]), pnlmap=pnlmap(em["final_value"], em["mean_abs_pos"]), pr=profit_ratio(em["final_value"], em["gross_vol"])), step=step); step+=1
    #         break


    device = cfg.train.device
    step = 0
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
        state = env.reset(d["mid"][sl_env], d["bidp"][sl_env, 0], d["askp"][sl_env, 0])
        inv_cur = float(state["inv"])

        lob_buf = []
        agent_buf = []
        dyn_buf = []
        act_buf = []
        rew_buf = []
        val_buf = []
        done_buf = []
        inv_buf = []

        for t in range(cfg.env.episode_len_events):
            idx_global = t0 + t

            lob_seq, dyn_vec = build_lob_window(d, idx_global, levels, T, norm_stats, device)
            agent_state = build_agent_state(env, t, cfg, device)

            with torch.no_grad():
                a, _, v = agent.act(dict(lob_seq=lob_seq, agent_state=agent_state, dyn=dyn_vec))

            act_np = a.squeeze(0).cpu().numpy()
            _, r, done, _ = env.step(act_np)

            lob_buf.append(lob_seq.squeeze(0))          # [T, F]
            agent_buf.append(agent_state.squeeze(0))    # [2]
            inv_buf.append(float(getattr(env, "inv", 0.0)))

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

            print(acts)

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

            logger.log_metrics(
                {
                    "inv_mean": inv_mean,
                    "inv_abs_mean": inv_abs_mean,
                    "inv_std": inv_std,
                    "inv_last": inv_last,
                },
                step=step,
            )


        agent.update(batch, cfg.agent.epochs, cfg.agent.minibatch_size)

        em = env.episode_metrics()
        logger.log_metrics(
            dict(
                pnl=em["final_value"],
                nd_pnl=nd_pnl(em["final_value"], em["avg_spread"]),
                pnlmap=pnlmap(em["final_value"], em["mean_abs_pos"]),
                pr=profit_ratio(em["final_value"], em["gross_vol"]),
            ),
            step=step,
        )
        step += 1


if __name__ == "__main__": 
    main()