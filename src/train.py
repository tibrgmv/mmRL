import os, numpy as np, torch, hydra
from omegaconf import DictConfig
from utils.seed import set_seed
from utils.logger import Logger
from utils.metrics import nd_pnl, pnlmap, profit_ratio
from data.parser_csv import parse_split
from utils.dyn_features import stack_dynamic
from utils.normalization import fit_znorm
from data.dataset import make_loader
from env.mm_env import MMEnv
from model.attn_lob import AttnLOB
from agent.ppo import PPO

def attach_dyn(days, cfg):
    for d in days:
        d["dyn"] = stack_dynamic(d["mid"], d["trade_dir"], d["trade_size"], d["askv"], d["bidv"],
                                 cfg.data.features.rv_windows, cfg.data.features.rsi_windows,
                                 cfg.data.features.ofi_windows, cfg.data.features.osi_windows)

@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.train.seed)
    logger = Logger(cfg.logging)
    train_days = parse_split(cfg.data, "train")
    val_days   = parse_split(cfg.data, "val")
    if cfg.data.features.use_dynamic:
        attach_dyn(train_days, cfg); attach_dyn(val_days, cfg)
    # фитим нормализацию только на train
    X_samp = []
    for d in train_days:
        L = cfg.data.levels; T = cfg.data.window_T
        n = len(d["mid"])
        if n>T+1:
            sl = slice(0,T)
            lob = np.concatenate([d["askp"][sl,:L], d["askv"][sl,:L], d["bidp"][sl,:L], d["bidv"][sl,:L]], axis=1)
            lobp = np.diff(np.log(np.clip(lob[:,:L]+1e-9,1e-9,None)), axis=0, prepend=lob[:1,:L])
            lobv = np.clip(lob[:,L:], -1e9, 1e9)
            X_samp.append(np.concatenate([lobp, lobv], 1))
    m,s = fit_znorm(np.concatenate(X_samp,0)) if X_samp else (None,None)

    train_loader = make_loader(train_days, cfg.data.levels, cfg.data.window_T, cfg.data.batch_size, cfg.data.num_workers, (m,s))
    val_loader   = make_loader(val_days,   cfg.data.levels, cfg.data.window_T, cfg.data.batch_size, cfg.data.num_workers, (m,s))

    dyn_dim = 0 if (len(train_days)==0 or train_days[0].get("dyn") is None) else train_days[0]["dyn"].shape[1]
    model = AttnLOB(cfg.data.window_T, 2*cfg.data.levels+2*cfg.data.levels, cfg.model.hid, cfg.model.attn_heads, cfg.model.attn_dim, cfg.model.dropout, True, dyn_dim).to(cfg.train.device)
    agent = PPO(model, cfg.agent)
    env = MMEnv(cfg.env)

    step=0
    for upd in range(cfg.train.max_updates):
        for lob, agent_state, dyn in train_loader:
            lob, agent_state = lob.to(cfg.train.device), agent_state.to(cfg.train.device)
            dyn = None if dyn.numel()==0 else dyn.to(cfg.train.device)
            with torch.no_grad():
                a, _, _ = agent.act(dict(lob_seq=lob, agent_state=agent_state, dyn=dyn))
            acts = a.clamp(0,1).cpu().numpy()
            d = np.random.choice(train_days)
            n = len(d["mid"])
            t0 = np.random.randint(0, n - cfg.env.episode_len_events - 2)
            sl = slice(t0, t0+cfg.env.episode_len_events+1)
            env.reset(d["mid"][sl], d["bidp"][sl,0], d["askp"][sl,0])
            rews=[]
            for t in range(cfg.env.episode_len_events):
                _, r, done, _ = env.step(acts[min(t, len(acts)-1)])
                rews.append(r)
                if done: break
            em = env.episode_metrics()
            logger.log_metrics(dict(pnl=em["final_value"], nd_pnl=nd_pnl(em["final_value"], em["avg_spread"]), pnlmap=pnlmap(em["final_value"], em["mean_abs_pos"]), pr=profit_ratio(em["final_value"], em["gross_vol"])), step=step); step+=1
            break


if __name__ == "__main__": 
    main()