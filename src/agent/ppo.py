import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Beta


_BETA_MIN = 1.0 + 1e-3
_BETA_MAX = 1.0 + 200.0
_ACT_EPS = 1e-4


class PPO:
    """
    PPO with Beta(alpha,beta) policy over actions in [0, 1].
    """

    def __init__(self, model, cfg, n_actions=2):
        self.model = model
        self.n_actions = n_actions
        self.gamma = cfg.gamma
        self.lam = cfg.gae_lambda
        self.clip = cfg.clip_ratio
        self.ent_coef = cfg.ent_coef
        self.vf_coef = cfg.vf_coef
        self.lr = cfg.lr
        self.lr_decay = bool(getattr(cfg, "lr_decay", False))
        self.lr_decay_steps = getattr(cfg, "lr_decay_steps", 200)
        self.lr_decay_rate = getattr(cfg, "lr_decay_rate", 0.95)
        self.step_count = 0

        weight_decay = getattr(cfg, "weight_decay", 0.0)
        self.optim = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=weight_decay)

    def _dist(self, raw):
        ab = F.softplus(raw) + 1.0
        ab = torch.clamp(ab, _BETA_MIN, _BETA_MAX)
        alpha = ab[..., 0::2]
        beta = ab[..., 1::2]
        return Beta(alpha, beta)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        raw, v = self.model(**obs)
        if torch.isnan(raw).any() or torch.isinf(raw).any():
            raw = torch.nan_to_num(raw, nan=0.0, posinf=5.0, neginf=-5.0)
        if torch.isnan(v).any() or torch.isinf(v).any():
            v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

        dist = self._dist(raw)
        if deterministic:
            a = dist.mean
        else:
            a = dist.sample()
        a = torch.clamp(a, _ACT_EPS, 1.0 - _ACT_EPS)
        logp = dist.log_prob(a).sum(-1)
        return a, logp, v

    def compute_gae(self, rewards, values, dones, next_v):
        if torch.isnan(rewards).any() or torch.isinf(rewards).any():
            rewards = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
        if torch.isnan(values).any() or torch.isinf(values).any():
            values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if torch.isnan(next_v) or torch.isinf(next_v):
            next_v = torch.nan_to_num(next_v, nan=0.0, posinf=0.0, neginf=0.0)

        T = len(rewards)
        adv = torch.zeros_like(rewards)
        lastgaelam = 0.0
        for t in reversed(range(T)):
            nt = 0.0 if dones[t] else 1.0
            v_next = next_v if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * nt * v_next - values[t]
            lastgaelam = delta + self.gamma * self.lam * nt * lastgaelam
            adv[t] = lastgaelam

        if torch.isnan(adv).any() or torch.isinf(adv).any():
            adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)

        ret = adv + values
        return adv, ret

    def update(self, batch, epochs, mb_size):
        obs = dict(lob_seq=batch["lob"], agent_state=batch["agent"], dyn=batch.get("dyn"))
        for key, value in list(obs.items()):
            if value is not None and torch.isnan(value).any():
                obs[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

        act = torch.clamp(batch["act"], _ACT_EPS, 1.0 - _ACT_EPS)
        logp0 = batch["logp_old"]

        adv = batch["adv"]
        adv_std = adv.std()
        adv = (adv - adv.mean()) / (adv_std + 1e-8) if adv_std > 1e-8 else adv - adv.mean()

        totals = {
            "pi_loss": 0.0,
            "v_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        n_updates = 0

        N = len(logp0)
        for _ in range(epochs):
            perm = torch.randperm(N)
            for i in range(0, N, mb_size):
                j = perm[i:i + mb_size]
                o = dict(
                    lob_seq=obs["lob_seq"][j],
                    agent_state=obs["agent_state"][j],
                    dyn=None if obs.get("dyn") is None else obs["dyn"][j],
                )
                raw, v = self.model(**o)
                if torch.isnan(raw).any() or torch.isinf(raw).any():
                    raw = torch.nan_to_num(raw, nan=0.0, posinf=5.0, neginf=-5.0)
                if torch.isnan(v).any() or torch.isinf(v).any():
                    v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

                dist = self._dist(raw)
                logp = dist.log_prob(act[j]).sum(-1)

                ratio = torch.exp(torch.clamp(logp - logp0[j], -10.0, 10.0))
                surr1 = ratio * adv[j]
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[j]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = (batch["ret"][j] - v).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()

                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent
                if torch.isnan(loss) or torch.isinf(loss):
                    continue

                self.optim.zero_grad()
                loss.backward()
                for param in self.model.parameters():
                    if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                        param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optim.step()

                with torch.no_grad():
                    approx_kl = (logp0[j] - logp).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.clip).float().mean()

                totals["pi_loss"] += float(pi_loss.item())
                totals["v_loss"] += float(v_loss.item())
                totals["entropy"] += float(ent.item())
                totals["approx_kl"] += float(approx_kl.item())
                totals["clip_fraction"] += float(clip_fraction.item())
                n_updates += 1

                self.step_count += 1
                if self.lr_decay and self.step_count % self.lr_decay_steps == 0:
                    for param_group in self.optim.param_groups:
                        param_group["lr"] = param_group["lr"] * self.lr_decay_rate

        if n_updates == 0:
            return {}

        stats = {key: value / n_updates for key, value in totals.items()}
        stats["learning_rate"] = float(self.optim.param_groups[0]["lr"])
        stats["ppo_updates"] = float(n_updates)
        return stats
