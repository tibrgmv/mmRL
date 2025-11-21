import torch, torch.nn as nn, torch.optim as optim
from torch.distributions import Normal

class PPO:
    def __init__(self, model, cfg):
        self.model = model
        self.gamma = cfg.gamma
        self.lam = cfg.gae_lambda
        self.clip = cfg.clip_ratio
        self.ent_coef = cfg.ent_coef
        self.vf_coef = cfg.vf_coef
        self.optim = optim.Adam(model.parameters(), lr=cfg.lr)

    def act(self, obs):
        pi, v = self.model(**obs)
        # mu = pi
        mu = (pi + 1) / 2              # [0, 1]

        std = torch.ones_like(mu)*0.1
        dist = Normal(mu, std)
        a = torch.clamp(dist.sample(), 0, 1)
        logp = dist.log_prob(a).sum(-1)
        return a, logp, v
    
    def compute_gae(self, rewards, values, dones, next_v):
        T = len(rewards)
        adv = torch.zeros_like(rewards)
        lastgaelam = 0
        for t in reversed(range(T)):
            nt = 0.0 if dones[t] else 1.0
            delta = rewards[t] + self.gamma*nt*(next_v if t==T-1 else values[t+1]) - values[t]
            lastgaelam = delta + self.gamma*self.lam*nt*lastgaelam
            adv[t] = lastgaelam
        ret = adv + values
        return adv, ret
    def update(self, batch, epochs, mb_size):
        # print('BATCH', batch, '================')

        obs = dict(lob_seq=batch["lob"], agent_state=batch["agent"], dyn=batch.get("dyn"))

        with torch.no_grad():
            mu0_raw, v0 = self.model(**obs)
            mu0 = (mu0_raw + 1) / 2 #масштабируем в [0,1]
            std0 = torch.ones_like(mu0)*0.1
            dist0 = Normal(mu0, std0)
            logp0 = dist0.log_prob(batch["act"]).sum(-1)

        adv = (batch["adv"] - batch["adv"].mean())/(batch["adv"].std()+1e-8)
        N = len(logp0)
        idx = torch.arange(N)

        for _ in range(epochs):
            perm = torch.randperm(N)
            for i in range(0,N,mb_size):
                j = perm[i:i+mb_size]
                o = dict(lob_seq=obs["lob_seq"][j], 
                        agent_state=obs["agent_state"][j], 
                        dyn=None if obs.get("dyn") is None else obs["dyn"][j])
                
                mu_raw, v = self.model(**o)
                mu = (mu_raw + 1) / 2
                std = torch.ones_like(mu)*0.1
                dist = Normal(mu, std)
                logp = dist.log_prob(batch["act"][j]).sum(-1)
                ratio = torch.exp(logp - logp0[j])
                surr1 = ratio*adv[j]
                surr2 = torch.clamp(ratio, 1.0-self.clip, 1.0+self.clip)*adv[j]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5*(batch["ret"][j] - v).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pi_loss + self.vf_coef*v_loss - self.ent_coef*ent
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optim.step()
