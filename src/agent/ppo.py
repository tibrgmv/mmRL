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
        self.lr = cfg.lr
        self.lr_decay = getattr(cfg, 'lr_decay', False)
        self.lr_decay_steps = getattr(cfg, 'lr_decay_steps', 200)
        self.lr_decay_rate = getattr(cfg, 'lr_decay_rate', 0.95)
        self.step_count = 0
        
        weight_decay = getattr(cfg, 'weight_decay', 0.0)
        self.optim = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=weight_decay)

    def act(self, obs):
        # raw prediction [-1, 1], value [-inf, inf] -> [0, 1]
        pi, v = self.model(**obs)       
        
        # protection from nan/inf
        if torch.isnan(pi).any() or torch.isinf(pi).any():
            pi = torch.nan_to_num(pi, nan=0.0, posinf=0.99, neginf=-0.99)
        if torch.isnan(v).any() or torch.isinf(v).any():
            v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        
        # normalize pi into [0, 1]
        mu = (pi + 1) / 2                 
        mu = torch.clamp(mu, 0.01, 0.99)  

        # increase std for better exploration, especially at start of training
        std_base = 0.25  # увеличено для большего exploration
        std = torch.ones_like(mu) * std_base
        
        # increase std for action 2 (spread) by 2x
        std[:, 1] = std[:, 1] * 2.0  
        
        # sample action from normal distribution (action, logprobability, value)
        dist = Normal(mu, std)
        a = torch.clamp(dist.sample(), 0, 1)
        logp = dist.log_prob(a).sum(-1)
        return a, logp, v
    
    def compute_gae(self, rewards, values, dones, next_v):
        '''
        GAE = Generalized Advantage Estimation
        Computes advantage and return

        Advantage = Q(s, a) - V(s)
            Q(s,a) - value of the action "a" at state s
            V(s)   - average value of the state s
            if advantage is positive, the action is good, otherwise it is bad

        Return is the expected future reward of the state s = Advantage + Value
        '''

        # protection from nan/inf
        if torch.isnan(rewards).any() or torch.isinf(rewards).any():
            rewards = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
        if torch.isnan(values).any() or torch.isinf(values).any():
            values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if torch.isnan(next_v) or torch.isinf(next_v):
            next_v = torch.nan_to_num(next_v, nan=0.0, posinf=0.0, neginf=0.0)
        
        # initialize advantages as zeros
        T = len(rewards)
        adv = torch.zeros_like(rewards)
        lastgaelam = 0

        # compute advantages in reverse order
        for t in reversed(range(T)):
            nt = 0.0 if dones[t] else 1.0
            delta = rewards[t] + self.gamma*nt*(next_v if t==T-1 else values[t+1]) - values[t]
            lastgaelam = delta + self.gamma*self.lam*nt*lastgaelam
            adv[t] = lastgaelam
        
        if torch.isnan(adv).any() or torch.isinf(adv).any():
            adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
        
        ret = adv + values
        return adv, ret


    def update(self, batch, epochs, mb_size):
        # lob   - sequence of LOB data
        # agent - agent state (position, inventory)
        # dyn   - dynamic features (market sentiment, order book depth, etc.)
        obs = dict(lob_seq=batch["lob"], agent_state=batch["agent"], dyn=batch.get("dyn"))

        # сheck for NaN 
        for k, v in obs.items():
            if v is not None and torch.isnan(v).any():
                print(f"WARNING: NaN detected in obs['{k}']")
                return

        # compute probabilities under old policy -----------------------------------------
        with torch.no_grad():
            mu0_raw, v0 = self.model(**obs)

            if torch.isnan(mu0_raw).any() or torch.isinf(mu0_raw).any():
                mu0_raw = torch.nan_to_num(mu0_raw, nan=0.0, posinf=0.99, neginf=-0.99)
            mu0_raw = torch.clamp(mu0_raw, -0.99, 0.99)
            if torch.isnan(v0).any() or torch.isinf(v0).any():
                v0 = torch.nan_to_num(v0, nan=0.0, posinf=0.0, neginf=0.0)
            
            mu0 = (mu0_raw + 1) / 2         
            mu0 = torch.clamp(mu0, 0.01, 0.99)
            
            std0_base = 0.25  # увеличено для большего exploration
            std0 = torch.ones_like(mu0) * std0_base
            std0[:, 1] = std0[:, 1] * 2.0  
            
            dist0 = Normal(mu0, std0)
            logp0 = dist0.log_prob(batch["act"]).sum(-1)   # log prob of chosen action under old policy

        # advantage normalization for stability
        adv_mean = batch["adv"].mean()
        adv_std = batch["adv"].std()
        if adv_std < 1e-8:
            adv = batch["adv"] - adv_mean
        else:
            adv = (batch["adv"] - adv_mean) / adv_std
        N = len(logp0)
        idx = torch.arange(N)

        # update policy --------------------------------------------------------------
        for _ in range(epochs):
            perm = torch.randperm(N)
            for i in range(0,N,mb_size):
                j = perm[i:i+mb_size]

                # get new predictions
                o = dict(lob_seq=obs["lob_seq"][j], 
                        agent_state=obs["agent_state"][j], 
                        dyn=None if obs.get("dyn") is None else obs["dyn"][j])
                mu_raw, v = self.model(**o)
                
                if torch.isnan(mu_raw).any() or torch.isinf(mu_raw).any():
                    mu_raw = torch.nan_to_num(mu_raw, nan=0.0, posinf=0.99, neginf=-0.99)
                mu_raw = torch.clamp(mu_raw, -0.99, 0.99)
                if torch.isnan(v).any() or torch.isinf(v).any():
                    v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                
                mu = (mu_raw + 1) / 2
                mu = torch.clamp(mu, 0.01, 0.99)
                
                std_base = 0.25  
                std = torch.ones_like(mu) * std_base
                std[:, 1] = std[:, 1] * 2.0 
                
                dist = Normal(mu, std)
                logp = dist.log_prob(batch["act"][j]).sum(-1) # log prob of chosen action under NEW policy
                
                # protection from extreme ratio (we don't want to have very aggressive change)
                ratio = torch.exp(torch.clamp(logp - logp0[j], -10, 10))       # P_new / P_old 

                surr1 = ratio*adv[j]
                surr2 = torch.clamp(ratio, 1.0-self.clip, 1.0+self.clip)*adv[j]

                # PPO loss ---------------------------------------
                pi_loss = -torch.min(surr1, surr2).mean()

                # MSE loss for value function --------------------
                v_loss = 0.5*(batch["ret"][j] - v).pow(2).mean()

                ent = dist.entropy().sum(-1).mean()

                # total loss -------------------------------------
                loss = pi_loss + self.vf_coef*v_loss - self.ent_coef*ent
                

                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                self.optim.zero_grad()
                loss.backward()
                
                # check for nan/inf in gradients
                for param in self.model.parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0)
                
                # 1.0 is the maximum gradient norm
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optim.step()
                
                # learning rate decay 
                self.step_count += 1
                if self.lr_decay and self.step_count % self.lr_decay_steps == 0:
                    for param_group in self.optim.param_groups:
                        old_lr = param_group['lr']
                        new_lr = old_lr * self.lr_decay_rate
                        param_group['lr'] = new_lr
                        if self.step_count % (self.lr_decay_steps * 10) == 0:  
                            print(f"LR decay: {old_lr:.6f} -> {new_lr:.6f} (step {self.step_count})")
                
                # protection from nan/inf in parameters
                for param in self.model.parameters():
                    if torch.isnan(param.data).any() or torch.isinf(param.data).any():
                        # fix only problematic values, preserving the rest
                        with torch.no_grad():
                            nan_mask = torch.isnan(param.data)
                            inf_mask = torch.isinf(param.data)
                            if nan_mask.any():
                                # replace NaN with mean of finite values or 0
                                finite_vals = param.data[torch.isfinite(param.data)]
                                replacement = finite_vals.mean() if len(finite_vals) > 0 else 0.0
                                param.data[nan_mask] = replacement
                            if inf_mask.any():
                                # replace inf with max/min finite values
                                finite_vals = param.data[torch.isfinite(param.data)]
                                if len(finite_vals) > 0:
                                    param.data[torch.isposinf(param.data)] = finite_vals.max()
                                    param.data[torch.isneginf(param.data)] = finite_vals.min()
                                else:
                                    param.data[inf_mask] = 0.0
