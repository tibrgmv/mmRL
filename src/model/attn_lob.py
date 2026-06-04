import math

import torch
import torch.nn as nn


def _inverse_softplus(y):
    """Return x such that softplus(x) == y (for y > 0)."""
    if y <= 0:
        raise ValueError("inverse softplus requires y > 0")
    if y > 20:
        return float(y)
    return float(math.log(math.expm1(y)))


def init_weights(m):
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight, gain=0.8)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.TransformerEncoderLayer):
        for p in m.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=0.8)


class Inception1D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b1 = nn.Conv1d(in_ch, out_ch, 1)
        self.b3 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.b5 = nn.Conv1d(in_ch, out_ch, 5, padding=2)
        self.pool = nn.Conv1d(in_ch, out_ch, 1)
        self.mp = nn.MaxPool1d(3, stride=1, padding=1)

    def forward(self, x):
        return torch.cat(
            [self.b1(x), self.b3(x), self.b5(x), self.pool(self.mp(x))],
            dim=1,
        )


class AttnLOB(nn.Module):
    """
    LOB encoder + Transformer head producing raw Beta-distribution parameters
    for the policy (2 actions x 2 params each = 4 outputs) and a scalar value.
    Activation 'softplus(.) + 1' is applied externally in PPO to obtain alpha, beta > 1.
    """

    def __init__(self, in_T, in_feat, hid, attn_heads, attn_dim, dropout,
                 concat_dynamic=True, dyn_dim=0, n_actions=2,
                 # a1≈0.5 -> moderate bias (no strong inventory skew at init).
                 # a2≈0.35 -> moderate spread: 0.35 * max_spread ≈ 8.75 bps.
                 # concentration c≈4 -> mild but non-degenerate exploration.
                 policy_init_means=(0.5, 0.35),
                 policy_init_concentration=4.0):
        super().__init__()
        self.concat_dynamic = concat_dynamic
        self.n_actions = n_actions
        self.policy_init_means = tuple(policy_init_means)
        self.policy_init_concentration = float(policy_init_concentration)

        conv1 = nn.Conv2d(1, 32, (1, 2), stride=(1, 2))
        conv2 = nn.Conv2d(32, 32, (1, 5), stride=(1, 5))
        conv3 = nn.Conv2d(32, 32, (1, 4))
        self.conv = nn.Sequential(conv1, nn.ReLU(), conv2, nn.ReLU(), conv3, nn.ReLU())

        ch = 32
        self.merge = nn.Conv2d(ch, 64, (1, 1))
        self.flat = nn.Flatten(2, 3)
        self.incept = Inception1D(64, hid)

        attn_layer = nn.TransformerEncoderLayer(
            d_model=hid * 4,
            nhead=attn_heads,
            dim_feedforward=attn_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(attn_layer, num_layers=1)
        final_in = hid * 4 + (dyn_dim if concat_dynamic else 0) + 2

        self.head_policy = nn.Sequential(
            nn.Linear(final_in, hid),
            nn.ReLU(),
            nn.Linear(hid, n_actions * 2),
        )
        self.head_value = nn.Sequential(
            nn.Linear(final_in, hid),
            nn.ReLU(),
            nn.Linear(hid, 1),
        )

        self.apply(init_weights)
        self._init_policy_head()

    def _init_policy_head(self):
        """
        Initialize the final policy linear to produce Beta(alpha, beta) with the
        requested per-action mean and concentration 'c = alpha + beta'.
        Weights are set to zero so initial output equals bias.
        """
        last = self.head_policy[-1]
        nn.init.zeros_(last.weight)
        bias = torch.zeros(last.bias.shape, dtype=last.bias.dtype)
        c = max(self.policy_init_concentration, 2.0 + 1e-3)
        for i in range(self.n_actions):
            mean = float(self.policy_init_means[i] if i < len(self.policy_init_means) else 0.5)
            mean = min(max(mean, 1e-3), 1.0 - 1e-3)
            alpha = max(mean * c, 1.0 + 1e-3)
            beta_v = max((1.0 - mean) * c, 1.0 + 1e-3)
            # softplus(x) + 1 = alpha  =>  x = inv_softplus(alpha - 1)
            bias[2 * i + 0] = _inverse_softplus(alpha - 1.0)
            bias[2 * i + 1] = _inverse_softplus(beta_v - 1.0)
        with torch.no_grad():
            last.bias.copy_(bias)

    def forward(self, lob_seq, agent_state=None, dyn=None):
        if torch.isnan(lob_seq).any() or torch.isinf(lob_seq).any():
            lob_seq = torch.nan_to_num(lob_seq, nan=0.0, posinf=1.0, neginf=-1.0)

        b, t, f = lob_seq.shape
        # [b, T, F] -> [b, 1, T, F]; conv kernels (1, k) compress LOB features, not time
        x = lob_seq.unsqueeze(1)
        x = self.conv(x)
        x = self.merge(x)
        x = self.flat(x).transpose(1, 2)
        x = self.incept(x.transpose(1, 2)).transpose(1, 2)
        x = self.enc(x)
        x = x[:, -1, :]

        if agent_state is None:
            agent_state = torch.zeros(b, 2, device=x.device, dtype=x.dtype)
        elif torch.isnan(agent_state).any() or torch.isinf(agent_state).any():
            agent_state = torch.nan_to_num(agent_state, nan=0.0, posinf=1.0, neginf=-1.0)

        feats = [x, agent_state]
        if self.concat_dynamic and dyn is not None:
            if torch.isnan(dyn).any() or torch.isinf(dyn).any():
                dyn = torch.nan_to_num(dyn, nan=0.0, posinf=1.0, neginf=-1.0)
            feats.append(dyn)
        z = torch.cat(feats, dim=1)

        pi = self.head_policy(z)
        v = self.head_value(z).squeeze(-1)

        if torch.isnan(pi).any() or torch.isinf(pi).any():
            pi = torch.nan_to_num(pi, nan=0.0, posinf=5.0, neginf=-5.0)
        if torch.isnan(v).any() or torch.isinf(v).any():
            v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

        return pi, v
