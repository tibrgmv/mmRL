import math

import numpy as np


def _cfg_float(env_config, name, default):
    if env_config is None:
        return default
    if hasattr(env_config, name):
        return float(getattr(env_config, name))
    if isinstance(env_config, dict) and name in env_config:
        return float(env_config[name])
    return default


class AvellanedaStoikovPolicy:
    """
    Avellaneda--Stoikov (2008) symmetric quoting, mapped to MMEnv actions.

    Reservation price (inventory q, mid s, horizon tau in events):
        r = s - q * gamma * sigma^2 * tau

    Optimal half-spread:
        delta = (1/gamma) * ln(1 + gamma/kappa) + 0.5 * gamma * sigma^2 * tau

    MMEnv uses a1 in [0,1] for bias magnitude (sign from inventory) and a2 for
    total spread = a2 * max_spread * mid.
    """

    def __init__(self, gamma=1.0, kappa=0.5, sigma=0.02):
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.sigma = float(sigma)

    def act(self, state, env_config=None):
        if isinstance(state, dict):
            inv = float(state.get("inv", 0.0))
            t = int(state.get("t", 0))
            mid = float(state.get("mid", 1.0))
        else:
            inv = float(getattr(state, "inv", 0.0))
            t = int(getattr(state, "t", 0))
            mid = float(getattr(state, "mid", 1.0))

        episode_len = int(_cfg_float(env_config, "episode_len_events", 2000))
        max_bias = _cfg_float(env_config, "max_bias", 2e-4)
        max_spread = _cfg_float(env_config, "max_spread", 2.5e-3)

        if mid <= 0.0 or self.gamma <= 0.0:
            return np.array([0.0, 0.0], dtype=np.float32)

        kappa = max(self.kappa, 1e-12)
        tau = float(max(episode_len - t, 0))

        # AS reservation shift |r - s| and symmetric total spread 2*delta
        reservation_shift = abs(inv) * self.gamma * (self.sigma ** 2) * tau
        half_spread = (1.0 / self.gamma) * math.log(1.0 + self.gamma / kappa)
        half_spread += 0.5 * self.gamma * (self.sigma ** 2) * tau
        total_spread = 2.0 * half_spread

        bias_cap = max_bias * mid
        spread_cap = max_spread * mid
        a1 = reservation_shift / bias_cap if bias_cap > 0.0 else 0.0
        a2 = total_spread / spread_cap if spread_cap > 0.0 else 0.0

        return np.array(
            [np.clip(a1, 0.0, 1.0), np.clip(a2, 0.0, 1.0)],
            dtype=np.float32,
        )

    def get_name(self):
        return (
            f"AvellanedaStoikov(gamma={self.gamma:.2f}, "
            f"kappa={self.kappa:.2f}, sigma={self.sigma:.3f})"
        )
