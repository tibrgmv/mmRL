import numpy as np

class AvellanedaStoikovPolicy:
    """
    Avellaneda-Stoikov optimal market making strategy.
    
    The strategy computes optimal bid and ask prices based on:
    - Current inventory
    - Time remaining in episode
    - Risk aversion parameter
    
    Args:
        gamma: Risk aversion parameter (higher = more risk averse)
        kappa: Inventory penalty parameter
        sigma: Volatility estimate (can be adaptive)
    """
    
    def __init__(self, gamma=1.0, kappa=0.5, sigma=0.02):
        self.gamma = gamma
        self.kappa = kappa
        self.sigma = sigma
    
    def act(self, state, env_config=None):
        if isinstance(state, dict):
            inv = state.get('inv', 0.0)
            t = state.get('t', 0)
            mid = state.get('mid', 1.0)
        else:
            inv = getattr(state, 'inv', 0.0)
            t = getattr(state, 't', 0)
            mid = getattr(state, 'mid', 1.0)
        
        episode_len = 2000  
        if env_config is not None:
            if hasattr(env_config, 'episode_len_events'):
                episode_len = env_config.episode_len_events
            elif isinstance(env_config, dict) and 'episode_len_events' in env_config:
                episode_len = env_config['episode_len_events']
        

        time_left = max(0.0, 1.0 - (t / episode_len)) if episode_len > 0 else 1.0
        
        max_inventory_units = 10.0
        min_trade_unit = 1.0
        if env_config is not None:
            if hasattr(env_config, "max_inventory_units"):
                max_inventory_units = float(env_config.max_inventory_units)
            elif isinstance(env_config, dict) and "max_inventory_units" in env_config:
                max_inventory_units = float(env_config["max_inventory_units"])

            if hasattr(env_config, "min_trade_unit"):
                min_trade_unit = float(env_config.min_trade_unit)
            elif isinstance(env_config, dict) and "min_trade_unit" in env_config:
                min_trade_unit = float(env_config["min_trade_unit"])

        max_inv = max(1e-8, max_inventory_units * min_trade_unit)
        inv_normalized = inv / max_inv if max_inv > 0 else 0.0
        inv_normalized = np.clip(inv_normalized, -1.0, 1.0)
        
        reservation_shift = -self.gamma * self.sigma**2 * inv_normalized * time_left * 100.0  # Scale up by 100
        
        max_bias_relative = 0.001  
        bias_relative = abs(reservation_shift) / (mid * max_bias_relative) if mid > 0 else 0.0
        bias = np.clip(bias_relative, 0.0, 1.0)
        
        base_spread = 0.3
        inv_risk = self.gamma * self.sigma**2 * abs(inv_normalized) * time_left * 100.0
        spread_risk = inv_risk / (mid * 0.003) if mid > 0 else 0.0
        spread = base_spread + min(spread_risk, 1.0 - base_spread)
        spread = np.clip(spread, 0.0, 1.0)
        
        return np.array([bias, spread], dtype=np.float32)
    
    def get_name(self):
        return f"AvellanedaStoikov(gamma={self.gamma:.2f}, kappa={self.kappa:.2f})"
