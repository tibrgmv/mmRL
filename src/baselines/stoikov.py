import numpy as np


class StoikovPolicy:
    """
    Stoikov market making strategy that adjusts quotes based on inventory.
    
    The strategy:
    - Increases spread when inventory is far from zero
    - Adjusts bias to skew quotes away from current inventory
    - Uses linear inventory-based adjustments
    
    Args:
        inv_sensitivity: Sensitivity to inventory (higher = more aggressive adjustment)
        base_spread: Base spread level (0-1)
        max_inv_units: Maximum inventory units (for normalization)
    """
    
    def __init__(self, inv_sensitivity=0.5, base_spread=0.3, max_inv_units=10):
        self.inv_sensitivity = inv_sensitivity
        self.base_spread = base_spread
        self.max_inv_units = max_inv_units
    
    def act(self, state, env_config=None):
        inv = state.get('inv', 0.0) if isinstance(state, dict) else 0.0
        min_trade_unit = 1.0
        if env_config is not None:
            if hasattr(env_config, "min_trade_unit"):
                min_trade_unit = float(env_config.min_trade_unit)
            elif isinstance(env_config, dict) and "min_trade_unit" in env_config:
                min_trade_unit = float(env_config["min_trade_unit"])

        max_inv_abs = max(1e-8, float(self.max_inv_units) * min_trade_unit)
        inv_normalized = np.clip(inv / max_inv_abs, -1.0, 1.0)
        
        bias = self.inv_sensitivity * abs(inv_normalized) * np.sign(-inv_normalized)
        bias = np.clip(bias, 0.0, 1.0)  # Map to [0, 1]
        
        spread_increase = self.inv_sensitivity * abs(inv_normalized)
        spread = self.base_spread + spread_increase * (1.0 - self.base_spread)
        spread = np.clip(spread, 0.0, 1.0)
        
        return np.array([bias, spread], dtype=np.float32)
    
    def get_name(self):
        return f"Stoikov(inv_sens={self.inv_sensitivity:.2f}, base_spread={self.base_spread:.2f})"
