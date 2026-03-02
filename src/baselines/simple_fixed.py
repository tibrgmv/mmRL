import numpy as np


class SimpleFixedPolicy:
    """
    Simple fixed quoting strategy with constant bias and spread.
    Optionally adds random noise to quotes for comparison.
    
    Args:
        bias_offset: Fixed bias offset (0-1, mapped to max_bias * mid_price)
        spread_offset: Fixed spread offset (0-1, mapped to max_spread * mid_price)
        random_quote: If True, adds random noise to bias and spread (default: False)
        random_scale: Scale of random noise (default: 0.1)
    """
    
    def __init__(self, bias_offset=0.2, spread_offset=0.2, random_quote=False, random_scale=0.1):
        self.bias_offset = bias_offset
        self.spread_offset = spread_offset
        self.random_quote = random_quote
        self.random_scale = random_scale
    
    def act(self, state, env_config=None):
        bias = self.bias_offset
        spread = self.spread_offset
        
        if self.random_quote:
            # Add random noise to bias and spread
            bias += np.random.normal(0, self.random_scale)
            spread += np.random.normal(0, self.random_scale)
            
            # Clip to valid range [0, 1]
            bias = np.clip(bias, 0.0, 1.0)
            spread = np.clip(spread, 0.0, 1.0)
        
        return np.array([bias, spread], dtype=np.float32)
    
    def get_name(self):
        if self.random_quote:
            return f"SimpleFixed(bias={self.bias_offset:.2f}, spread={self.spread_offset:.2f}, random=True)"
        else:
            return f"SimpleFixed(bias={self.bias_offset:.2f}, spread={self.spread_offset:.2f})"
