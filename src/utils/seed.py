import os, random, numpy as np, torch

def set_seed(s):
    """
    Set random seed for reproducibility across all random number generators.
    
    Args:
        s: Seed value (integer)
    """
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:
        print(f"⚠️  Warning: Could not enable all deterministic algorithms: {e}")
        print("   Some operations may still be non-deterministic")
        torch.use_deterministic_algorithms(False)
