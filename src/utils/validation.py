import numpy as np


def _safe_array(x):
    """Convert input to 1D float32 numpy array."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    return arr


def validate_quotes(
    mid,
    best_bid,
    best_ask,
    trade_price=None,
    max_rel_dev: float = 0.30,
    context: str = "",
):
    """
    Vectorized validation for time series of quotes and trades.

    Rules:
    - All values must be finite and > 0
    - Logical ordering: best_bid <= mid <= best_ask
    - Relative deviation from mid must be <= max_rel_dev (30% by default)
    - Filter obvious spikes / zeros / negatives

    Returns:
        mask (np.ndarray[bool]): True for rows that pass all checks.
    """
    mid = _safe_array(mid)
    bb = _safe_array(best_bid)
    ba = _safe_array(best_ask)

    n = len(mid)
    if not (len(bb) == len(ba) == n):
        raise ValueError(
            f"validate_quotes: length mismatch: "
            f"mid={len(mid)}, best_bid={len(bb)}, best_ask={len(ba)} "
            f"context={context}"
        )

    mask = np.ones(n, dtype=bool)

    # basic numeric sanity -------------------------------------------------
    bad_mid = ~np.isfinite(mid) | (mid <= 0)
    bad_bb = ~np.isfinite(bb) | (bb <= 0)
    bad_ba = ~np.isfinite(ba) | (ba <= 0)

    mask &= ~(bad_mid | bad_bb | bad_ba)

    # logical ordering: bid <= mid <= ask ----------------------------------
    logic_bad = (bb > mid) | (ba < mid)
    mask &= ~logic_bad

    # relative deviations from mid -----------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_dev_bb = np.abs(bb - mid) / np.clip(mid, 1e-8, None)
        rel_dev_ba = np.abs(ba - mid) / np.clip(mid, 1e-8, None)

    dev_bad = (rel_dev_bb > max_rel_dev) | (rel_dev_ba > max_rel_dev)
    mask &= ~dev_bad

    # trades (optional) ----------------------------------------------------
    if trade_price is not None:
        tp = _safe_array(trade_price)
        if len(tp) != n:
            raise ValueError(
                f"validate_quotes: trade_price length mismatch: "
                f"trade_price={len(tp)}, mid={len(mid)} context={context}"
            )

        bad_tp = ~np.isfinite(tp) | (tp <= 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_dev_tp = np.abs(tp - mid) / np.clip(mid, 1e-8, None)

        tp_bad = bad_tp | (rel_dev_tp > max_rel_dev)
        mask &= ~tp_bad

    # logging of filtered rows ---------------------------------------------
    n_bad = int((~mask).sum())
    if n_bad > 0:
        frac = n_bad / float(n)
        prefix = f"[validation] {context}: " if context else "[validation] "
        print(
            f"{prefix}filtered {n_bad} / {n} rows ({frac:.4%}) "
            f"due to invalid quotes/prices"
        )

    return mask


def validate_env_step(mid, best_bid, best_ask, t: int, max_rel_dev: float = 0.30):
    """
    Lightweight per-step validation for MMEnv.step.

    - Checks finiteness and positivity of mid, bid, ask
    - Ensures bid <= mid <= ask
    - Warns if any of bid/ask deviates from mid by more than max_rel_dev.
    """
    m = float(mid[t])
    bb = float(best_bid[t])
    ba = float(best_ask[t])

    if not (np.isfinite(m) and np.isfinite(bb) and np.isfinite(ba)):
        raise ValueError(
            f"MMEnv step validation failed at t={t}: "
            f"non-finite values mid={m}, best_bid={bb}, best_ask={ba}"
        )

    if not (m > 0 and bb > 0 and ba > 0):
        raise ValueError(
            f"MMEnv step validation failed at t={t}: "
            f"non-positive values mid={m}, best_bid={bb}, best_ask={ba}"
        )

    if not (bb <= m <= ba):
        raise ValueError(
            f"MMEnv step validation failed at t={t}: "
            f"violated bid <= mid <= ask (bb={bb}, mid={m}, ba={ba})"
        )

    rel = lambda x: abs(x - m) / max(m, 1e-8)
    for name, px in (("best_bid", bb), ("best_ask", ba)):
        if rel(px) > max_rel_dev:
            print(
                f"[validation][MMEnv] t={t}: {name}={px:.6f} far from mid={m:.6f} "
                f"({rel(px):.2%} > {max_rel_dev:.2%})"
            )

