import numpy as np


def _safe_array(x):
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    return arr


def validate_quotes(
    mid,
    best_bid,
    best_ask,
    trade_price=None,
    trade_size=None,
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

    # trades ---------------------------------------------------------------
    if trade_price is not None:
        tp = _safe_array(trade_price)
        if len(tp) != n:
            raise ValueError(
                f"validate_quotes: trade_price length mismatch: "
                f"trade_price={len(tp)}, mid={len(mid)} context={context}"
            )

        if trade_size is not None:
            ts = _safe_array(trade_size)
            if len(ts) != n:
                raise ValueError(
                    f"validate_quotes: trade_size length mismatch: "
                    f"trade_size={len(ts)}, mid={len(mid)} context={context}"
                )
            has_trade = np.isfinite(ts) & (ts > 0)
        else:
            has_trade = np.ones(n, dtype=bool)

        bad_tp = (~np.isfinite(tp) | (tp <= 0)) & has_trade
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_dev_tp = np.abs(tp - mid) / np.clip(mid, 1e-8, None)

        tp_bad = bad_tp | ((rel_dev_tp > max_rel_dev) & has_trade)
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


def build_valid_starts(
    mid,
    data_ts=None,
    episode_len: int = 800,
    max_gap_sec: float = 2.0,
    max_jump_rel: float = 0.005,
    max_flat_run: int = 300,
    context: str = "",
):
    """
    Build a mask of indices from which an episode of length 'episode_len' can
    start without crossing a structural discontinuity in the data

    """
    mid = _safe_array(mid)
    n = len(mid)
    if n < episode_len:
        return np.zeros(n, dtype=bool)

    bad_position = np.zeros(n, dtype=bool)
    bad_transition = np.zeros(max(n - 1, 0), dtype=bool)

    if n >= 2:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(np.diff(mid)) / np.maximum(np.abs(mid[:-1]), 1e-8)
        bad_transition |= rel > max_jump_rel

        if data_ts is not None:
            ts = np.asarray(data_ts, dtype=np.float64).reshape(-1)
            if len(ts) == n:
                dt = np.diff(ts)
                bad_transition |= ~np.isfinite(dt)
                bad_transition |= dt > max_gap_sec
                bad_transition |= dt < 0

        # flat runs ----------------------------------------------------
        same = np.concatenate([[False], np.diff(mid) == 0])  # shape (n,)
        # run-length encode using cumulative groups
        change = np.concatenate([[True], np.diff(mid) != 0])
        group_id = np.cumsum(change) - 1
        _, counts = np.unique(group_id, return_counts=True)
        run_lengths = counts[group_id]
        bad_position |= run_lengths > max_flat_run

    # combined: episode [i, i+L-1] valid iff
    #   bad_position[i:i+L].sum() == 0 AND bad_transition[i:i+L-1].sum() == 0
    cum_pos = np.concatenate([[0], np.cumsum(bad_position.astype(np.int64))])
    cum_tr = np.concatenate([[0], np.cumsum(bad_transition.astype(np.int64))])

    L = episode_len
    max_i = n - L
    valid = np.zeros(n, dtype=bool)
    pos_sums = cum_pos[L : max_i + 1 + L] - cum_pos[: max_i + 1]
    tr_sums = cum_tr[L - 1 : max_i + L] - cum_tr[: max_i + 1]
    valid[: max_i + 1] = (pos_sums == 0) & (tr_sums == 0)

    n_valid = int(valid.sum())
    if context:
        bad_runs = int(bad_position.sum())
        bad_tr = int(bad_transition.sum())
        print(
            f"[valid-starts] {context}: {n_valid}/{n} valid starts; "
            f"flat-rows={bad_runs}, bad-transitions={bad_tr}"
        )
    return valid


def validate_env_step(mid, best_bid, best_ask, t: int, max_rel_dev: float = 0.30):
    """
    Lightweight per-step validation for MMEnv.step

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

