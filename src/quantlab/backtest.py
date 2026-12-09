"""Cost-aware long-short backtester.

Monthly-rebalanced decile long-short portfolio built from out-of-sample
predictions. Transaction costs are charged on turnover at ``cost_bps`` per
side. No shorting rebates, no leverage, no lookahead: weights formed from
predictions at rebalance date t are applied to returns from t+1 onward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def predictions_to_weights(
    preds: pd.Series,
    quantile: float = 0.1,
    rebalance_every: int = 21,
) -> pd.DataFrame:
    """Long top quantile, short bottom quantile, equal weight, dollar neutral.

    Vectorized across rebalance dates: ``rank(method="first")`` selects the
    same names as ``nlargest``/``nsmallest`` (both break ties by first
    occurrence). Dates with fewer than 10 valid predictions get zero weights.
    """
    wide = preds.unstack("ticker")
    sub = wide.iloc[::rebalance_every]
    n_valid = sub.count(axis=1)
    k = (n_valid * quantile).astype(int).clip(lower=1)

    rank_desc = sub.rank(axis=1, ascending=False, method="first")
    rank_asc = sub.rank(axis=1, ascending=True, method="first")
    longs = rank_desc.le(k, axis=0)
    shorts = rank_asc.le(k, axis=0)
    per_name = (0.5 / k).where(n_valid >= 10, 0.0)
    weights = longs.mul(per_name, axis=0) - shorts.mul(per_name, axis=0)
    return weights.fillna(0.0)


def run_backtest(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    cost_bps: float = 10.0,
    execution_lag: int = 0,
    drift: bool = False,
) -> dict:
    """Apply weights to daily returns with linear transaction costs.

    Returns dict with daily net/gross return series and turnover.

    Timing: weights formed from the close of rebalance day t earn returns
    from t + 1 + ``execution_lag``. ``execution_lag=0`` (the historical
    default) assumes the trade fills at the same close the signal was
    computed from -- a market-on-close idealisation, since the close is not
    known when MOC orders are due. ``execution_lag=1`` trades one session
    later and is the honest robustness check for that assumption.

    ``drift=False`` (historical default) holds each rebalance's weights
    CONSTANT until the next rebalance, which is an implicit free daily
    rebalance back to target. ``drift=True`` holds SHARES instead: positions
    move with prices between rebalances, and each rebalance pays costs on
    the distance from the drifted book to the new target. Both conventions
    leave a dead name's NaN returns out of the P&L (no delisting return --
    see README, Known limitations).
    """
    if execution_lag < 0:
        raise ValueError("execution_lag must be >= 0")
    # fill_method=None: dead names produce NaN returns (excluded from the
    # daily P&L sum), never pad-filled phantom zeros. The true delisting
    # return is still missing -- that residual bias is documented, not hidden.
    rets = prices.pct_change(fill_method=None).reindex(columns=weights.columns)
    lag = 1 + execution_lag
    if drift:
        gross, costs, w_change, daily_w = _drifting_book(weights, rets, cost_bps, lag)
    else:
        # Daily weights: hold each rebalance's weights until the next one;
        # shift(lag) so weights chosen at t earn returns from t+lag (no lookahead).
        daily_w = weights.reindex(rets.index).ffill().shift(lag).fillna(0.0)
        gross = (daily_w * rets).sum(axis=1)
        w_change = daily_w.diff().abs().sum(axis=1)
        costs = w_change * (cost_bps / 1e4)
    net = gross - costs

    start = weights.index[0]
    # Annualized one-way turnover over the period the strategy exists.
    # Before 2026-12-09 this divided by the WHOLE price history (including
    # the walk-forward warm-up before the first prediction), which
    # understated turnover by the warm-up share -- ~30% on the synthetic
    # panels. Costs were always charged correctly; only the metric was low.
    n_live = int((rets.index >= start).sum())
    years = max(n_live / 252, 1e-9)
    ann_turnover = float(w_change.loc[start:].sum() / 2 / years)

    return {
        "gross": gross.loc[start:],
        "net": net.loc[start:],
        "annual_turnover": ann_turnover,
        "daily_weights": daily_w.loc[start:],
    }


def _drifting_book(
    weights: pd.DataFrame, rets: pd.DataFrame, cost_bps: float, lag: int
) -> tuple[pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    """Buy-and-hold between rebalances; trade from the drifted book.

    Positions are fractions of current capital. A day's portfolio return
    is ``h . r``; each position then grows with its own return and the
    book is re-expressed per unit of the new capital. On the day a target
    takes effect, the cost is the distance from the drifted book to the
    target, charged on that day exactly like the constant-weight path
    charges ``daily_w.diff()``.
    """
    idx = rets.index
    target = weights.reindex(idx).shift(lag)
    is_trade = target.notna().any(axis=1).to_numpy()
    tgt = target.to_numpy(dtype=float)
    r = np.nan_to_num(rets.to_numpy(dtype=float), nan=0.0)
    n_days, n_names = r.shape
    h = np.zeros(n_names)
    held = np.zeros((n_days, n_names))
    gross = np.zeros(n_days)
    traded = np.zeros(n_days)
    c = cost_bps / 1e4
    for i in range(n_days):
        if is_trade[i]:
            new = np.nan_to_num(tgt[i], nan=0.0)
            traded[i] = np.abs(new - h).sum()
            h = new
        held[i] = h
        g = float(h @ r[i])
        gross[i] = g
        # Re-express each position per unit of end-of-day capital.
        denom = 1.0 + g
        h = h * (1.0 + r[i]) / denom if denom > 1e-12 else np.zeros(n_names)
    gross_s = pd.Series(gross, index=idx)
    traded_s = pd.Series(traded, index=idx)
    daily_w = pd.DataFrame(held, index=idx, columns=rets.columns)
    return gross_s, traded_s * c, traded_s, daily_w
