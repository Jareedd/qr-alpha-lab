"""Regression tests for the 2026-12-09 review (docs/review-plan.md).

Each test pins one finding so it cannot come back quietly:

1. The tradable universe at t must not depend on prices after t.
   ``stack_panel`` used to drop every row whose forward label is missing,
   which removed names that delist within the label horizon from the
   cross-section BEFORE they delist.
2. Turnover is annualised over the period the strategy trades, not over
   the whole price history including the walk-forward warm-up.
3. ``execution_lag`` delays every fill by whole sessions, nothing else.
4. ``drift=True`` holds shares between rebalances and pays to trade back
   from the drifted book (known-answer test).
5. The walk-forward embargo is measured in label horizons, not calendar days.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quantlab import backtest, features, models, validation


def _prices(n_days=700, n_names=30, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-02", periods=n_days)
    rets = rng.normal(0.0003, 0.015, size=(n_days, n_names))
    px = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(px, index=idx, columns=[f"S{i:02d}" for i in range(n_names)])


# --- 1. no look-ahead filter on the tradable universe ------------------------

def test_label_requirement_removes_names_before_they_die():
    """Pins the bug: with require_label=True the rows that vanish are exactly
    the ones within `horizon` sessions of the name's last price -- a filter
    that needs the future to compute."""
    h = 21
    px = _prices()
    death = 600  # S00 stops trading after row 600 (acquired / delisted)
    px.iloc[death + 1 :, 0] = np.nan
    feats = features.build_features(px)
    labels = features.build_labels(px, horizon=h)

    old = features.stack_panel(feats, labels)  # require_label=True
    new = features.stack_panel(feats, labels, require_label=False)

    s00_old = old.xs("S00", level="ticker").index
    s00_new = new.xs("S00", level="ticker").index
    lost = s00_new.difference(s00_old)
    # Exactly the final `h` live sessions disappear under the old rule.
    assert list(lost) == list(px.index[death - h + 1 : death + 1])
    # Their features were complete at the time: they were tradable.
    assert new.loc[(lost, "S00"), [c for c in new.columns if c != "label"]].notna().all().all()
    assert new.loc[(lost, "S00"), "label"].isna().all()


def test_unlabeled_rows_are_predicted_but_never_trained_on():
    """Training ignores NaN labels: predictions on labeled rows are identical
    with or without the unlabeled rows in the panel, and the unlabeled rows
    still get an out-of-sample prediction."""
    px = _prices(n_days=1200, n_names=40)
    px.iloc[1100:, 5] = np.nan  # one name dies inside a test window
    feats = features.build_features(px)
    labels = features.build_labels(px, horizon=21)
    labeled = features.stack_panel(feats, labels)
    full = features.stack_panel(feats, labels, require_label=False)
    sp = validation.WalkForwardSplitter(min_train_days=504, test_days=126, embargo_days=21)

    p_old = models.walk_forward_predict(labeled, sp)
    p_new = models.walk_forward_predict(full, sp)
    common = p_old.index.intersection(p_new.index)
    assert len(common) == len(p_old.index.intersection(labeled.index))
    np.testing.assert_allclose(p_new.loc[common], p_old.loc[common], rtol=0, atol=1e-12)
    extra = p_new.index.difference(p_old.index)
    assert len(extra) > 0
    assert full.loc[extra, "label"].isna().all()


def test_ic_ignores_unlabeled_rows():
    px = _prices()
    feats = features.build_features(px)
    labels = features.build_labels(px, horizon=21)
    full = features.stack_panel(feats, labels, require_label=False)
    labeled = features.stack_panel(feats, labels)
    pred = full["mom_12_1"]
    ic_full = models.information_coefficient(pred, full)
    ic_lab = models.information_coefficient(pred.reindex(labeled.index), labeled)
    pd.testing.assert_series_equal(ic_full, ic_lab)


# --- 2. turnover annualisation -------------------------------------------------

def test_turnover_is_annualised_over_the_trading_period_only():
    px = _prices(n_days=504, n_names=20)
    reb = px.index[252::21]  # trades only in the second year
    w = pd.DataFrame(0.0, index=reb, columns=px.columns)
    # Flip the whole book every rebalance: 0.5 long / 0.5 short swaps sides,
    # so every rebalance after the first trades 2.0 of gross (1.0 one-way).
    for i, d in enumerate(reb):
        sign = 1 if i % 2 == 0 else -1
        w.loc[d, px.columns[:10]] = sign * 0.05
        w.loc[d, px.columns[10:]] = -sign * 0.05
    res = backtest.run_backtest(w, px, cost_bps=0.0)
    n_live = int((px.index >= reb[0]).sum())
    one_way = (1.0 / 2) + (len(reb) - 1) * 2.0 / 2  # entry + flips
    expected = one_way / (n_live / 252)
    assert res["annual_turnover"] == pytest.approx(expected, rel=1e-9)
    # The old denominator (all 504 rows) would have reported about half.
    assert res["annual_turnover"] > 1.8 * one_way / (len(px) / 252)


# --- 3. execution lag -----------------------------------------------------------

def test_execution_lag_delays_fills_by_whole_sessions():
    px = _prices(n_days=400, n_names=20)
    reb = px.index[260::21]
    rng = np.random.default_rng(0)
    w = pd.DataFrame(rng.normal(size=(len(reb), 20)), index=reb, columns=px.columns)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)
    base = backtest.run_backtest(w, px, cost_bps=10.0)
    lagged = backtest.run_backtest(w, px, cost_bps=10.0, execution_lag=1)
    pd.testing.assert_frame_equal(
        lagged["daily_weights"].iloc[1:],
        base["daily_weights"].shift(1).iloc[1:],
    )
    with pytest.raises(ValueError):
        backtest.run_backtest(w, px, execution_lag=-1)


def test_same_close_leak_profits_and_a_one_day_lag_removes_it():
    """Check of the check: a signal that is the NEXT day's return is perfect
    at lag 0 (the backtester's no-lookahead shift is what stops it being
    infinite), and a same-day-return signal is worthless once the fill is
    delayed -- so lag sensitivity is a real diagnostic."""
    px = _prices(n_days=400, n_names=40, seed=11)
    rets = px.pct_change(fill_method=None)
    reb = px.index[300:399]
    sig = rets.shift(-1).loc[reb]  # tomorrow's return, known "today"
    w = sig.sub(sig.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)
    at_close = backtest.run_backtest(w, px, cost_bps=0.0)
    delayed = backtest.run_backtest(w, px, cost_bps=0.0, execution_lag=1)
    assert at_close["gross"].mean() > 0.003
    assert abs(delayed["gross"].mean()) < at_close["gross"].mean() / 5


# --- 4. drifting book -----------------------------------------------------------

def test_drift_known_answer():
    idx = pd.bdate_range("2024-01-01", periods=5)
    # A rises 10% a day for two days then is flat; B is flat throughout.
    px = pd.DataFrame({"A": [100, 110, 121, 121, 121], "B": [50.0] * 5}, index=idx)
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [-0.5, -0.5]}, index=[idx[0], idx[2]])
    const = backtest.run_backtest(w, px, cost_bps=0.0)
    drift = backtest.run_backtest(w, px, cost_bps=100.0, drift=True)
    # Constant weights: 0.5 * 10% on both days.
    assert const["gross"].iloc[1] == pytest.approx(0.05)
    assert const["gross"].iloc[2] == pytest.approx(0.05)
    # Held shares: day 2 earns on the grown long leg, 0.55/1.05 of capital.
    assert drift["gross"].iloc[1] == pytest.approx(0.05)
    assert drift["gross"].iloc[2] == pytest.approx(0.1 * 0.55 / 1.05)
    # Total P&L of a buy-and-hold book: 0.5 * (1.21 - 1).
    assert (1 + drift["gross"]).prod() == pytest.approx(1.105)
    # Day 3 rebalances from the drifted book (A 0.605/1.105, B -0.5/1.105).
    a, b = 0.605 / 1.105, -0.5 / 1.105
    traded = abs(0.5 - a) + abs(-0.5 - b)
    cost_day = (drift["gross"] - drift["net"]).iloc[3]
    assert cost_day == pytest.approx(traded * 0.01)
    # The constant-weight path pays nothing there: same target, no change.
    const_c = backtest.run_backtest(w, px, cost_bps=100.0)
    assert (const_c["gross"] - const_c["net"]).iloc[3] == pytest.approx(0.0)


def test_drift_equals_constant_when_prices_do_not_move():
    idx = pd.bdate_range("2024-01-01", periods=60)
    px = pd.DataFrame(100.0, index=idx, columns=list("ABCD"))
    w = pd.DataFrame(
        [[0.25, 0.25, -0.25, -0.25], [-0.25, 0.25, 0.25, -0.25]],
        index=[idx[0], idx[30]], columns=list("ABCD"),
    )
    a = backtest.run_backtest(w, px, cost_bps=10.0)
    b = backtest.run_backtest(w, px, cost_bps=10.0, drift=True)
    pd.testing.assert_series_equal(a["net"], b["net"])
    assert a["annual_turnover"] == pytest.approx(b["annual_turnover"])


# --- 5. embargo measured in label horizons ------------------------------------

@pytest.mark.parametrize("h", [5, 21, 63])
def test_last_training_label_ends_before_the_test_window(h):
    dates = pd.bdate_range("2012-01-02", periods=2500)
    sp = validation.WalkForwardSplitter(min_train_days=756, test_days=126, embargo_days=h)
    pos = {d: i for i, d in enumerate(dates)}
    for train, test in sp.split(dates):
        # label at the last train date uses prices through position +h
        assert pos[train[-1]] + h < pos[test[0]]


# --- 6. ex-ante beta uses the beta known before the day ----------------------

def test_risk_report_ex_ante_beta_uses_yesterdays_estimate():
    from quantlab import risk

    idx = pd.bdate_range("2024-01-01", periods=10)
    w = pd.DataFrame({"A": 0.5, "B": -0.5}, index=idx)
    # Betas are 1/1 through day 4 and jump to 3/1 from day 5. A book held on
    # day 5 could only have known the day-4 estimate.
    betas = pd.DataFrame({"A": 1.0, "B": 1.0}, index=idx)
    betas.loc[idx[5]:, "A"] = 3.0
    rets = pd.Series(0.001, index=idx)
    rep = risk.risk_report(rets, rets, w, betas, {})
    # Days 0-5 contribute 0 (day 0 has no prior estimate; days 1-5 see 1/1).
    # Days 6-9 see 3/1 -> 0.5*3 - 0.5*1 = 1.0. The old same-day alignment
    # would also have counted day 5 (mean 0.5).
    expected = (1.0 * 4) / 10
    assert rep["ex_ante_beta_mean_abs"] == pytest.approx(expected)


def test_capacity_impact_honours_execution_lag():
    from quantlab import impact

    px = _prices(n_days=300, n_names=10)
    vol = pd.DataFrame(1e6, index=px.index, columns=px.columns)
    adv = impact.dollar_adv(px, vol)
    reb = px.index[[200, 250]]
    w = pd.DataFrame(0.0, index=reb, columns=px.columns)
    w.iloc[0, :5], w.iloc[0, 5:] = 0.1, -0.1
    w.iloc[1, :5], w.iloc[1, 5:] = -0.1, 0.1
    c0 = impact.impact_costs(w, px, adv, aum=1e7)
    c1 = impact.impact_costs(w, px, adv, aum=1e7, execution_lag=1)
    assert c0.loc[px.index[201]] > 0 and c1.loc[px.index[201]] == 0
    assert c1.loc[px.index[202]] > 0
