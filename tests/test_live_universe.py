"""Live-cycle data gates: a shrinking cross-section and a stale session.

No network and no broker. The 2026-10-14 cycle scored 432 names after 496
the cycle before, because a missing as-of close fails ``dropna`` and nothing
stopped the orders. These tests pin the hold, the reasons, and the New York
session date the price cache is keyed on.
"""

import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quantlab import live
from quantlab.synthetic import make_panel


def _prices(n_days=300, n_names=8, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n_days)
    rets = rng.normal(0.0005, 0.01, size=(n_days, n_names))
    px = 100 * np.exp(np.cumsum(rets, axis=0))
    cols = [f"N{i:02d}" for i in range(n_names)]
    return pd.DataFrame(px, index=idx, columns=cols)


def _predictions_for(prices: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"pred_raw": np.linspace(-1, 1, len(names))}, index=names)


def test_ny_session_date_is_not_the_utc_date_after_midnight():
    # Tuesday 00:30 UTC is Monday 20:30 EDT. A delayed Monday cycle must
    # not share Tuesday's cache directory with Tuesday's on-time run.
    late = dt.datetime(2026, 10, 20, 0, 30, tzinfo=dt.timezone.utc)
    assert live.ny_session_date(late) == dt.date(2026, 10, 19)
    assert live.live_cache_dir(late).endswith("live_2026-10-19")
    on_time = dt.datetime(2026, 10, 19, 22, 30, tzinfo=dt.timezone.utc)
    assert live.ny_session_date(on_time) == dt.date(2026, 10, 19)
    # EST, not just EDT: 00:30 UTC Tuesday is Monday 19:30 Eastern.
    winter = dt.datetime(2026, 1, 6, 0, 30, tzinfo=dt.timezone.utc)
    assert live.ny_session_date(winter) == dt.date(2026, 1, 5)
    with pytest.raises(ValueError):
        live.ny_session_date(dt.datetime(2026, 10, 20, 0, 30))


def test_live_min_symbols_is_a_fraction_of_todays_index_not_one():
    # ~503 current members → floor 452. The historical request is longer
    # and includes unpriceable dead names; that longer count is not the floor.
    assert live.live_min_symbols(503) == int(0.90 * 503)
    assert live.live_min_symbols(503) > 400
    assert live.live_min_symbols(0) == 1


def test_missing_close_warmup_and_feature_gap_are_different_reasons():
    prices = _prices()
    prices.iloc[-1, 0] = np.nan                          # N00: no as-of close
    prices.iloc[:-30, 1] = np.nan                        # N01: only 30 bars
    prices.iloc[-40, 2] = np.nan                         # N02: interior hole
    mask = pd.DataFrame(True, index=prices.index, columns=list(prices.columns) + ["GHOST"])
    report = live.classify_asof_universe(prices, mask)
    by_reason = {}
    for row in report["dropped"]:
        by_reason.setdefault(row["reason"], []).append(row["ticker"])
    assert by_reason["missing_close"] == ["N00"]
    assert by_reason["warmup"] == ["N01"]
    assert "N02" in by_reason["feature_gap"]
    assert by_reason["missing_from_panel"] == ["GHOST"]
    assert "N00" not in report["scored"]
    assert "N03" in report["scored"]


def test_classifier_matches_the_dropna_row_the_model_scores():
    # If these two sets diverge, the gate holds every cycle. Pin them on a
    # clean panel and on a panel with one missing as-of close.
    # 1300 days: the training-panel floor inside live_target_weights is 10_000
    # rows, and the first ~252 days are feature warm-up.
    prices = make_panel(n_assets=40, n_days=1300, mode="noise", seed=3)
    _, preds = live.live_target_weights(prices, None, prices.attrs["sectors"], min_names=10)
    report = live.classify_asof_universe(prices, None)
    assert set(report["scored"]) == set(preds.index)

    holed = prices.copy()
    holed.iloc[-1, 0] = np.nan
    _, preds_holed = live.live_target_weights(
        holed, None, holed.attrs["sectors"], min_names=10
    )
    report_holed = live.classify_asof_universe(holed, None)
    assert set(report_holed["scored"]) == set(preds_holed.index)
    assert holed.columns[0] not in preds_holed.index
    assert any(
        d["ticker"] == holed.columns[0] and d["reason"] == "missing_close"
        for d in report_holed["dropped"]
    )


def test_the_october_shrink_holds_and_names_the_missing_closes():
    # 496 → 432 is the 2026-10-14 book. 432/496 = 0.87, under 0.95.
    dropped = [{"ticker": f"T{i:02d}", "reason": "missing_close"} for i in range(64)]
    decision = live.universe_hold_decision(
        432, {"dropped": dropped}, 496, prior_asof="2026-10-12"
    )
    assert decision["hold"] is True
    assert decision["n_missing_close"] == 64
    assert "496" in decision["reason"]
    # One name out of a hundred is not a sharp drop.
    small = live.universe_hold_decision(
        99, {"dropped": [{"ticker": "ZZZ", "reason": "missing_close"}]}, 100,
        prior_asof="2026-10-12",
    )
    assert small["hold"] is False


def test_warmup_names_do_not_trip_the_membership_gate():
    # Recent listings without 252 bars are expected. They are not the
    # silent shrink: the membership reference excludes them.
    dropped = [{"ticker": f"W{i}", "reason": "warmup", "n_history": 40} for i in range(30)]
    decision = live.universe_hold_decision(100, {"dropped": dropped}, None)
    assert decision["hold"] is False
    assert decision["n_eligible"] == 100
    assert decision["n_warmup"] == 30


def test_universe_hold_writes_the_names_and_sends_nothing(tmp_path):
    prices = _prices()
    gone = ["N00", "N01", "N02"]
    prices.loc[prices.index[-1], gone] = np.nan
    report = live.classify_asof_universe(prices, None)
    preds = _predictions_for(prices, report["scored"])
    # Prior cycle scored everyone. Three missing closes is 5/8 = 0.625.
    asof = str(prices.index[-1].date())
    prior = (prices.index[-1] - pd.Timedelta(days=1)).date().isoformat()
    pd.DataFrame({"pred_raw": range(8)}).to_csv(tmp_path / f"predictions_{prior}.csv")

    with pytest.raises(live.LiveCycleHeld, match="missing_close") as exc:
        live.apply_universe_gate(str(tmp_path), prices, None, preds)
    assert "N00" in str(exc.value)
    assert "No orders sent" in str(exc.value)
    assert list(tmp_path.glob("predictions_*.csv")) == [
        tmp_path / f"predictions_{prior}.csv"
    ]
    assert list(tmp_path.glob("weights_*.csv")) == []
    hold = json.loads((tmp_path / f"universe_hold_{asof}.json").read_text())
    assert hold["held"] is True and hold["orders_sent"] is False
    assert hold["predictions_logged"] is False
    reasons = {d["ticker"]: d["reason"] for d in hold["dropped"]}
    assert reasons["N00"] == "missing_close"
    assert hold["price_panel"]["asof_closes"] == 5
    assert "sha256" in hold["price_panel"]


def test_a_full_cross_section_is_not_held(tmp_path):
    prices = _prices()
    report = live.classify_asof_universe(prices, None)
    preds = _predictions_for(prices, report["scored"])
    prior = "2024-01-02"
    pd.DataFrame({"pred_raw": range(len(report["scored"]))}).to_csv(
        tmp_path / f"predictions_{prior}.csv"
    )
    record = live.apply_universe_gate(str(tmp_path), prices, None, preds)
    assert record["held"] is False
    assert list(tmp_path.glob("universe_hold_*.json")) == []


def test_session_gate_refuses_the_previous_close(tmp_path):
    prices = _prices(n_days=5)
    session = prices.index[-1].date() + dt.timedelta(days=1)
    with pytest.raises(live.LiveCycleHeld, match="write-once"):
        live.apply_session_gate(str(tmp_path), prices, session)
    hold = json.loads(
        (tmp_path / f"session_hold_{session.isoformat()}.json").read_text()
    )
    assert hold["orders_sent"] is False
    assert hold["predictions_logged"] is False
    assert hold["panel_last_bar"] == str(prices.index[-1].date())
    # The session that is actually in the panel is not a hold.
    live.apply_session_gate(str(tmp_path), prices, prices.index[-1].date())


def test_a_bar_after_the_session_is_not_scored_as_today():
    # 2026-10-16 and 2026-10-19: the download returned 641+ symbols, then
    # live_target_weights raised "only 0 tradable names" on prices.index[-1].
    # A row dated after the New York session, with a single print, z-scores
    # to nothing (one observation => std is NaN). The real session is the
    # previous row. Clipping restores it. The 50-name floor is not the lever;
    # this panel uses the test floor of 10 and still dies at 0 before the clip.
    prices = make_panel(n_assets=40, n_days=1300, mode="noise", seed=3)
    session = prices.index[-1].date()
    extra = prices.iloc[[-1]].copy()
    extra.index = pd.DatetimeIndex([prices.index[-1] + pd.offsets.BDay(1)])
    extra.iloc[0, :] = np.nan
    extra.iloc[0, 0] = float(prices.iloc[-1, 0])
    poisoned = pd.concat([prices, extra])
    poisoned.attrs = dict(prices.attrs)

    with pytest.raises(RuntimeError, match=r"only 0 tradable names today"):
        live.live_target_weights(
            poisoned, None, prices.attrs["sectors"], min_names=10
        )

    clipped, n_dropped = live.clip_prices_to_session(poisoned, session)
    assert n_dropped == 1
    assert clipped.index[-1] == prices.index[-1]
    assert clipped.attrs.get("sectors") == prices.attrs["sectors"]
    _, preds = live.live_target_weights(
        clipped, None, prices.attrs["sectors"], min_names=10
    )
    assert len(preds) >= 10
    assert len(preds) > 1


def test_an_empty_session_row_is_not_replaced_by_the_previous_close():
    # The session row itself stays, even with one print. Scoring yesterday
    # would write today's log from a stale close and collide with write-once.
    prices = make_panel(n_assets=40, n_days=1300, mode="noise", seed=3)
    session = prices.index[-1].date()
    holed = prices.copy()
    holed.iloc[-1, :] = np.nan
    holed.iloc[-1, 0] = float(prices.iloc[-2, 0])
    holed.attrs = dict(prices.attrs)

    clipped, n_dropped = live.clip_prices_to_session(holed, session)
    assert n_dropped == 0
    assert len(clipped) == len(holed)
    assert clipped.index[-1] == holed.index[-1]
    with pytest.raises(RuntimeError, match=r"only 0 tradable names today"):
        live.live_target_weights(
            clipped, None, holed.attrs["sectors"], min_names=10
        )


def test_clip_reads_a_tz_aware_stamp_in_new_york():
    # 00:30 UTC is still the previous evening in New York. A stamp that is
    # already tz-aware belongs to that evening, not to the UTC calendar date.
    # A naive date is whatever the loader already normalized it to.
    idx = pd.DatetimeIndex([
        "2026-10-16 16:00",
        "2026-10-17 00:30",
    ]).tz_localize("UTC")
    prices = pd.DataFrame({"AAA": [10.0, 11.0]}, index=idx)
    clipped, n_dropped = live.clip_prices_to_session(prices, dt.date(2026, 10, 16))
    assert n_dropped == 0 and len(clipped) == 2

    naive = pd.DataFrame(
        {"AAA": [10.0, np.nan]},
        index=pd.to_datetime(["2026-10-16", "2026-10-17"]),
    )
    clipped_naive, n_naive = live.clip_prices_to_session(naive, dt.date(2026, 10, 16))
    assert n_naive == 1
    assert list(clipped_naive.index) == list(pd.to_datetime(["2026-10-16"]))

    future_only = naive.iloc[[1]]
    empty, n_all = live.clip_prices_to_session(future_only, dt.date(2026, 10, 16))
    assert n_all == 1 and empty.empty


def test_panel_fingerprint_changes_when_the_asof_close_changes():
    prices = _prices(n_days=5)
    a = live.price_panel_fingerprint(prices)
    other = prices.copy()
    other.iloc[-1, 0] *= 1.01
    b = live.price_panel_fingerprint(other)
    assert a["sha256"] != b["sha256"]
    assert a["n_cols"] == b["n_cols"]
    same = live.price_panel_fingerprint(prices.copy())
    assert same["sha256"] == a["sha256"]


def test_ny_session_before_the_close_is_the_previous_session():
    # 2026-12-09: GitHub started the 22:30 UTC cron at 07:01 UTC Wednesday,
    # 02:01 EST. Wednesday's session had not opened; Tuesday's had closed
    # and was never recorded. The old calendar-date rule held the cycle.
    delayed = dt.datetime(2026, 12, 9, 7, 1, tzinfo=dt.timezone.utc)
    assert live.ny_session_date(delayed) == dt.date(2026, 12, 8)
    # Wednesday mid-session (15:00 EST): Wednesday's close does not exist yet.
    intraday = dt.datetime(2026, 12, 9, 20, 0, tzinfo=dt.timezone.utc)
    assert live.ny_session_date(intraday) == dt.date(2026, 12, 8)
    # Wednesday 16:30 EST: the close has printed.
    after_close = dt.datetime(2026, 12, 9, 21, 30, tzinfo=dt.timezone.utc)
    assert live.ny_session_date(after_close) == dt.date(2026, 12, 9)


def test_ny_session_on_weekends_and_monday_morning_is_friday():
    friday_late = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)  # Sat 02:00
    sunday = dt.datetime(2026, 12, 13, 18, 0, tzinfo=dt.timezone.utc)
    monday_early = dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.timezone.utc)  # 07:00
    for now in (friday_late, sunday, monday_early):
        assert live.ny_session_date(now) == dt.date(2026, 12, 11)


def test_already_recorded_session_is_a_no_op(tmp_path, monkeypatch):
    # A repeated or late trigger for a recorded session must return before
    # any network call, not crash the nightly job on the write-once guard.
    session = dt.date(2026, 12, 8)
    (tmp_path / "predictions_2026-12-08.csv").write_text("ticker,pred_raw\n")
    (tmp_path / "weights_2026-12-08.csv").write_text("ticker,weight\n")
    monkeypatch.setattr(live, "ny_session_date", lambda now=None: session)

    from quantlab import universe as univ

    def _no_network(*a, **k):
        raise AssertionError("a recorded session must not download anything")

    monkeypatch.setattr(univ, "fetch_sp500_tables", _no_network)
    out = live.run_daily(out_dir=str(tmp_path), submit=False)
    assert out["already_recorded"] == [
        "predictions_2026-12-08.csv", "weights_2026-12-08.csv"
    ]
    assert out["submitted"] is False
    assert sorted(os.listdir(tmp_path)) == [
        "predictions_2026-12-08.csv", "weights_2026-12-08.csv"
    ]


# --- Empty session row: retry the download once, then hold with counts ---
# Dec 15 and Dec 17, 2026: Yahoo returned 647/825 symbols but the session
# row had nothing scoreable, and the cycle died with "only 0 tradable names".


class _StopAfterCheck(Exception):
    pass


def _patch_cycle(monkeypatch, panels, session=dt.date(2026, 12, 17)):
    from quantlab import data as qdata
    from quantlab import universe as univ

    calls = []
    current = pd.DataFrame({"Symbol": [f"N{i:02d}" for i in range(60)]})

    def fake_load(*args, refresh=False, **kwargs):
        calls.append(refresh)
        return panels[len(calls) - 1].copy()

    monkeypatch.setattr(live, "ny_session_date", lambda now=None: session)
    monkeypatch.setattr(univ, "fetch_sp500_tables", lambda cache_dir=None: (current, None))
    monkeypatch.setattr(univ, "build_membership_intervals", lambda *a, **k: None)
    monkeypatch.setattr(univ, "all_members_in_window", lambda intervals: list(current["Symbol"]))
    monkeypatch.setattr(
        univ, "membership_mask",
        lambda idx, cols, intervals: pd.DataFrame(True, index=idx, columns=cols),
    )
    monkeypatch.setattr(univ, "sector_map", lambda cur, tickers: {})
    monkeypatch.setattr(live, "live_min_symbols", lambda n: 1)
    monkeypatch.setattr(qdata, "load_prices", fake_load)
    monkeypatch.setattr(live.time, "sleep", lambda s: None)

    def stop(*a, **k):
        raise _StopAfterCheck

    monkeypatch.setattr(live, "live_target_weights", stop)
    return calls


def _session_panel(
    empty_row: bool, session=dt.date(2026, 12, 17), thin_row_back: int | None = None
) -> pd.DataFrame:
    """300 sessions of a seeded random walk: enough history for every feature."""
    idx = pd.bdate_range(end=pd.Timestamp(session), periods=300)
    rng = np.random.default_rng(7)
    steps = rng.normal(0.0, 0.01, size=(len(idx), 60))
    px = pd.DataFrame(
        100.0 * np.exp(np.cumsum(steps, axis=0)),
        index=idx,
        columns=[f"N{i:02d}" for i in range(60)],
    )
    if empty_row:
        px.iloc[-1] = np.nan
    if thin_row_back is not None:
        # A vendor row inside the trailing year with only two closes.
        px.iloc[-thin_row_back, 2:] = np.nan
    return px


def test_empty_session_row_twice_holds_with_counts(tmp_path, monkeypatch):
    calls = _patch_cycle(monkeypatch, [_session_panel(True), _session_panel(True)])
    with pytest.raises(live.LiveCycleHeld, match="scores 0 names"):
        live.run_daily(out_dir=str(tmp_path), submit=False)
    assert calls == [False, True]  # second download bypasses the cache
    hold = json.loads((tmp_path / "session_hold_2026-12-17.json").read_text())
    row = hold["session_row"]
    assert (row["row_date"], row["n_closes"], row["n_members"]) == ("2026-12-17", 0, 60)
    assert row["n_member_closes"] == 0 and row["n_scoreable"] == 0
    assert row["last_rows"]["2026-12-17"] == 0
    assert hold["predictions_logged"] is False and hold["orders_sent"] is False
    assert not any(f.startswith(("predictions_", "weights_")) for f in os.listdir(tmp_path))


def test_empty_session_row_recovers_on_second_download(tmp_path, monkeypatch):
    calls = _patch_cycle(monkeypatch, [_session_panel(True), _session_panel(False)])
    with pytest.raises(_StopAfterCheck):  # reached scoring with the refreshed panel
        live.run_daily(out_dir=str(tmp_path), submit=False)
    assert calls == [False, True]
    assert not (tmp_path / "session_hold_2026-12-17.json").exists()


def test_full_session_row_downloads_once(tmp_path, monkeypatch):
    calls = _patch_cycle(monkeypatch, [_session_panel(False)])
    with pytest.raises(_StopAfterCheck):
        live.run_daily(out_dir=str(tmp_path), submit=False)
    assert calls == [False]


def test_thin_trailing_row_empties_a_full_session_row(tmp_path, monkeypatch):
    # Every member has today's close, yet nothing scores: one thin row 40
    # sessions back breaks the 63-day vol window for 58 of 60 names.
    thin = _session_panel(False, thin_row_back=40)
    calls = _patch_cycle(monkeypatch, [thin, thin])
    with pytest.raises(live.LiveCycleHeld, match="1 thin trailing rows"):
        live.run_daily(out_dir=str(tmp_path), submit=False)
    assert calls == [False, True]
    row = json.loads((tmp_path / "session_hold_2026-12-17.json").read_text())["session_row"]
    assert row["n_member_closes"] == 60
    assert row["n_scoreable"] == 2
    assert row["feature_finite"]["vol_3m"] == 2
    assert row["feature_finite"]["rev_1m"] == 60
    thin_date = str(thin.index[-40].date())
    assert row["thin_rows"] == {thin_date: 2}


def test_partial_session_row_downloads_again(tmp_path, monkeypatch):
    partial = _session_panel(False)
    partial.iloc[-1, :10] = np.nan  # 50 of 60 closes: a chunk missed the session bar
    calls = _patch_cycle(monkeypatch, [partial, _session_panel(False)])
    with pytest.raises(_StopAfterCheck):  # full row on the retry reaches scoring
        live.run_daily(out_dir=str(tmp_path), submit=False)
    assert calls == [False, True]
    assert not (tmp_path / "session_hold_2026-12-17.json").exists()


def test_partial_session_row_twice_goes_on_to_the_universe_gate(tmp_path, monkeypatch):
    partial = _session_panel(False)
    partial.iloc[-1, :10] = np.nan
    calls = _patch_cycle(monkeypatch, [partial, partial])
    with pytest.raises(_StopAfterCheck):  # 50 scoreable: no empty-row hold
        live.run_daily(out_dir=str(tmp_path), submit=False)
    assert calls == [False, True]
    assert not (tmp_path / "session_hold_2026-12-17.json").exists()


def test_session_row_counts_respects_membership():
    px = _session_panel(False)
    mask = pd.DataFrame(True, index=px.index, columns=px.columns)
    mask.iloc[-1, :55] = False
    px.iloc[-1, 58:] = np.nan
    row = live.session_row_counts(px, mask)
    assert (row["n_closes"], row["n_members"], row["n_member_closes"]) == (58, 5, 3)
    assert row["n_member_closes_prev_row"] == 60
    assert row["n_scoreable"] == 3
    assert row["thin_rows"] == {"2026-12-17": 3}  # the session row itself is thin


def test_empty_row_retry_seconds_env(monkeypatch):
    monkeypatch.delenv(live.EMPTY_ROW_RETRY_ENV, raising=False)
    assert live.empty_row_retry_seconds() == live.EMPTY_ROW_RETRY_SECONDS
    monkeypatch.setenv(live.EMPTY_ROW_RETRY_ENV, "0")
    assert live.empty_row_retry_seconds() == 0.0
    monkeypatch.setenv(live.EMPTY_ROW_RETRY_ENV, "junk")
    assert live.empty_row_retry_seconds() == live.EMPTY_ROW_RETRY_SECONDS
