"""Live paper-trading: turn today's predictions into Alpaca paper orders.

Why live paper trading when the backtest verdict was "no defensible edge"?
Because the live IC vs backtest IC comparison is the ultimate out-of-sample
test of the *pipeline* (and of the null result itself), and because running
research infrastructure against a real broker API for weeks is evidence of
engineering most candidates never produce. This is monitoring infrastructure
demonstrated on the best available config -- the write-up will say exactly
that.

Discipline carried over from the backtest, stated explicitly:
- The model trains only on rows whose labels are FULLY REALIZED today
  (dates <= today - horizon). Training on partial labels would quietly use
  prices that don't exist yet.
- Predictions are logged to disk BEFORE any order is sent: the prediction
  record is the primary artifact (it cannot be revised), orders are side
  effects.
- Orders are integer-share, dollar-neutral-ish (rounding breaks exactness;
  the residual is reported, not hidden), and capped per-name.
- Paper endpoint only. The client accepts a base URL only when it is
  https and its hostname is exactly paper-api.alpaca.markets (optional
  /v2 path). A substring match is not a guard: ``?paper`` and
  ``paper.evil.example`` both contain the letters and both are refused.
- Order submission is paused unless ``QR_SUBMIT_ORDERS`` is explicitly
  turned on (or the CLI is passed ``--submit-orders``). A paused cycle
  still logs predictions; the summary says ``orders_status=paused`` so
  later P&L does not treat the unsent target as a rebalance.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from quantlab import backtest, features, risk
from quantlab.env import load_env
from quantlab.models import make_model

HORIZON = 21  # must match the research config being monitored

# Rows of (date, ticker) with a fully realized label required before a live
# fit. The offline replay imports this so the two cannot drift. A thinner
# panel is not the cross-section this book was specified on.
MIN_TRAIN_ROWS = 10_000

# Longest feature lookback (mom_12_1, pct_52w_high). A name with fewer
# finite bars before the as-of date cannot have those features; that is
# warm-up, not a missing close.
WARMUP_BARS = 252
# Hold the cycle (no orders, no prediction log) when the scored
# cross-section falls below this fraction of the prior cycle, or of the
# members who should have been scoreable today. 64 names dropped on
# 2026-10-14 (496 → 432, fraction 0.87) and the book traded anyway.
UNIVERSE_MIN_FRAC = 0.95
# load_prices start for the live panel. Also the token the revision
# monitor uses to recognize this panel in an old, unmarked cache dir.
LIVE_PRICE_START = "2018-01-01"
# The download asks for every member since 2010, including names the
# vendor cannot price. The floor is a fraction of *today's* index, not
# of that longer list: a panel thinner than the current membership is
# not the cross-section we think we are about to score. This does not
# catch a missing as-of bar — those names are still columns. The
# universe gate does.
LIVE_MIN_SYMBOL_FRAC = 0.90

_PRED_NAME = re.compile(r"predictions_(\d{4}-\d{2}-\d{2})\.csv$")


class LiveCycleHeld(RuntimeError):
    """The cycle stopped before any order and before the prediction log.

    A held cycle must not write ``predictions_`` / ``weights_`` (those are
    the write-once IC record) and must not call the broker. The diagnostic
    JSON under ``results/live/`` is the explanation.
    """


# New York wall-clock time after which a weekday's closing bar counts as
# available: the 16:00 close plus a margin for the vendor to post the
# final print. Before this time the latest *completed* session is the
# previous weekday.
SESSION_CLOSE_READY = dt.time(16, 30)

# live_target_weights' floor. A session row with fewer member closes than
# this cannot be scored, so the cycle retries the download once and then holds.
SESSION_ROW_MIN_NAMES = 50
EMPTY_ROW_RETRY_ENV = "QR_EMPTY_ROW_RETRY_SECONDS"
EMPTY_ROW_RETRY_SECONDS = 300.0
# A session row with fewer member closes than this share of the previous
# row's is partial: some download chunks came back without the session bar
# (2026-12-23: 73 members, ABNB through GOOG, had no close; the universe
# gate held the cycle). Worth one more download before the gate decides.
PARTIAL_ROW_FRAC = 0.95


def empty_row_retry_seconds() -> float:
    """Pause before the second download (``QR_EMPTY_ROW_RETRY_SECONDS``)."""
    raw = os.environ.get(EMPTY_ROW_RETRY_ENV, "").strip()
    if not raw:
        return EMPTY_ROW_RETRY_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return EMPTY_ROW_RETRY_SECONDS
    return max(0.0, value)


def session_row_counts(prices: pd.DataFrame, member_mask: pd.DataFrame) -> dict:
    """What the session (last) row can score, and why not when it can't.

    ``n_scoreable`` is what ``live_target_weights`` will see: members whose
    five features are all finite on the last row. A missing close is only
    one way to get zero. A thin vendor row anywhere in the trailing year
    does it too: ``vol_3m`` and ``pct_52w_high`` are rolling windows, so a
    row where most names have no close turns those features NaN for every
    such name for up to 252 sessions. ``thin_rows`` lists trailing-year
    rows whose member-close count is under half the median, and
    ``feature_finite`` says which feature emptied the row.
    """
    last = prices.index[-1]
    has_close = prices.iloc[-1].notna()
    members = (
        member_mask.loc[last].reindex(prices.columns).fillna(False).astype(bool)
        if last in member_mask.index
        else pd.Series(False, index=prices.columns)
    )
    feats = features.build_features(prices, member_mask=member_mask)
    finite = {
        name: f.loc[last].reindex(prices.columns).notna() & members
        for name, f in feats.items()
    }
    scoreable = members.copy()
    for ok in finite.values():
        scoreable &= ok

    window = prices.iloc[-(features.TRADING_DAYS + 1):]
    mask = member_mask.reindex(index=window.index, columns=window.columns)
    per_row = (window.notna() & mask.fillna(False).astype(bool)).sum(axis=1)
    median = float(per_row.median()) if len(per_row) else 0.0
    thin = per_row[per_row < 0.5 * median]
    if len(prices.index) > 1 and prices.index[-2] in member_mask.index:
        prev = prices.index[-2]
        prev_members = (
            member_mask.loc[prev].reindex(prices.columns).fillna(False).astype(bool)
        )
        n_prev = int((prices.iloc[-2].notna() & prev_members).sum())
    else:
        n_prev = 0
    return {
        "row_date": str(pd.Timestamp(last).date()),
        "n_member_closes_prev_row": n_prev,
        "n_closes": int(has_close.sum()),
        "n_members": int(members.sum()),
        "n_member_closes": int((has_close & members).sum()),
        "n_scoreable": int(scoreable.sum()),
        "feature_finite": {name: int(ok.sum()) for name, ok in finite.items()},
        "trailing_member_closes_median": median,
        "thin_rows": {str(pd.Timestamp(d).date()): int(n) for d, n in thin.items()},
        "last_rows": {
            str(pd.Timestamp(d).date()): int(n) for d, n in per_row.iloc[-5:].items()
        },
    }


def ny_session_date(now: dt.datetime | None = None) -> dt.date:
    """The most recent New York weekday session whose close has passed.

    The runner clock is UTC. After midnight UTC it is still the previous
    evening in New York (EDT is UTC−4, EST is UTC−5), so a delayed cycle
    that starts at 00:30 UTC belongs to the session that just closed.
    Keying the price cache on the UTC date put that run in the next day's
    directory. The following night's on-time run then shared the directory,
    could be served the previous session's panel (mtime under one day),
    and collided with the write-once record of that session.

    The New York *calendar* date is not enough either (fixed 2026-12-09).
    GitHub started the 22:30 UTC cron as late as 07:00 UTC the next
    morning, which is 02:00 in New York: the calendar date is already the
    next day, its session has not opened, and the session gate held the
    cycle (``session_hold_2026-12-08`` and ``-09``) although the session
    that had just closed was never recorded. A session only exists once
    its close has printed, so before ``SESSION_CLOSE_READY`` on a weekday,
    and on any Saturday or Sunday, the session is the previous weekday.

    NYSE holidays are not modelled (no calendar dependency). A holiday
    resolves to itself, finds no bar, and the session gate holds, as
    before: there is no new close to record.
    """
    if now is None:
        now = dt.datetime.now(dt.timezone.utc)
    elif now.tzinfo is None:
        raise ValueError("ny_session_date requires a timezone-aware datetime")
    ny = now.astimezone(ZoneInfo("America/New_York"))
    day = ny.date()
    if day.weekday() < 5 and ny.time() >= SESSION_CLOSE_READY:
        return day
    day -= dt.timedelta(days=1)
    while day.weekday() >= 5:
        day -= dt.timedelta(days=1)
    return day


def live_cache_dir(now: dt.datetime | None = None, root: str = "data_cache") -> str:
    """``data_cache/live_{New York session date}``."""
    return os.path.join(root, f"live_{ny_session_date(now).isoformat()}")


def live_min_symbols(n_current: int) -> int:
    """Download floor for the live cycle.

    ``n_current`` is today's index membership, not every historical member.
    Dead names in the 2010-onward request often have no vendor history, so
    a floor against that longer list would fail a healthy download.
    """
    return max(1, int(LIVE_MIN_SYMBOL_FRAC * n_current))


def price_panel_fingerprint(prices: pd.DataFrame) -> dict:
    """Digest of the panel this cycle saw.

    The parquet cache is not committed, and ``attrs`` do not survive it.
    The summary has to be enough to tell two downloads of the same names
    apart later. NaNs are canonicalized to 0 before hashing so a missing
    print is part of the digest rather than a platform-dependent payload.
    """
    ordered = prices.sort_index().sort_index(axis=1)
    vals = ordered.to_numpy(dtype=np.float64, copy=True)
    np.nan_to_num(vals, copy=False, nan=0.0)
    last = ordered.index[-1]
    return {
        "n_rows": int(ordered.shape[0]),
        "n_cols": int(ordered.shape[1]),
        "first": str(pd.Timestamp(ordered.index[0]).date()),
        "last": str(pd.Timestamp(last).date()),
        "asof_closes": int(ordered.loc[last].notna().sum()),
        "sha256": hashlib.sha256(vals.tobytes()).hexdigest(),
    }


def _cell(prices: pd.DataFrame, today, ticker: str):
    value = prices.loc[today, ticker]
    if isinstance(value, pd.Series):
        value = value.iloc[-1]
    return value


def classify_asof_universe(
    prices: pd.DataFrame,
    member_mask: pd.DataFrame | None,
    *,
    warmup_bars: int = WARMUP_BARS,
) -> dict:
    """Why each as-of index member is scored or dropped.

    ``live_target_weights`` keeps a name only when every feature on the
    as-of row is finite (``DataFrame.dropna``). One missing close is
    enough to drop the name, and nothing else was counting those drops.
    This classifier explains that row. It does not decide the book.

    Point-in-time: features are ``features.build_features``, which reads
    prices at or before the as-of date only. Reasons, first match wins:

    - ``missing_from_panel``: an as-of member with no price column
    - ``missing_close``: the as-of bar itself is missing (the 2026-10-14
      failure mode — the name has history, just not tonight's print)
    - ``warmup``: the as-of close exists but fewer than ``warmup_bars``
      finite prices precede it, so the 12-1 / 52-week features cannot exist
    - ``feature_gap``: close and history exist, but some feature is NaN
      (an interior hole)
    """
    today = prices.index[-1]
    feats = features.build_features(prices, member_mask=member_mask)
    if member_mask is not None:
        flags = member_mask.loc[today]
        if isinstance(flags, pd.DataFrame):
            flags = flags.iloc[-1]
        members = [t for t in flags.index if bool(flags[t])]
    else:
        members = list(prices.columns)

    scored: list[str] = []
    dropped: list[dict] = []
    for ticker in members:
        if ticker not in prices.columns:
            dropped.append({"ticker": ticker, "reason": "missing_from_panel"})
            continue
        px = _cell(prices, today, ticker)
        if not np.isfinite(px):
            dropped.append({"ticker": ticker, "reason": "missing_close"})
            continue
        hist = prices[ticker].loc[:today]
        if isinstance(hist, pd.DataFrame):
            hist = hist.iloc[:, 0]
        n_hist = int(hist.iloc[:-1].notna().sum()) if len(hist) else 0
        if n_hist < warmup_bars:
            dropped.append({"ticker": ticker, "reason": "warmup", "n_history": n_hist})
            continue
        missing = []
        for name, frame in feats.items():
            if ticker not in frame.columns or not np.isfinite(_cell(frame, today, ticker)):
                missing.append(name)
        if missing:
            dropped.append(
                {"ticker": ticker, "reason": "feature_gap", "missing_features": missing}
            )
            continue
        scored.append(ticker)
    return {
        "asof": str(pd.Timestamp(today).date()),
        "scored": scored,
        "dropped": dropped,
    }


def prior_prediction_count(out_dir: str, asof: str) -> tuple[str | None, int | None]:
    """(date, row count) of the latest predictions log strictly before ``asof``."""
    if not os.path.isdir(out_dir):
        return None, None
    best: str | None = None
    for fn in os.listdir(out_dir):
        m = _PRED_NAME.fullmatch(fn)
        if m and m.group(1) < asof and (best is None or m.group(1) > best):
            best = m.group(1)
    if best is None:
        return None, None
    path = os.path.join(out_dir, f"predictions_{best}.csv")
    with open(path) as fh:
        n = max(sum(1 for _ in fh) - 1, 0)
    return best, n


def universe_hold_decision(
    n_scored: int,
    report: dict,
    prior_n: int | None,
    *,
    prior_asof: str | None = None,
    min_frac: float = UNIVERSE_MIN_FRAC,
    scored_names: set[str] | None = None,
) -> dict:
    """Whether the scored cross-section shrank enough to hold the cycle.

    Reference 1, when a prior prediction log exists: that cycle's name
    count. Reference 2, always: members who should have been scoreable
    today (scored + missing close + feature gap). Warm-up and names the
    vendor has no history for are excluded from reference 2, because they
    are not a silent shrink of a previously traded book.

    A disagreement between this classifier and the model's ``dropna`` row
    also holds. Trading an unexplained cross-section is the failure mode
    this gate exists to stop.
    """
    counts: dict[str, int] = {}
    for row in report["dropped"]:
        counts[row["reason"]] = counts.get(row["reason"], 0) + 1
    n_missing_close = counts.get("missing_close", 0)
    n_gap = counts.get("feature_gap", 0)
    n_warm = counts.get("warmup", 0)
    n_absent = counts.get("missing_from_panel", 0)
    eligible = n_scored + n_missing_close + n_gap
    reasons: list[str] = []
    if scored_names is not None and set(report["scored"]) != set(scored_names):
        reasons.append(
            "classifier scored names disagree with the model's dropna row; "
            "holding rather than trading an unexplained cross-section"
        )
    if prior_n is not None and n_scored < min_frac * prior_n:
        reasons.append(
            f"scored {n_scored} < {min_frac:.0%} of prior cycle "
            f"{prior_asof or '?'} ({prior_n} names)"
        )
    if eligible and n_scored < min_frac * eligible:
        reasons.append(
            f"scored {n_scored} < {min_frac:.0%} of scoreable members "
            f"({eligible} = scored + {n_missing_close} missing_close + "
            f"{n_gap} feature_gap; {n_warm} warmup and {n_absent} "
            "missing_from_panel excluded)"
        )
    return {
        "hold": bool(reasons),
        "reason": "; ".join(reasons),
        "n_scored": int(n_scored),
        "n_prior": None if prior_n is None else int(prior_n),
        "prior_asof": prior_asof,
        "n_eligible": int(eligible),
        "n_missing_close": n_missing_close,
        "n_feature_gap": n_gap,
        "n_warmup": n_warm,
        "n_missing_from_panel": n_absent,
        "min_frac": min_frac,
    }


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def _download_report_dict(prices: pd.DataFrame) -> dict | None:
    report = prices.attrs.get("download_report")
    if report is None:
        return None
    if hasattr(report, "as_dict"):
        return report.as_dict()
    return None


def _dropped_detail(report: dict, decision: dict) -> str:
    """One log line: the decision, then the names, capped so a traceback fits."""
    parts = [decision["reason"]] if decision["reason"] else []
    for reason, limit in (("missing_close", 40), ("feature_gap", 20)):
        names = [d["ticker"] for d in report["dropped"] if d["reason"] == reason]
        if not names:
            continue
        shown = ", ".join(names[:limit])
        extra = f", ... (+{len(names) - limit} more)" if len(names) > limit else ""
        parts.append(f"{reason}: {shown}{extra}")
    parts.append("No orders sent; predictions were not logged.")
    return ". ".join(parts)


def _bar_calendar_dates(index: pd.Index) -> pd.DatetimeIndex:
    """Calendar date of each bar.

    A tz-aware stamp is read in America/New_York. Naive stamps are the
    loader's dates: ``_normalize_frame`` already converted them to UTC and
    took the calendar day, so a late-evening Eastern print can already sit
    on the next UTC date. That next date is what the clip below removes.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(index, errors="coerce"))
    if dates.tz is not None:
        dates = dates.tz_convert("America/New_York").tz_localize(None)
    return pd.DatetimeIndex(dates.normalize())


def clip_prices_to_session(
    prices: pd.DataFrame, session: dt.date
) -> tuple[pd.DataFrame, int]:
    """Drop bars dated strictly after the New York session.

    ``live_target_weights`` scores ``prices.index[-1]``. A vendor row dated
    the next UTC morning, or the weekend, with fewer than two member closes
    becomes that row: history still trains (the label cutoff is earlier),
    and the as-of cross-section z-scores to nothing — ``only 0 tradable
    names``. One finite name is not enough: cross-sectional ``std`` with
    ``ddof=1`` is NaN, so every feature on that date is NaN.

    The session's own row is kept even when it is empty. Replacing it with
    the previous close would write today's prediction log from yesterday's
    prices and collide with that session's write-once record. Returns
    ``(panel, n_bars_dropped)``. Attributes (the download report) are kept.
    """
    if prices.empty:
        return prices, 0
    dates = _bar_calendar_dates(prices.index)
    session_ts = pd.Timestamp(session).normalize()
    keep = dates <= session_ts
    n_dropped = int((~keep).sum())
    if n_dropped == 0:
        return prices, 0
    clipped = prices.loc[np.asarray(keep)].copy()
    clipped.attrs = dict(prices.attrs)
    return clipped, n_dropped


def apply_session_gate(out_dir: str, prices: pd.DataFrame, session: dt.date) -> None:
    """Hold when the panel does not contain the New York session.

    Writing a record under the panel's last date would either collide
    with that session's write-once files or silently re-trade yesterday's
    close. A market holiday fails here on purpose: there is no new bar,
    and the previous session's record already exists.
    """
    last = pd.Timestamp(prices.index[-1]).date()
    if last >= session:
        return
    payload = {
        "expected_session": session.isoformat(),
        "panel_last_bar": str(last),
        "held": True,
        "orders_sent": False,
        "predictions_logged": False,
        "price_panel": price_panel_fingerprint(prices),
        "download_report": _download_report_dict(prices),
        "reason": (
            f"price panel ends {last}, before the New York session "
            f"{session.isoformat()}. Refusing to reuse that bar: it would "
            "collide with the write-once record or trade the previous close."
        ),
    }
    path = os.path.join(out_dir, f"session_hold_{session.isoformat()}.json")
    _write_json(path, payload)
    raise LiveCycleHeld(payload["reason"])


def apply_universe_gate(
    out_dir: str,
    prices: pd.DataFrame,
    member_mask: pd.DataFrame | None,
    predictions: pd.DataFrame,
) -> dict:
    """Hold when the scored cross-section dropped sharply.

    Returns the decision record on a pass (the caller stores it on the
    summary). On a hold, writes ``universe_hold_{asof}.json`` with every
    dropped name and reason, then raises ``LiveCycleHeld`` before the
    prediction log and before any order.
    """
    report = classify_asof_universe(prices, member_mask)
    asof = str(prices.index[-1].date())
    prior_asof, prior_n = prior_prediction_count(out_dir, asof)
    decision = universe_hold_decision(
        len(predictions),
        report,
        prior_n,
        prior_asof=prior_asof,
        scored_names=set(predictions.index),
    )
    record = {
        "asof": asof,
        "held": decision["hold"],
        "orders_sent": False,
        **{k: decision[k] for k in (
            "n_scored", "n_prior", "prior_asof", "n_eligible",
            "n_missing_close", "n_feature_gap", "n_warmup",
            "n_missing_from_panel", "min_frac", "reason",
        )},
        "dropped": report["dropped"],
        "price_panel": price_panel_fingerprint(prices),
        "download_report": _download_report_dict(prices),
    }
    if decision["hold"]:
        record["predictions_logged"] = False
        path = os.path.join(out_dir, f"universe_hold_{asof}.json")
        _write_json(path, record)
        raise LiveCycleHeld(_dropped_detail(report, decision))
    return record


# Operational switch for the nightly job. Unset, empty, or a falsy value
# pauses broker submission. Only an explicit truthy value re-enables it.
# Default-paused is deliberate: a missing env var must not start sending
# orders again after this was turned off.
SUBMIT_ORDERS_ENV = "QR_SUBMIT_ORDERS"
_SUBMIT_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SUBMIT_FALSY = frozenset({"0", "false", "no", "off", ""})
PAUSED_ORDERS_NOTE = (
    "ORDERS PAUSED: broker submission skipped. Predictions and weights "
    "were logged; no order was sent. Re-enable paper submission with "
    "QR_SUBMIT_ORDERS=1 or --submit-orders."
)


def resolve_orders_status(submit: bool, env_value: str | None) -> str:
    """Decide what this cycle does with the broker.

    Returns ``"dry_run"``, ``"paused"``, or ``"submit"``.

    ``submit=False`` is the explicit dry-run (local rehearsal). It is not
    the operational pause: the record is marked ``dry_run`` so a later
    reader can tell a one-off rehearsal from a halted live book.

    ``submit=True`` is what the nightly job asks for. Submission then
    happens only when ``QR_SUBMIT_ORDERS`` is an explicit truthy value.
    Unset or falsy pauses. An unrecognized value raises rather than
    guessing — a typo must not silently resume trading.
    """
    if not submit:
        return "dry_run"
    raw = "" if env_value is None else str(env_value).strip().lower()
    if raw in _SUBMIT_TRUTHY:
        return "submit"
    if raw in _SUBMIT_FALSY:
        return "paused"
    raise ValueError(
        f"{SUBMIT_ORDERS_ENV}={env_value!r} is not a recognized switch. "
        "Use 1 to submit paper orders or 0 to keep them paused."
    )


def submission_inputs(dry_run: bool, submit_orders: bool) -> tuple[bool, str | None]:
    """Map CLI flags onto ``run_daily(submit=...)`` plus an env override.

    ``--submit-orders`` re-enables submission for this process even if
    the environment says paused, by returning an override of ``"1"``.
    ``--dry-run`` passes ``submit=False``, which wins over a truthy env
    var. The two flags together are an error. With neither flag, the
    env var is left alone and ``run_daily`` applies the default (paused).
    """
    if dry_run and submit_orders:
        raise ValueError("pass only one of --dry-run and --submit-orders")
    if dry_run:
        return False, None
    if submit_orders:
        return True, "1"
    return True, None


# ---------------------------------------------------------------------------
# Pure logic (tested offline)
# ---------------------------------------------------------------------------

def live_target_weights(
    prices: pd.DataFrame,
    member_mask: pd.DataFrame | None,
    sectors: dict[str, str],
    model_name: str = "ridge",
    horizon: int = HORIZON,
    quantile: float = 0.1,
    min_names: int = 50,
) -> tuple[pd.Series, pd.DataFrame]:
    """Fit on fully-labeled history, predict today's cross-section, build
    decile weights with sector demean + beta projection (the trial-#5-style
    construction).

    Returns ``(weights, predictions)`` for the LAST date in ``prices``:
    weights drive orders; predictions (columns ``pred_raw``,
    ``pred_sector_neutral`` and ``baseline_mom_12_1``, indexed by ticker)
    are the IC-bearing artifact. The backtest's ``mean_rank_ic`` is computed
    on PRE-demean predictions, so live IC must be measured on ``pred_raw``
    to be comparable; the neutralized column documents what actually drove
    the book.

    ``baseline_mom_12_1`` is the live experiment's CONTROL ARM: the raw
    12-1 momentum feature (the law-#5 baseline) logged on the same names
    the same day. If the model's live IC degrades vs backtest, the
    baseline's own live-vs-backtest gap tells us whether the model decayed
    or the period was hostile to everything. Z-scoring is monotone within a
    date, so its rank IC is identical to the backtest baseline's. No orders
    are ever sent for it — shadow-logged only, so it cannot leak anywhere.
    """
    feats = features.build_features(prices, member_mask=member_mask)
    labels = features.build_labels(
        prices, horizon=horizon, residualize=True, member_mask=member_mask
    )
    panel = features.stack_panel(feats, labels)

    today = prices.index[-1]
    cutoff = prices.index[-(horizon + 1)]  # last date with a complete label
    train = panel[panel.index.get_level_values("date") <= cutoff]
    if len(train) < MIN_TRAIN_ROWS:
        raise RuntimeError(f"training panel too small ({len(train)} rows)")

    feature_cols = [c for c in train.columns if c != "label"]
    model = make_model(model_name)
    model.fit(train[feature_cols].to_numpy(), train["label"].to_numpy())

    # Today's feature row: build directly from the feature frames (the panel
    # drops today because its label is NaN -- by design).
    row = pd.DataFrame({n: f.loc[today] for n, f in feats.items()}).dropna()
    if member_mask is not None:
        row = row[member_mask.loc[today].reindex(row.index).fillna(False)]
    if len(row) < min_names:
        raise RuntimeError(f"only {len(row)} tradable names today (< {min_names})")

    raw = pd.Series(model.predict(row[feature_cols].to_numpy()), index=row.index)
    raw.index = pd.MultiIndex.from_product(
        [[today], raw.index], names=["date", "ticker"]
    )
    neutral = risk.neutralize_predictions_by_sector(raw, sectors)

    weights = backtest.predictions_to_weights(neutral, quantile=quantile, rebalance_every=1)
    rets = prices.pct_change(fill_method=None)
    mkt = rets.where(member_mask).mean(axis=1) if member_mask is not None else rets.mean(axis=1)
    betas = risk.rolling_beta(rets, mkt)
    weights = risk.beta_neutralize_weights(weights, betas)
    predictions = pd.DataFrame(
        {
            "pred_raw": raw.droplevel("date"),
            "pred_sector_neutral": neutral.droplevel("date"),
            "baseline_mom_12_1": row["mom_12_1"],
        }
    )
    return weights.iloc[0], predictions


def already_recorded(out_dir: str, session: dt.date) -> list[str]:
    """Write-once record files that already exist for ``session``."""
    tag = session.isoformat()
    names = (f"predictions_{tag}.csv", f"weights_{tag}.csv")
    return [n for n in names if os.path.exists(os.path.join(out_dir, n))]


def assert_write_once(paths: list[str], allow_overwrite: bool = False) -> None:
    """Refuse to clobber existing per-date live logs.

    The prediction log is only evidence if it is write-once: a record that
    can be silently regenerated later (same-day re-run, CI retry, a stray
    --dry-run) is a revisable prediction, which is no prediction at all.
    """
    if allow_overwrite:
        return
    existing = [p for p in paths if os.path.exists(p)]
    if existing:
        raise RuntimeError(
            f"refusing to overwrite immutable live record(s): {existing} "
            "(pass allow_overwrite=True / --allow-overwrite only for a "
            "deliberate re-run of a failed cycle)"
        )


def orders_from_weights(
    target_w: pd.Series,
    current_qty: dict[str, float],
    last_prices: pd.Series,
    equity: float,
    max_name_frac: float = 0.05,
) -> list[dict]:
    """Integer-share order list moving current positions to target weights.

    Pure function: no IO, fully testable. Per-name notional is capped at
    ``max_name_frac`` of equity (belt and braces against a bad weight).
    """
    orders = []
    tickers = set(target_w[target_w != 0].index) | set(current_qty)
    for t in sorted(tickers):
        px = float(last_prices.get(t, np.nan))
        if not np.isfinite(px) or px <= 0:
            continue
        w = float(target_w.get(t, 0.0))
        w = float(np.clip(w, -max_name_frac, max_name_frac))
        target_shares = int(w * equity / px)  # truncates toward zero
        delta = target_shares - int(current_qty.get(t, 0))
        if delta != 0:
            orders.append(
                {"symbol": t, "qty": abs(delta), "side": "buy" if delta > 0 else "sell"}
            )
    return orders


def record_order_submission(
    summary: dict,
    status: str,
    *,
    broker_factory,
    target_weights: pd.Series,
    last_prices: pd.Series,
) -> dict:
    """Attach the order outcome to a cycle summary.

    ``status="paused"`` and ``status="dry_run"`` never call
    ``broker_factory``. The paused record is how later IC/P&L code tells
    an unsent target book from a book the broker actually holds.
    """
    if status not in {"paused", "dry_run", "submit"}:
        raise ValueError(f"unknown orders status: {status!r}")
    out = dict(summary)
    out["orders_status"] = status
    out["orders_paused"] = status == "paused"
    out["submitted"] = False
    if status == "paused":
        out["orders_note"] = PAUSED_ORDERS_NOTE
        logger.warning(PAUSED_ORDERS_NOTE)
        return out
    if status == "dry_run":
        out["orders_note"] = "dry-run: predictions logged, no orders sent"
        return out

    broker = broker_factory()
    acct = broker.account()
    equity = float(acct["equity"])
    orders = orders_from_weights(
        target_weights, broker.positions(), last_prices, equity
    )
    sent, failed = 0, []
    for o in orders:
        try:
            broker.submit_order(o["symbol"], o["qty"], o["side"])
            sent += 1
        except urllib.error.HTTPError as e:  # e.g. not shortable today
            failed.append({**o, "error": e.read().decode()[:120]})
    out.update(
        {
            "submitted": True,
            "equity": equity,
            "orders_sent": sent,
            "orders_failed": failed[:20],
            "n_failed": len(failed),
        }
    )
    return out


# ---------------------------------------------------------------------------
# Alpaca paper REST client (thin, urllib-only, refuses non-paper endpoints)
# ---------------------------------------------------------------------------

# Alpaca's paper trading API is this host and no other. The live host is
# api.alpaca.markets; a guard that searches the raw string for "paper"
# accepts that host with ``?paper`` bolted on, and any lookalike whose
# name merely contains the substring.
PAPER_API_HOST = "paper-api.alpaca.markets"
_PAPER_API_ORIGIN = f"https://{PAPER_API_HOST}"


def paper_base_url(raw: str) -> str:
    """Return the canonical paper origin, or raise.

    Fail closed. The URL must be ``https`` and its parsed hostname must be
    exactly ``paper-api.alpaca.markets``. An optional ``/v2`` path is
    allowed because ``_req`` appends ``/v2`` itself; the stored base is
    always the canonical origin, so a query, fragment, userinfo, explicit
    port, or any other path cannot change where orders go.

    Assumption: Alpaca serves paper trading only at that hostname over
    HTTPS. Anything else — including the live host — is refused.
    """
    try:
        parsed = urllib.parse.urlparse(raw.strip())
        host = parsed.hostname
        port = parsed.port
        has_userinfo = parsed.username is not None or parsed.password is not None
    except ValueError:
        # Malformed host or port. urlparse is permissive; the accessors are not.
        raise RuntimeError(f"refusing non-paper endpoint: {raw}") from None
    path = parsed.path.rstrip("/")
    if (
        parsed.scheme != "https"
        or host != PAPER_API_HOST
        or port is not None
        or has_userinfo
        or path not in ("", "/v2")
        or parsed.query
        or parsed.fragment
    ):
        raise RuntimeError(f"refusing non-paper endpoint: {raw}")
    return _PAPER_API_ORIGIN


class AlpacaPaper:
    def __init__(self, env_path: str = ".env"):
        load_env(env_path)
        self.key = os.environ.get("ALPACA_API_KEY_ID", "")
        self.secret = os.environ.get("ALPACA_API_SECRET_KEY", "")
        base = os.environ.get("ALPACA_BASE_URL", _PAPER_API_ORIGIN)
        self.base = paper_base_url(base)
        if not self.key or not self.secret:
            raise RuntimeError("Alpaca credentials missing (see .env.example)")

    def _req(self, path: str, payload: dict | None = None, method: str | None = None):
        req = urllib.request.Request(
            f"{self.base}/v2{path}",
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={
                "APCA-API-KEY-ID": self.key,
                "APCA-API-SECRET-KEY": self.secret,
                "Content-Type": "application/json",
            },
            method=method or ("POST" if payload is not None else "GET"),
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode()
            return json.loads(body) if body else {}

    def account(self) -> dict:
        return self._req("/account")

    def positions(self) -> dict[str, float]:
        return {p["symbol"]: float(p["qty"]) for p in self._req("/positions")}

    def submit_order(self, symbol: str, qty: int, side: str) -> dict:
        return self._req(
            "/orders",
            {
                "symbol": symbol,
                "qty": str(qty),
                "side": side,
                "type": "market",
                "time_in_force": "day",
            },
        )


# ---------------------------------------------------------------------------
# Daily entrypoint
# ---------------------------------------------------------------------------

def run_daily(
    model_name: str = "ridge",
    out_dir: str = "results/live",
    env_path: str = ".env",
    submit: bool = True,
    allow_overwrite: bool = False,
) -> dict:
    """One live cycle: data -> predictions (logged first) -> orders.

    The per-date logs are write-once: a second run on the same as-of date
    raises instead of silently replacing the record (a revisable prediction
    log is worthless as evidence). ``allow_overwrite=True`` is the explicit,
    deliberate escape hatch for re-running a cycle that failed mid-way.

    ``submit=True`` does not by itself send orders. Broker submission is
    paused unless ``QR_SUBMIT_ORDERS`` is explicitly truthy (see
    ``resolve_orders_status``). Paused cycles still write the prediction
    and weight logs, and the summary is marked ``orders_status="paused"``.
    """
    from quantlab import revisions, universe as univ
    from quantlab.data import DataUnavailableError, load_prices

    # Cache directory and the "is this tonight's close" check both use the
    # New York session date, not the runner's UTC date. See ny_session_date.
    session = ny_session_date()
    today_tag = session.isoformat()
    cache_dir = os.path.join("data_cache", f"live_{today_tag}")
    os.makedirs(out_dir, exist_ok=True)

    # A late or repeated trigger for a session that is already on the
    # record has nothing to do. Stop before any download: the write-once
    # guard below would refuse anyway, but only after a network round trip,
    # and as a crash that turns the nightly job red for a cycle that ran.
    already = already_recorded(out_dir, session)
    if already and not allow_overwrite:
        logger.info("session %s already recorded (%s); nothing to do", today_tag, already)
        return {"session": today_tag, "already_recorded": already, "submitted": False}

    current, changes = univ.fetch_sp500_tables(cache_dir=cache_dir)
    intervals = univ.build_membership_intervals(current, changes, start="2010-01-01")
    members = univ.all_members_in_window(intervals)
    # Floor vs today's index, not vs every historical member (many are
    # unpriceable). A download that thin is not a tradeable cross-section.
    min_symbols = live_min_symbols(len(current))
    # Yahoo has twice served a panel whose session row was empty (Dec 15
    # and Dec 17, 2026: 647/825 symbols returned, 0 names scoreable), so
    # one cycle per night was lost to a vendor row that fills in later.
    # Check the row before scoring, download once more after a pause, and
    # if it is still empty, hold with the counts that say why.
    retry_wait = empty_row_retry_seconds()
    for attempt in (1, 2):
        try:
            prices = load_prices(
                members,
                start=LIVE_PRICE_START,
                cache_dir=cache_dir,
                min_coverage=0.0,
                min_symbols=min_symbols,
                min_last_bar=today_tag,
                refresh=attempt > 1,
            )
        except DataUnavailableError as exc:
            path = os.path.join(out_dir, f"download_hold_{today_tag}.json")
            _write_json(path, {
                "expected_session": today_tag,
                "held": True,
                "orders_sent": False,
                "predictions_logged": False,
                "min_symbols": min_symbols,
                "reason": str(exc),
            })
            raise LiveCycleHeld(str(exc)) from exc

        prices, n_future = clip_prices_to_session(prices, session)
        if n_future:
            logger.warning(
                "dropped %d price bar(s) dated after the New York session %s; "
                "the as-of row is that session, not the trailing bar",
                n_future,
                today_tag,
            )
        if prices.empty:
            # Every bar was in the future. The session gate indexes the last
            # row; an empty frame would be an IndexError instead of a hold.
            reason = (
                f"every price bar is dated after the New York session {today_tag}. "
                "Refusing to score a bar that is not this session."
            )
            _write_json(os.path.join(out_dir, f"session_hold_{today_tag}.json"), {
                "expected_session": today_tag,
                "held": True,
                "orders_sent": False,
                "predictions_logged": False,
                "n_future_bars_dropped": n_future,
                "reason": reason,
            })
            raise LiveCycleHeld(reason)

        report = prices.attrs.get("download_report")
        cache_path = getattr(report, "cache_path", "") if report is not None else ""
        if cache_path:
            # Explicit file for the revision monitor. The report used to write
            # a second parquet into this same directory, and the monitor took
            # whichever name sorted last.
            revisions.write_live_panel_marker(cache_dir, cache_path)

        apply_session_gate(out_dir, prices, session)
        member_mask = univ.membership_mask(prices.index, prices.columns, intervals)
        row_counts = session_row_counts(prices, member_mask)
        empty = row_counts["n_scoreable"] < SESSION_ROW_MIN_NAMES
        partial = (
            row_counts["n_member_closes"]
            < PARTIAL_ROW_FRAC * row_counts["n_member_closes_prev_row"]
        )
        if not empty and not partial:
            break
        if attempt == 1:
            logger.warning(
                "session %s row scores %d names with %d member closes (previous row "
                "%d; thin rows %s); downloading again in %.0fs",
                today_tag, row_counts["n_scoreable"], row_counts["n_member_closes"],
                row_counts["n_member_closes_prev_row"], row_counts["thin_rows"],
                retry_wait,
            )
            time.sleep(retry_wait)
            continue
        if not empty:
            # Still partial after the second download: score it and let the
            # universe gate hold the cycle with its per-name list.
            logger.warning(
                "session %s row still partial after a second download "
                "(%d member closes vs %d on the previous row)",
                today_tag, row_counts["n_member_closes"],
                row_counts["n_member_closes_prev_row"],
            )
            break
        reason = (
            f"the {today_tag} row scores {row_counts['n_scoreable']} names "
            f"({row_counts['n_member_closes']} member closes, {row_counts['n_closes']} "
            f"closes, {row_counts['n_members']} members, "
            f"{len(row_counts['thin_rows'])} thin trailing rows) after a second "
            f"download; at least {SESSION_ROW_MIN_NAMES} are needed. "
            "Refusing to score an empty cross-section."
        )
        _write_json(os.path.join(out_dir, f"session_hold_{today_tag}.json"), {
            "expected_session": today_tag,
            "held": True,
            "orders_sent": False,
            "predictions_logged": False,
            "session_row": row_counts,
            "retry_wait_seconds": retry_wait,
            "price_panel": price_panel_fingerprint(prices),
            "download_report": _download_report_dict(prices),
            "reason": reason,
        })
        raise LiveCycleHeld(reason)
    sectors = univ.sector_map(current, list(prices.columns))

    target, predictions = live_target_weights(
        prices, member_mask, sectors, model_name=model_name
    )
    universe_record = apply_universe_gate(out_dir, prices, member_mask, predictions)

    # Primary artifacts first, immutable record before any order exists:
    # the full prediction cross-section (live IC is measured on pred_raw,
    # the same pre-demean object the backtest's mean_rank_ic uses), then
    # the order-bearing weights.
    asof = str(prices.index[-1].date())
    pred_path = os.path.join(out_dir, f"predictions_{asof}.csv")
    record_path = os.path.join(out_dir, f"weights_{asof}.csv")
    assert_write_once([pred_path, record_path], allow_overwrite)
    predictions.rename_axis("ticker").to_csv(pred_path)
    target[target != 0].rename("weight").to_csv(record_path)

    summary: dict = {
        "asof": asof,
        "n_names": int((target != 0).sum()),
        "submitted": False,
        "session": today_tag,
        "price_panel": universe_record["price_panel"],
        "download_report": universe_record["download_report"],
        "universe": {
            k: universe_record[k]
            for k in (
                "n_scored", "n_prior", "prior_asof", "n_eligible",
                "n_missing_close", "n_feature_gap", "n_warmup",
                "n_missing_from_panel", "min_frac", "held",
            )
        },
        "dropped": universe_record["dropped"],
    }
    # Gates above already ran: a shrunk universe or a stale session never
    # reaches this point, so they never write a prediction log and never
    # touch the broker. ``submit=True`` (the nightly job) still does not
    # send orders unless QR_SUBMIT_ORDERS is explicitly truthy.
    status = resolve_orders_status(submit, os.environ.get(SUBMIT_ORDERS_ENV))
    summary = record_order_submission(
        summary,
        status,
        broker_factory=lambda: AlpacaPaper(env_path),
        target_weights=target,
        last_prices=prices.iloc[-1],
    )

    # Data-revision fingerprint: compare today's freshly downloaded history
    # against the previous cycle's snapshot of the SAME past (see
    # quantlab.revisions). Strictly after trading and wrapped: a measurement
    # bug must never cost a cycle. Read-only -- it observes vendor drift,
    # never adjusts for it.
    try:
        from quantlab import revisions

        rev = revisions.snapshot_revision_summary("data_cache", today_tag, prices)
        if rev is not None:
            with open(os.path.join(out_dir, f"revisions_{asof}.json"), "w") as f:
                json.dump(rev, f, indent=2)
            summary["revisions"] = {
                k: rev[k]
                for k in (
                    "compared_to", "gap_weekdays", "is_consecutive_cycle",
                    "frac_price_cells_changed", "n_return_cells_changed",
                    "comparison_file", "comparison_selection",
                    "prior_bar", "today_bar", "gap_weekdays_bars",
                )
                if k in rev
            }
    except Exception as exc:  # noqa: BLE001 -- monitoring is best-effort
        summary["revisions_error"] = str(exc)[:200]

    with open(os.path.join(out_dir, f"summary_{asof}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
