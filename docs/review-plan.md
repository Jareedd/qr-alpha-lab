# Review and hardening plan — 2026-12-09

Scope: a full read of the strategy, data, backtest, statistics, live job, tests,
CI and README, looking specifically for look-ahead, survivorship, snooping,
leakage, fill and cost realism, return math, timezones and NaN handling.

Ground rules followed (from `CLAUDE.md` and `HANDOFF.md`):

- No real-data trial was run. **N stays 14.** Every change below is
  infrastructure, logged in `research_log.md` with a falsification-gate re-run.
- The deployed live strategy config (model, features, label, book) is
  untouched. Only plumbing changed.
- No failing test was weakened or deleted. Every fix ships with a regression
  test that fails on the old code.
- New execution-realism switches default **off**, so every logged trial stays
  comparable.
- Market data was not reachable from the review environment (Wikipedia,
  yfinance and Tiingo all refused the connection), so real-data effects are
  estimated where possible and listed as owner reruns where not.

## Findings, in order of how much they matter

### F0. The nightly live job held two good sessions (fixed)

GitHub started the 22:30 UTC cron as late as **07:00 UTC** on 2026-12-08 and
2026-12-09 (02:00 in New York). `ny_session_date` returned the New York
*calendar* date, which by then was a session that had not opened. The session
gate compared it with the panel's last bar, held the cycle, and wrote
`session_hold_2026-12-08.json` / `session_hold_2026-12-09.json`. The sessions
that had actually just closed (Dec 7 and Dec 8) were never recorded, and the
write-once prediction log can't be backfilled honestly.

Fix (`src/quantlab/live.py`): a session exists only once its close has printed.
Before 16:30 New York time on a weekday, and on weekends, the cycle is keyed to
the previous weekday. A trigger for a session that is already on the record
returns before any download instead of crashing on the write-once guard, so a
duplicate cron fire is harmless. Exchange holidays are not modelled and still
hold, exactly as before.

Tests: `tests/test_live_universe.py` (07:01 UTC delayed fire → previous
session; intraday → previous session; 21:30 UTC → same day; weekend and Monday
morning → Friday; recorded session → no-op with the scraper patched to raise).

Remaining: the commit step in `.github/workflows/live.yml` stamps its message
with `date -u`, which on a late fire names the next day. Cosmetic; the files
carry the right session.

### F1. Look-ahead in the tradable universe (fixed; real-data effect unmeasured)

`stack_panel` dropped every row whose forward label was NaN, and the backtest
then traded only rows that survived. A name whose price series ends inside the
label horizon (delisted, acquired, bankrupt) has a NaN label for its final *h*
sessions, so it was silently removed from the tradable set **at time t because
of what happens after t**. That is look-ahead, and it is survivorship-flavoured:
the names removed are disproportionately the ones about to die. The README
already noted that such names "lose their final partial period"; the problem is
that they also left the *portfolio*, not only the IC.

Fix:
- `stack_panel(..., require_label=False)` keeps rows whose features are
  complete even when the label is missing.
- `walk_forward_predict` fits only on rows with a finite label.
- IC is computed only where a label exists.
- `run_pipeline.py` uses the full tradable panel and prints how many
  tradable-but-unlabeled rows it now trades
  (`n_unlabeled_rows_traded_universe` in the stats).

On the synthetic panels nothing dies, so planted/noise numbers are unchanged.
**On real data this can only move results toward reality, and the size is
unknown until the owner reruns** (see "Owner reruns" below).

Not changed, noted: `scripts/pbo_equity.py` and `scripts/leak_demo.py` still
use the labeled panel (`require_label=True`). They are exhibits, not trials,
but should be moved over when they are next touched.

### F2. Annual turnover was understated by roughly 30–50% (fixed)

`run_backtest` divided total traded notional by the length of the **whole
price history**, including the warm-up years before the first out-of-sample
trade. Turnover is now annualised over the traded period only.

| panel | turnover before | turnover after |
|---|---|---|
| planted (gate) | 2.17× | **3.27×** |
| noise (gate) | 4.24× | **6.39×** |

Net Sharpe, costs and DSR were always computed from the real cost series, so
**none of them change**. Only the reported turnover number was wrong, but it is
a number the write-up leans on ("turnover is the enemy").

Estimated corrections for committed real-data trials (from each run's first OOS
date; US federal holidays; an estimate, not a rerun):

| trial | reported | corrected (est.) |
|---|---|---|
| #1 static universe | 3.81× | ~5.0× |
| #2 PIT universe | 7.26× / 7.34× | ~9.5× |
| #4 quarterly horizon | 2.43× | ~3.2× |
| #5 residual label | 3.46× | ~4.7× |
| #6 GBR | 5.44× | ~7.3× |
| #7 MLP | 5.77× | ~7.8× |

Trials #8–#14 use their own runners and their own turnover code and are not
affected. `repro/expected.json` moved only `planted_recovery.annual_turnover`
(2.17 → 3.268); every other value is bit-identical.

### F3. Execution realism: same-close fills and frozen weights (diagnostics added)

Two optimistic simplifications in `run_backtest`:

1. Signals computed from the close at *t* are assumed filled at that same close
   (the weight earns the *t*→*t+1* return).
2. Between rebalances the book is held at constant target weights, which
   implicitly rebalances every day for free.

Added, both **off by default** so logged trials stay comparable:

- `--execution-lag N`: fill N sessions later (applies to the model, the
  momentum baseline and the capacity curve).
- `--drift`: hold shares, let weights drift with prices, and charge costs on the
  actual trade from the drifted book.

Gate results (synthetic, seed 7):

| variant | planted net SR | planted DSR | planted turnover | noise net SR | noise DSR |
|---|---|---|---|---|---|
| baseline | 0.865 | 0.992 | 3.27× | −0.503 | 0.0004 |
| `--execution-lag 1` | 0.905 | 0.994 | 3.27× | −0.42 | 0.0010 |
| `--drift` | 0.72 | 0.977 | 4.59× | −0.55 | 0.0002 |
| lag 1 + drift | 0.859 | 0.991 | 4.55× | −0.49 | 0.0005 |

The gate holds in every variant. Drift adds about 40% turnover; the Sharpe
moves are inside sampling error (SE ≈ 0.36 over 1992 days). Recommendation:
**declare `--execution-lag 1 --drift` in the next registered trial** rather
than switching defaults under already-logged results.

The impact model (`--capacity`) still prices trades off target weights, not the
drifted book; the run prints a note when `--drift` is set.

### F4. The risk report's ex-ante beta peeked at its own day (fixed)

`risk_report` aligned each day's weights with a beta estimate that included
that day's return. It now uses the previous day's estimate. Reporting only; no
trading path used it. Test: known-answer ex-ante beta of 4/10.

## Found, not changed (needs a decision or data)

1. **Sector neutralization has a look-ahead bucket.** Sectors come from today's
   Wikipedia page, so every departed name falls in `UNKNOWN`. Membership of
   `UNKNOWN` therefore marks future index leavers, and `--neutralize sector`/
   `both` (trials #3–#7) demeans within a group defined by the future. The
   trials were null anyway, so no headline flips, but the bucket must go before
   any sector-neutral result is claimed. Fix: point-in-time SIC codes from SEC
   EDGAR through the existing CIK crosswalk (free).
2. **Impact model fills missing ADV with the cross-sectional median.** Names
   with no volume history are usually the illiquid ones, so the fill is
   optimistic. Use a low quantile or drop the name from capacity.
3. **`perp_carry` turnover** uses its own convention; check it against F2's
   definition before quoting it beside equity turnover.
4. **DSR uses var_sr = 1/T**, the null-consistent choice. Correct, but say so
   in the write-up, because the alternative (cross-trial variance) gives a
   different number.
5. **The test suite is not hermetic.**
   `tests/test_insider_bulk.py::test_output_columns_match_crawl_exactly` needs
   the network and fails offline. Add a `network` marker and skip it unless a
   flag is set; CI can keep running it.
6. **Ticker reuse** across companies is documented but not guarded in code.
7. **Exchange holidays** are not in `ny_session_date`; a holiday trigger holds
   instead of recording the prior session.

## Owner reruns (need your sign-off; each is infra, not a new trial)

These re-score already-logged configs under the corrected code. They change
no hypothesis, so they should not increment N, but they do touch real data,
which the project rules reserve for you.

```bash
# F1 + F2 on the honest universe (trial #2 config)
python scripts/run_pipeline.py --data sp500 --n-trials 14

# Same, with the realism switches, to size F3 on real data
python scripts/run_pipeline.py --data sp500 --n-trials 14 --execution-lag 1 --drift

# Then refresh the reproduction record
python scripts/reproduce.py
```

Compare `n_unlabeled_rows_traded_universe`, net SR and turnover against
trial #2's row, and log the deltas as an infra row.

## What I'd do next, in order

1. Merge this branch (after your review), then let tonight's live cycle prove
   F0 on the real cron.
2. Run the two owner reruns above and log the F1 delta.
3. Replace the `UNKNOWN` sector bucket with point-in-time SIC codes.
4. Register the next trial with `--execution-lag 1 --drift` declared up front.
5. Add the `network` test marker and the holiday calendar.

## Verification on this branch

- Full suite on Python 3.11 with the lockfile: **582 passed, 10 skipped, 1
  failed** (the network test in item 5; it passes with internet).
- `scripts/reproduce.py`: **13/13 metrics, 4/4 gates, REPRODUCED.**
- Falsification gate: planted DSR 0.9919 (pass), noise DSR 0.0004 (rejected).
- `ruff check --select E9,F63,F7,F82`: clean.
