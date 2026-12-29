# QuantEngine

Run equity and listed-option simulations on timestamped bars, inspect fills
and equity curves, and compare experiments with repeatable metrics. Supply
signals in a column or implement the strategy interface. Two offline examples
exercise the same engine as the data-provider runners. QuantEngine is for
backtesting and research.

## Highlights

- **Entries never fill on the bar that produced the signal.** A signal waits
  for the next bar's open, and stops and targets are checked in a fixed,
  conservative order.
- **Equities and options.** Long and short shares, and long calls and puts
  with strike and expiry selection, Black-Scholes Greeks and implied
  volatility.
- **Explicit costs.** Commissions with order minimums, slippage, stop
  overshoot, next-minute fill latency and stale-price checks.
- **Statistical checks.** Monte Carlo trade resampling with a ruin floor,
  probabilistic and deflated Sharpe ratios, and purged cross-validation.
- **Tested offline.** 1,809 tests run without network access.

![System architecture](docs/assets/01-system-architecture.svg)

The [engineering case study](docs/engineering-case-study.md) explains the
design decisions, the
[order of events inside one bar](docs/assets/02-bar-execution-lifecycle.svg),
the Monte Carlo method and a synthetic example of how costs and fill latency
change a result.

## Run the examples

Use a fresh Python 3.12 environment on Linux. The results catalog uses POSIX
file locking. From the repository root run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
quantengine
quantengine --mode options
quantengine --config config/example.yaml --output results/example
python -m pytest --disable-socket -q
```

The last command runs the full test suite offline.

The first two commands after installation use generated five-minute bars
and alternating example signals. The option example supplies a deterministic
minute-by-minute premium series to exercise order handling. It does not
model market prices. The YAML example uses candle direction. All three runs
are offline. Monthly Sharpe and Sortino are undefined in a one-session demo.

The output directory must not exist yet. It receives a trade log in
`backtest.csv` and a marked portfolio history in `equity.csv`. Trade rows
round to cents individually, so their sum can differ slightly from the
change in cash. `direction` is the direction of the signal, so a bought put
shows `short`.

## Run your own data

Use `quantengine --csv bars.csv --output results/run1` for equity bars. Provide
strictly increasing, unique five-minute bar-open timestamps with UTC offsets.
The runner converts times to New York. Use regular trading hours. If you also
pass `--config`, set `signal_system: column` in it. `config/example.yaml` uses
the demo strategy, which ignores the CSV's signals. A minimal
illustrative CSV looks like this

```csv
timestamp,open,high,low,close,volume,signal
2024-01-03T09:30:00-05:00,100,101,99,100.5,1000,1
2024-01-03T09:35:00-05:00,101,102,100,101.5,1200,0
2024-01-03T09:40:00-05:00,102,103,101,102.5,1100,-1
2024-01-03T09:45:00-05:00,103,104,102,103.5,1200,0
```

A signal of 1 requests a long entry or call, -1 a short entry or put, and
0 no new entry. These are events. A zero does not close an existing trade.
An opposing signal can close a position depending on exit settings, but it
does not open the reverse one: +1, -1, +1, -1 gives two longs and no shorts.
Entry orders normally fill at the following bar's open. A gap, missing quote,
position limit or session guard can prevent a fill.

An opposing signal closes an equity position at the close of the same bar.
When that signal is computed from the close, the exit assumes a fill at the
closing print with no delay. Shift opposing signals by one bar to test how
much your results depend on it.

An optional `entry_price_hint` column makes an entry a limit order that lives
for one bar. It fills at the next open if the open is at or better than the
hint, at the hint if the bar trades through it, and otherwise expires. For
options the hint is a price of the underlying, and the entry fills only if it
is already met at the open: the bar does not say when a later touch happened,
so no option price can be matched to it.

### Implement a strategy

```python
from main_runner.offline import example_bars, example_config
from src.backtest.engine import BacktestEngine
from src.indicators import compute_ema
from src.signals.strategy import SignalStrategy


class Example(SignalStrategy):
    def compute_indicators(self, df, config):
        return df.assign(average=compute_ema(df, period=4))

    def generate_signals(self, df, config):
        above = df.close > df.average
        return above.astype(int).diff().fillna(0)


engine = BacktestEngine(example_config("equities"), example_bars(), strategy=Example())
portfolio = engine.run()
print(portfolio.get_trade_log())
```

Signals must be -1, 0 or 1 on every row; anything else, including a missing
value, raises an error. `BacktestEngine` takes sorted, unique bar-open
timestamps in any timezone and converts them to New York before calling the
strategy. Timestamps without a timezone are rejected, and so are bars longer
than five minutes, which end too early for the end-of-day close. Options need
five-minute bars exactly; equities also accept shorter ones. An end-of-day
cutoff must be at or before the start of the last bar: 15:55 for five-minute
bars, which is the default.

The strategy receives the entire frame. Build each row using information
available at that bar's close. Avoid future shifts and centered windows.

Install your strategy package in the runner's Python environment.
`quantengine` supports two ways to load a strategy in a new process. Only use
trusted configs and modules, since imports execute Python code.

- Under `strategy`, set `signal_system: my_pkg.strategies:MyStrategy`. The
  attribute can be a no-argument `SignalStrategy` subclass or a factory that
  takes zero arguments or the config and returns a `SignalStrategy` instance.
- For a short name, put `register_strategy("my_strategy", MyStrategy)` from
  `src.signals` at module scope in `my_pkg.strategies`. Set
  `signal_system: my_strategy` and pass `--strategy-module my_pkg.strategies`
  on each run. Repeat the flag to import more modules in order.

In Python, use `load_strategy_modules(["my_pkg.strategies"])` before building
strategies. Inspect names with `registered_strategies()` and remove a custom
registration with `unregister_strategy(...)`.

For options, pass an object with `load_option_bars(raw_symbol, start, end)`
to `BacktestEngine(..., options_loader=...)`. Return chronological,
timezone-aware minute OHLCV bars matching the requested contract. The
bundled option cache loaders read timestamps without an offset as UTC.
See `main_runner/offline.py` for the interface. Check
`engine.results_are_reportable` before interpreting statistics: it is false
when 5% or more of entries had no quote, or 5% or more of exits were booked on
a quote older than `data.max_exit_mark_staleness_minutes`. A stop or
target on the option price needs a trade in the current bar; an earlier price
never triggers one. Quote-based option data uses the bid/ask midpoint, and
minutes with no volume still count. The engine checks how old a price is, not
whether you could have traded at it.

Gaps in the bars are handled as follows. If a session has no bar at its
end-of-day cutoff and `exits.eod_close` is on, open positions close at that day's last price as
`eod_close_missing_bar` and count as stale exits. When minute bars are
aggregated, a five-minute bar whose first minute is missing is marked
`open_is_late`, and no entry fills at its open.

## Framework map

| Packages | Capabilities |
| --- | --- |
| src.backtest | Portfolio accounting, sizing, order sequencing, stops, trailing exits, scale-outs, partial sessions and intrabar fills |
| src.options | Strike and expiry selection, contract pricing, Greeks, implied volatility and position tracking |
| src.data | Aggregation, cache resolution, equity providers, quote and multi-expiry options loaders |
| src.indicators | Momentum, mean reversion, volume, trend and regime indicators |
| src.features, src.factory | IV surfaces, forward-return labels and volatility estimators |
| src.analysis | Benchmarks, performance attribution, drawdowns, deflated Sharpe, Monte Carlo, sizing analysis and charts |
| src.afml | Fractional differentiation, feature importance, labels and purged cross-validation |
| src.optimization, src.experiments, src.research | Parameter search, genetic optimization, walk-forward selection and stability comparisons |
| src.results | Atomic local artifacts, SQLite catalog, provenance checks, verification and queries |
| main_runner | Offline and provider-specific backtest entry points |

See [docs/engineering-case-study.md](docs/engineering-case-study.md) for an architectural walkthrough, execution invariants, and synthetic cost-sensitivity benchmarks.

### Provider and experiment workflows

The offline command is self-contained after installation. Provider runners
require your own data, paths and entitlements. Some adapters retain a
QQQ-specific cache layout. Check the symbol and cache directory before use.
Install `.[providers]` for Databento/Alpaca downloads or `.[analysis]` for
Plotly and Parquet. Databento runners default to cache-only access. Setting
`data.allow_download` to `true` permits billable requests for missing or stale
data. Check costs first. Set `strategy.underlying` or `strategy.symbol` and use
matching cache paths. Use environment variables `DATABENTO_API_KEY`,
`ALPACA_API_KEY` and `ALPACA_SECRET_KEY` only for the corresponding provider.
Keep credentials out of YAML, logs and results. Provider runners resolve data
paths from the repository root. Keep datasets out of Git: `data/` is ignored
and can be a symlink to private storage. A cache folder that does not exist is
an error.

Catalog runs record the Git commit and local changes, so run the provider
CLIs from a Git clone with an editable install (`pip install -e`), not from a
downloaded archive or a built wheel. Databento and Alpaca runs load three
months before the start date to warm up indicators. Databento requires a file
for each of those months, for example `2024/QQQ_5min_202401.csv`.

Create your own provenance records before a catalog run. Create
`config/provenance_manifests/` and add an `<id>.json` for each combination of
equity and option data, or pass `BacktestRunnerService(manifests_dir=...)`.
Each document describes actual coverage, evidence, loader, paths and
eligibility. Its `source` is `db` for
Databento, `alpaca`, or `tv` for TradingView. Dataset paths are relative to the
repository root and must match the paths in the run configuration. See
`src/results/provenance.py` for validation and fingerprints and
`src/results/runner_service.py` for the default IDs. Test manifests are
generated only in temporary directories. A missing manifest blocks a catalog
run. The offline runner does not require one.

For experiments, start with `tests/experiments/test_experiments.py` and
`tests/research/test_walk_forward_optimizer.py`. The example genetic
search varies exit settings. Define a search space suited to your own
inputs. Keep evaluation data separate from selection data. Generated
reports and strategy configurations may contain sensitive information.

## Custom execution policies

Supply both profit and loss percentages under `exits`. For schema-validated
options runs, supply `options.target_dte`. Equity percentage sizing needs
`position.sizing_mode: equity_pct` and `position.sizing_pct`. Choose option
strikes with `options.strike_selection`: `ATM`, `1_ITM`, `2_ITM`, `1_OTM`,
`2_OTM`, or `target_delta` with `options.target_delta`.
`position.max_concurrent_positions` counts scale-out legs, not entries, so
raise it if several scaled-out entries may overlap. Unknown keys and
values are rejected. Set transaction costs explicitly for realistic runs:
`costs.slippage_pct` applies to equities, while `slippage_per_contract`,
`slippage_pct_of_premium` and `slippage_sl_overshoot_pct` apply to options.
A nonzero setting for the other mode is rejected. Many settings that would
change nothing or block every entry are also rejected, for example
options-only `backtest` or `exits` settings in equities mode, volatility-gate
settings without `backtest.vol_gate_enabled`, or a cutoff or entry window that
leaves no bar to enter on. Write numbers and true/false without quotes; a
quoted value is an error. An option still open after its expiry date is settled at intrinsic value
on the next bar.
SMI and Williams %R require explicit lookbacks, including both SMI smoothing
periods. The example settings are synthetic.

The engine accepts four optional keyword arguments for policy code.

- `entry_filter(frame)` returns an index-aligned boolean Series. True permits
  a signal. It takes precedence over the optional example volatility filter,
  which applies a caller-specified upper bound to lagged daily volatility.
- `regime_provider(frame, settings)` returns aligned LOW, MID or HIGH states
  for options sizing. Missing states use the fixed quantity with configured
  bounds. With vol_regime sizing, specify the window, prior observation count,
  per-state quantities and bounds. The example provider compares rolling
  relative bar ranges with their prior session-to-date mean.
- `exit_rule(position, bar, settings, get_option_price=..., bar_index=...)`
  handles bar-level decisions. Return an ExitResult or None. The position is
  already marked at the bar's close when the rule is called.
- `intrabar_rule(position, window, settings)` replaces the minute-level
  options scan. Return an ExitResult, fill price and timestamp as a tuple,
  or None to continue to the bar rule. Session and settlement checks still
  apply. The built-in functions in src/backtest/trade_logic.py show the
  order and fill conventions.

Frame callbacks receive the complete dataset. Use only current and earlier
observations when calculating each row.

## License

[MIT](LICENSE)
