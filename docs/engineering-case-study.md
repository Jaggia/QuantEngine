# QuantEngine — Engineering Case Study

**A Correctness-First Python Backtesting Platform for Equities and Short-Dated Options**

> **Scope:** This case study covers the software architecture, execution fidelity and statistical risk tools in this repository. It is a backtesting and research framework. It publishes no trading strategy, account data, trading results or licensed market data. All quantitative examples use generated data: OHLCV bars for a fictional ticker (`SYNTH`, 120 sessions, 9,360 five-minute bars, `seed = 42`), in-memory Black-Scholes option bars, and a deliberately trivial textbook `12/36` moving-average crossover.

---

## 1. Executive Summary & Engineering Fact Sheet

Backtesting scripts often fail silently through **optimistic accounting**: same-bar lookahead, frictionless fills, omitted spread and commission costs, and ignored expiration mechanics. QuantEngine is built to avoid those failures while staying small, dependency-light and testable.

Instead of optimizing for framework abstraction, the platform enforces a small set of high-leverage invariants:
- **Next-bar-open deferral & hold/ratchet guards:** Signals computed on bar `t` close always buffer into `pending_entry` and fill at bar `t+1` open (a strategy may instead attach a limit price that lives for that one bar); optional `min_hold_minutes` and `stop_ratcheted_at` timestamps prevent premature or look-behind stop triggers.
- **One set of trade rules:** Entry construction and exit checks live in `trade_logic.py`, so sizing, stops, targets and session rules have a single definition.
- **Statistical honesty over single-path equity curves:** Vectorized Monte Carlo trade resampling estimates how much results could vary across resampled trades, plus tail-drawdown position-sizing limits, paired with Probabilistic and Deflated Sharpe Ratios (PSR / DSR).

| Dimension | Verified Specification |
|---|---|
| **Primary Stack** | Python 3.12 · NumPy · Pandas · SciPy · Matplotlib · Pydantic v2 · PyYAML · pytest |
| **Design Approach** | Structural `Protocol` interfaces, shared trade rules, pluggable strategies and execution policies |
| **Asset Support** | Equities (long/short, cash-secured, no implicit margin) and Options (long calls/puts, 100× multiplier, OCC/OSI symboling, NYSE holiday roll) |
| **Verified Offline Test Suite** | **74 test files · 1,809 offline tests passing** (`pytest --disable-socket`) |
| **Pricing & Execution Checks** | Put-call parity and analytical BSM Greeks consistency tests; deterministic fill-timing and multi-leg exit tests |
| **Synthetic Throughput*** | **~213k–219k bars/sec** (equities) · **~21.0k–27.4k bars/sec** (options, warm cache) · **4,102 bars/sec** (options, cold cache) |
| **Monte Carlo Latency*** | **23.4 ms** (5,000 paths × 60 trades) · **28.9 ms** (10,000 paths × 60 trades) |

> *\*Benchmark note:* Single-machine timings measured on Linux 7.0.0 (`x86_64`), Python 3.12.13, 12 CPUs, on an earlier build (indicative, not CI-locked).

---

## 2. System Architecture & Extension Seams

QuantEngine separates orchestration, data access, signal generation, execution rules, portfolio accounting, and statistical validation into five decoupled layers.

![QuantEngine High-Level System Architecture](./assets/01-system-architecture.svg)

### Design Decisions Driven by Failure Modes

1. **Swappable data feeds without SDK bleed (`DataProviderProtocol`)**
   *Problem prevented:* Changing historical data vendors normally forces rewrites across runners and tests. Defining the boundary as a `@runtime_checkable` Python `Protocol` contract keeps vendor adapters decoupled from the engine while allowing runtime `isinstance()` contract checks in tests—with zero inheritance boilerplate or DI container.

   ```python
   # From src/data/provider.py; docstrings omitted.
   @runtime_checkable
   class DataProviderProtocol(Protocol):
       def load_equity_data(self, start: Optional[str], end: Optional[str]) -> pd.DataFrame: ...
       def ensure_data(self, start: Optional[str], end: Optional[str], warmup_months: int) -> None: ...
       def get_source_name(self) -> str: ...
   ```

2. **Consistent warm-up and reporting across sources**
   *Problem prevented:* Copy-pasted runner scripts drift on warm-up lengths and timestamp alignment. `create_provider(config)` and `create_strategy(config)` reject unknown names. Strategies can also load from an importable class or factory via `module:Attr`. `BaseBacktestRunner` parses the shared command line, and `BacktestRunnerService` owns the execution sequence—validation, warm-up, engine invocation, metrics, and reporting—so each provider runner supplies only its source settings. In-sample / out-of-sample splits live in `src/research` and `src/optimization`.

3. **One definition of the trade rules (`trade_logic.py`)**
   *Problem prevented:* Exit checks scattered through an engine drift apart and acquire priority bugs (e.g., profit-target checked before stop-loss in one path only). `BarContext` and `ExitConfig` are frozen dataclasses passed into `build_entry()` and `check_exit()`, which can be tested without running a backtest. `check_exit()` also marks the position to the bar it is given.

4. **Catching config typos before a run (Pydantic v2)**
   *Problem prevented:* A misspelled YAML key silently falling back to a default threshold can change what a backtest measures without any error. Runtime validation routes through `config_utils.validate_config()` into Pydantic `ConfigSchema`, called by both `BacktestEngine.__init__` and `BacktestRunnerService`. Every configuration section (`strategy`, `backtest`, `costs`, `data`, `exits`, `options`, `position`, `scale_out`) enforces `ConfigDict(extra="forbid")` with explicit numeric and cross-field bounds (e.g., `max_option_staleness_minutes` in `[1, 60]`, positive `profit_target_pct`, non-negative costs, fixed choices for `fill_model`, `sizing_mode` and `strike_selection`, and rejecting `trailing_stop=True` in options mode when `intrabar_1min=False`), verified by rejection tests in `tests/backtest/test_fill_model_and_coc.py` and `tests/test_offline.py`. Per-strategy `strategies:` entries are merged and schema-validated by `build_strategy_configs()`.

5. **Deliberate Non-Goals**
   There is no event bus inside the backtester, no heavyweight DI container, and no premature C++/Rust rewrite. Direct Python functions backed by pre-extracted NumPy arrays keep the system fast enough to run 120-session equity backtests in ~43–44 ms and 10,000 Monte Carlo paths in ~29 ms while remaining readable.

---

## 3. Execution Fidelity, Accounting Invariants & Cost Modeling

### 3.1 Single-Bar Execution & Accounting Lifecycle

Backtesting correctness lives in ordering guarantees. Indicators are pre-computed vectorized over the full series (including a warm-up slice whose boundary signals are explicitly discarded), then `BacktestEngine.run()` extracts `open`, `high`, `low`, `close`, `signal`, `hour`, `minute`, and optional `atr` into raw NumPy arrays to avoid per-row Pandas overhead inside the hot loop.

![BacktestEngine Single-Bar Execution Lifecycle](./assets/02-bar-execution-lifecycle.svg)

Five conventions define simulation fidelity:
- **Next-bar-open fill (`pending_entry`):** A signal detected on bar `t` close is never filled at bar `t` close. It is buffered into `pending_entry` and always cleared on bar `t+1` (maximum 1-bar persistence—never retried if blocked by `can_open()` or EOD cutoff), preventing same-bar lookahead. Signals on the final bar are explicitly dropped. An `entry_price_hint` turns the entry into a one-bar limit order: it fills at the bar `t+1` open when the open is already at or better than the hint, at the hint when the bar trades through it, and expires unfilled otherwise. An intrabar touch has no known minute, so on that entry bar exits may use only prices known to follow the touch (the adverse extreme and the close). For options the hint is a price of the underlying: an entry fills only when the hint is already met at the open, because a premium cannot be matched to an untimed intrabar touch.
- **Close-derived equity exits:** Entries wait for the next bar, but an opposing signal closes an open equity position at the close of the bar that produced it. If the signal is itself computed from that close, the exit assumes execution at the closing print with no latency, which is optimistic. Delay the signal by one bar, or raise slippage, to test sensitivity. Options with `fill_model="next_1min_open"` do not remove this for equities.
- **Min-hold & ratchet-timestamp guards:** Newly opened positions stamp `entry_bar_index = t` and `entry_time`; `check_exit()` enforces `min_hold_minutes` (suppressing stop/target exits during the hold window) and `stop_ratcheted_at` (so a stop raised mid-bar cannot fire against earlier minutes of that same bar, which stay protected by the stop it replaced).
- **Conservative stop priority & gap-through fills:** The open comes first: if a bar opens already beyond a stop or target, the exit fills at that open. If the open is between the two and the bar's range reaches both, the true order is unknown and the stop is assumed. Option levels are tested against the bid implied by `slippage_pct_of_premium`, not the mark. High-water marks for trailing stops are updated strictly *after* checking the current bar's low.
- **Optional 1-minute intrabar scanning & latency fills:** In options mode, `intrabar_1min=True` scans the 1-minute option bars nested inside each 5-minute window to approximate minute-level monitoring. Enabling `fill_model="next_1min_open"` (`NBO`) requires `intrabar_1min=True` (enforced by `BacktestSection` schema validation) and delays triggered exit fills to the *next* 1-minute bar's open (`trigger_ts + 1 min`; when a bar-level rule cannot say which minute triggered, the first minute of the next bar), recording that execution timestamp with `allow_lookback=False` so a missing next bar, or one past the end of the input, falls back to the trigger fill rather than looking behind to an earlier bar. When that fill lands in the following 5-minute bar, the current bar's equity still shows the position at its own closing mark, and the proceeds appear in the next row. Exits decided at a bar's close are stamped with that bar's start, like the equity row they belong to. The engine applies `slippage_sl_overshoot_pct` once to `stop_loss`, `trailing_stop`, and `stock_atr_trailing_stop` fills (floored at `$0.01`, never on profit targets).

### 3.2 Portfolio Accounting & Options Pricing Subsystem

`Portfolio` tracks cash, open positions, closed trades, and per-bar mark-to-market equity under conservative accounting rules:
- **Explicit equity-curve boundaries:** A `t = 0` initial cash point precedes the first trading bar, every bar records cash plus open position marks (a position without a fresh quote keeps its last known mark), and open positions force-closed at `backtest_end` trigger a final realized-cash re-record (`len(curve) == len(trading_bars) + 2`, where the two boundary points share timestamps with the first and last trading bars to match the integration invariant test).
- **Asset-specific notional handling:** Equities run cash-secured (no implicit margin; shorts require sufficient cash coverage). Options are modeled as long contracts (calls or puts) with the standard `100×` multiplier. Positions are removed by object identity (`is`), preventing accidental removal when two dataclass instances share identical field values.
- **Bounded per-day option caching & staleness guards:** Option bar lookups cache by `(symbol, date)` and evict automatically on date rollover, eliminating N+1 disk reads while keeping memory bounded to one session of active contracts. Both `close`-path and `open`-path fallback lookups enforce `max_option_staleness_minutes` (while the stock-ATR trailing stop, a rule available to custom exit policies through `ExitConfig` and not from YAML, falls back to `pos.current_price` if a bar quote is missing).
- **Self-contained options mechanics:**
  - `strike_selector.py` builds OSI/OCC symbols (`ROOT + YYMMDD + C/P + strike×1000`), rolls expiries past weekends and NYSE holidays (including Juneteenth and Good Friday), and supports ATM, ITM/OTM offsets, and target-delta selection.
  - `greeks.py` and `option_pricer.py` implement zero-dependency analytical Black-Scholes pricing and Greeks (via `math.erf` CDF) plus bounded bisection implied-volatility inversion.
  - In **model-fallback** contexts, entry IV is back-solved once and pinned per position to prevent cross-bar volatility arbitrage; in **standard backtests**, observed market bars are required and missing/stale bars fail closed (skip entry or mark stale) rather than silently inventing synthetic prices.

### 3.3 Transaction Costs, Slippage & Stale-Price Checks

A common subtle bug in multi-asset backtesters is double-counting or mis-scaling slippage across shares and option premiums. `Portfolio._transaction_cost()` keeps the two models **mutually exclusive by trade mode**:

- **Commissions (both modes):** `max(commission_per_contract * contracts, commission_min_per_order)` charged on *both* entry and exit. Both `Portfolio` and `CostsSection` default to `$0.00` commissions and `$0.00` slippage so realistic transaction costs must be configured explicitly per run (e.g., `$0.65/ct` commission, `$1.00` order minimum, and `$0.10/ct` half-spread slippage in Scenarios B/C below).
- **Options slippage:** Flat dollar amount per contract (`slippage_per_contract`; e.g., `$0.10` representing half a tight option bid-ask spread). Flat modeling avoids distorting low-priced out-of-the-money contracts the way percentage slippage does.
- **Percentage option slippage:** Optional `slippage_pct_of_premium` charges a percentage of the premium, added to the flat amount. Stop and profit-target triggers are then evaluated on the implied bid.
- **Equities slippage:** Percentage of share price × shares (`slippage_pct`).
- **Stop-loss overshoot (options):** Optional `slippage_sl_overshoot_pct` worsens stop/trailing-stop fills (floored at `$0.01`) to model fast-moving adverse exits.

`ConfigSchema` rejects a nonzero slippage key that belongs to the other trade mode.

**Scope note: the engine checks how old a price is, not whether you could have traded at it.**
The engine models **transaction costs, slippage, stop overshoot, fill latency and stale-price checks**. It has no liquidity model:
- **Inside `BacktestEngine` today:** An options entry is skipped when the contract has no 1-minute bar at the fill minute. Option price lookups reject a bar older than `max_option_staleness_minutes`. A stop or target on the option price needs a price from the current bar, and a position without a fresh price keeps its last mark and is flagged stale. An exit booked on a price older than `data.max_exit_mark_staleness_minutes` counts as a stale exit, and `results_are_reportable` turns false when 5% or more of entries had no quote or 5% or more of exits were stale. Spread is charged as flat per-contract or percentage-of-premium slippage. Volume is not consulted: a minute with no volume still counts as a price.
- **Not modeled:** L2 order-book depth, queue priority, partial fills and market impact. Checking fills against NBBO quotes inside the bar loop is a possible next step (Section 6).

### 3.4 Synthetic Cost, Slippage & Latency Sensitivity Walkthrough

To demonstrate `BacktestEngine` across both asset classes without exposing proprietary strategies or vendor data, the chart below runs **identical signals** from a textbook `12/36` simple-moving-average crossover across `9,360` synthetic 5-minute bars (`120` sessions, fictional ticker `SYNTH`, `seed = 42`, in-memory Black-Scholes 1-minute option bars, `intrabar_1min=True`). Here **`NBO`** denotes **`fill_model="next_1min_open"`** (delaying triggered exits to the next 1-minute bar's open):

![Synthetic Cost, Slippage and Fill-Latency Sensitivity](./assets/03-synthetic-cost-sensitivity.png)

| Scenario (Identical Signals, `$100k` Start · Size) | Trades | Win Rate | Net P&L | Return | Max DD | Profit Factor | Explicit Costs | Runtime* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Options A (`10 ct/trade`):** Frictionless | 207 | 45.41% | `+$840.30` | `+0.84%` | `-3.06%` | `1.06` | `$0.00` | `2,281.6 ms` *(cold cache)* |
| **Options B (`10 ct/trade`):** `$0.65/ct` comm (`$1` min) + `$0.10/ct` spread | 207 | 45.41% | `-$2,264.70` | `-2.26%` | `-4.58%` | `0.85` | `$3,105.00` | `342.1 ms` *(warm cache)* |
| **Options C (`10 ct/trade`):** B + `5%` SL overshoot + `NBO` (`next_1min_open`) | 207 | 42.51% | `-$3,286.37` | `-3.29%` | `-5.50%` | `0.79` | `$3,105.00` | `444.9 ms` *(warm cache)* |
| **Equities D (`50%` equity):** Zero-cost | 246 | 45.12% | `+$24,926.54` | `+24.93%` | `-5.15%` | `1.62` | `$0.00` | `42.6 ms` |
| **Equities E (`50%` equity):** `$0.005/sh` comm (`$1` min) + `0.05%` slippage | 246 | 40.65% | `+$9,509.91` | `+9.51%` | `-7.20%` | `1.21` | `$13,643.56` | `44.0 ms` |

*\*Single-machine timings (Linux 7.0.0 `x86_64`, Python 3.12.13, 12 CPUs).* Synthetic figures illustrate engine mechanics only, not trading performance. They were measured on an earlier build and the generator is not included, so treat them as illustrative: in particular, Scenario C's drawdown and curve predate a correction to when next-minute exits enter the equity curve, and all option rows predate the rule that a target met at the open fills before a later stop. Options Scenario A includes one-time in-memory generation and caching of synthetic 1-minute option bars (`4,102 bars/sec` cold vs. `21,038–27,363 bars/sec` warm in B/C; C adds extra `next_1min_open` bar lookups). **Attribution inside Options B → C:** isolating `5%` SL overshoot alone (`fill_model="instant"`) yields `-$3,564.15` (`45.41%` win rate, `-5.75%` Max DD, PF `0.78`, `330.1 ms`)—a **`-$1,299.45` pure overshoot drag** relative to B. Adding `NBO` (`next_1min_open`) latency on top drops win rate by `2.90 pp` (`45.41%` → `42.51%`) while shifting net P&L by **`+$277.78`** on this synthetic path due to two-sided next-open rebound variance (net B → C drag: `-$1,021.67`; total A → C drag: `-$4,126.67`). In Equities E, total P&L drops by `$15,416.63` while direct transaction costs sum to `$13,643.56` because `equity_pct` sizing compounds on a smaller capital base after costs. Most importantly, **Scenario A → B flips an apparently profitable options strategy negative solely from realistic retail transaction costs**.

---

## 4. Monte Carlo Resampling & Statistical Risk Validation

A single historical equity curve represents one arbitrary realization of trade ordering. QuantEngine's post-processor (`monte_carlo.py`) stress-tests trade sequences via **bootstrap resampling with replacement** at the trade level.

### 4.1 Methodological Tradeoff: Trade-Level vs. Bar-Level Bootstrap

Shuffling individual OHLCV bars destroys serial autocorrelation, volatility clustering, and intraday seasonality, creating unrealistic price gaps. While a bar-level block bootstrap preserves short-horizon dependence, it is substantially heavier and still samples from a single historical market regime. Trade-level resampling answers a sharply scoped, actionable question: **how sensitive are realized return, drawdown, profit factor, and consecutive losses to which trades happened to occur?**

### 4.2 Data Hygiene Before Resampling: Whole-Trade Grouping

A scaled-out entry closes in several legs. Bootstrapping those legs as independent trades artificially suppresses variance and understates drawdown, because legs from one entry share the same directional bet. `collapse_scale_out_legs()` groups legs by entry into whole trades first and leaves out an entry when any of its legs has no result, rather than imputing it.

### 4.3 Vectorized Engine & Absorbing Ruin Floor

The simulator draws an `(n_sim, n_trades)` matrix via `np.random.default_rng(seed).choice(..., replace=True)` and accumulates paths in a single vectorized pass. Rather than allowing paths to rebound after breaching insolvency, an **absorbing ruin floor** freezes any ruined trajectory at its first breach value using `np.maximum.accumulate` and `np.take_along_axis`.

Executing **5,000 paths × 60 trades completes in 23.4 ms** (`10,000` paths in `28.9 ms` on the single-machine benchmark environment noted above), which makes post-run diagnostics and position-sizing sweeps cheap. The sizing sweep divides each trade by the contracts it was opened with, so its axis is contracts rather than multiples of the backtested size, and recomputes per-order commission minimums at each size:

```python
# Condensed from src/analysis/monte_carlo.py (_simulate_equity_curves)
rng = np.random.default_rng(seed)
samples = rng.choice(pnl_array, size=(n_sim, len(pnl_array)), replace=True)
raw_paths = initial_capital + np.cumsum(samples, axis=1)

# Absorbing ruin floor: once a path crosses ruin_floor, freeze it at first breach
is_ruined = raw_paths <= ruin_floor
ever_ruined = np.maximum.accumulate(is_ruined, axis=1)
first_ruin_idx = np.argmax(is_ruined, axis=1)
ruin_values = np.take_along_axis(raw_paths, first_ruin_idx[:, np.newaxis], axis=1)
any_ruined = np.any(is_ruined, axis=1)
raw_paths = np.where(ever_ruined & any_ruined[:, np.newaxis], ruin_values, raw_paths)
```

Drawdown is measured from the starting capital, so a path that opens with losses counts them. A resampled distribution also inherits the limits of its sample: a few dozen trades cannot establish a persistent edge.

### 4.4 Multiple-Testing & Leakage Controls

Beyond bootstrap resampling, the analytics and research packages enforce three anti-overfitting guardrails:
- **Probabilistic Sharpe Ratio (PSR):** Adjusts observed Sharpe for sample size, Fisher-Pearson skewness, and Pearson kurtosis.
- **Deflated Sharpe Ratio (DSR):** Benchmarks observed Sharpe against the expected maximum Sharpe under `N` independent trials (Bailey & López de Prado, using Acklam's rational approximation for `Φ⁻¹` with `N` counted from the candidates of a sealed experiment).
- **Purged & Embargoed Cross-Validation (`src/afml/`):** Eliminates label-interval overlap across train/test splits (including intervals spanning the full test window), applies fold-only fractional-differentiation fitting, and resolves intrabar triple-barrier ties conservatively.

---

## 5. Verification Strategy

The offline suite holds **74 test files (`1,809` tests)**, all run with `pytest --disable-socket`.

| Area | Location | What it checks |
|---|---|---|
| **Execution and accounting** | `tests/backtest/`, `tests/test_offline.py` | Cash accounting, cash-secured short collateral, next-bar-open deferral, hold and ratchet timing, next-minute fills, staleness limits, scale-out ladders |
| **Options** | `tests/options/` | Symbol construction, expiry rolls, session expiry, Black-Scholes put-call parity and Greeks consistency |
| **Data and indicators** | `tests/data/`, `tests/indicators/`, `tests/features/`, `tests/factory/` | Loaders, aggregation, cache handling, indicator values |
| **Statistics and research** | `tests/analysis/`, `tests/afml/`, `tests/experiments/`, `tests/optimization/`, `tests/research/` | Metrics, Monte Carlo ruin floor, deflated Sharpe, purged cross-validation, walk-forward selection |
| **Runs and results** | `tests/main_runner/`, `tests/results/`, `tests/utils/` | Runners, atomic artifacts, catalog, provenance, calendars |

### Post-Mortem: 1-Minute Lookahead & Same-Bar Phantom Exits
- **Failure Mode:** A fill-path verification pass on an early backtest prototype uncovered inflated in-sample returns prior to scaling.
- **Root Cause:** Tracing bar-to-option lookup timestamps surfaced three independent timing bugs: (1) entering options at the 1-minute bar's *close* at timestamp `T` (effectively peeking ~1 minute into the future), (2) looking up 5-minute mark-to-market closes via `searchsorted(T, "right") - 1` instead of the end of window `[T, T+5m)`, and (3) allowing intrabar stop/target exits to fire on the same bar as entry.
- **Fix:** Buffered entries into `pending_entry` (deferring entry execution to bar `t+1`), changed the option fill lookup inside that bar window to require an exact opening-minute print (skip the entry if missing), scanned `[T, T+5m)` for the last bar's close, and added `min_hold_minutes` / `stop_ratcheted_at` exit guards in `check_exit()`.
- **Outcome:** The three bugs all flattered results, so tuning parameters before fixing them would have selected for the bugs. **Correctness verification must precede parameter tuning.**

---

## 6. Key Tradeoffs, Known Limitations & What I Would Build Next

| Tradeoff / Limitation | Current State | Rationale or Next Step |
|---|---|---|
| **Bar-level fills vs. L2 order-book simulation** | Engine uses observed 1-min/5-min bars, staleness checks, and flat per-contract spread slippage. | Keeps historical simulation tractable and reproducible. **Next step:** build a quote-replay adapter wiring top-of-book NBBO liquidity verification directly into `BacktestEngine` when tick/NBBO feeds are available. |
| **Trade-level vs. bar-level block bootstrap** | `monte_carlo.py` resamples whole closed trades with replacement. | Fast (`23.4 ms` for 5k paths) and shows how far results could vary with other samples of the same trades, but cannot synthesize unseen volatility regimes or autocorrelation breaks. **Next step:** add optional stationary block bootstrap for longer histories. |
| **Python/NumPy runtime vs. compiled core** | Single-threaded Python loop over pre-extracted NumPy arrays + per-day cache. | `~213k–219k bars/sec` (equities) and `~21.0k–27.4k bars/sec` (warm-cache options) is fast enough for interactive research. **Next step:** automate a continuous synthetic benchmark harness rather than relying on ad-hoc runs, and consider compiled kernels only if parameter sweeps saturate CPU. |
