"""Run the engine offline with generated prices or caller-supplied equity bars."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.metrics import compute_metrics
from src.backtest.engine import BacktestEngine
from src.signals import load_strategy_modules
from src.utils.config_utils import load_config
from src.utils.strategy_config import build_strategy_configs


def example_config(mode):
    return {
        "strategy": {
            "trade_mode": mode,
            "initial_capital": 10000,
            "signal_system": "column",
        },
        "position": {"contracts_per_trade": 1},
        "exits": {
            "profit_target_pct": 17,
            "stop_loss_pct": 12,
            "opposite_signal": True,
        },
        "options": {"strike_selection": "ATM", "target_dte": 0},
        "costs": {"commission_per_contract": 0.05},
    }


def example_bars():
    times = pd.date_range(
        "2024-01-03 09:30", periods=60, freq="5min", tz="America/New_York"
    )
    x = np.arange(len(times))
    price = 100 + np.sin(x / 3)
    return pd.DataFrame(
        dict(
            open=price,
            high=price + 0.2,
            low=price - 0.2,
            close=price + 0.1,
            volume=100,
            signal=np.resize([1, 0, 0, -1, 0, 0], len(times)),
        ),
        index=times,
    )


class ExampleQuotes:
    """Generated one-minute premiums for exercising fills, without a pricing model."""

    def load_option_bars(self, symbol, start, end):
        times = pd.date_range(start, end, freq="min")
        premium = 2 + 0.12 * np.sin(np.arange(len(times)) / 5)
        return pd.DataFrame(
            dict(
                open=premium,
                high=premium + 0.02,
                low=premium - 0.02,
                close=premium,
                volume=100,
            ),
            index=times,
        )


def run(mode="equities", *, bars=None, config=None):
    synthetic = bars is None
    if not synthetic and mode != "equities":
        raise ValueError("Use an injected options loader for external option data")
    if synthetic:
        bars = example_bars()
    if (
        not isinstance(bars.index, pd.DatetimeIndex)
        or bars.index.tz is None
        or bars.empty
        or bars.index.hasnans
        or not bars.index.is_monotonic_increasing
        or not bars.index.is_unique
    ):
        raise ValueError("Expected increasing unique timezone-aware bar timestamps")
    if not np.isfinite(
        bars[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("OHLCV fields must be finite")
    config = example_config(mode) if config is None else config
    if "strategies" in config:
        expanded = build_strategy_configs(config)
        if len(expanded) != 1:
            raise ValueError(
                f"Offline CLI requires exactly 1 enabled strategy when 'strategies' is configured (found {len(expanded)})"
            )
        config = expanded[0]
    if (config.get("strategy") or {}).get("trade_mode") != mode:
        raise ValueError("Config strategy.trade_mode must match the selected mode")
    loader = ExampleQuotes() if mode == "options" else None
    engine = BacktestEngine(
        config, bars.tz_convert("America/New_York"), options_loader=loader
    )
    return engine.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["equities", "options"], default="equities")
    parser.add_argument(
        "--csv", type=Path, help="Equities only. Use ISO timestamps with UTC offsets."
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--strategy-module", action="append", default=[], metavar="MODULE",
        help="Import a trusted module that registers strategies (repeatable)",
    )
    parser.add_argument(
        "--output", type=Path, help="A new directory for trades and equity"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"--output must be a new directory: {args.output} exists")
    load_strategy_modules(args.strategy_module)
    bars = None
    if args.csv:
        bars = pd.read_csv(args.csv)
        stamps = bars.pop("timestamp")
        if not stamps.astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
            parser.error("Each timestamp needs a UTC offset")
        bars.index = pd.to_datetime(stamps, utc=True, format="mixed")
    book = run(
        args.mode, bars=bars, config=load_config(args.config) if args.config else None
    )
    trades, curve = book.get_trade_log(), book.get_equity_df()
    print(
        f"{args.mode}: {len(trades)} closed trades, ending equity {book.get_equity():.2f}"
    )
    if not trades.empty:
        metrics = compute_metrics(trades, curve)
        # Without a losing trade the ratio is undefined.
        factor = (
            metrics.get("profit_factor") if (trades.pnl < 0).any() else "n/a (no losses)"
        )
        print(f"Net P&L {trades.pnl.sum():.2f}, profit factor {factor}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        trades.to_csv(args.output / "backtest.csv", index=False)
        curve.to_csv(args.output / "equity.csv")


if __name__ == "__main__":
    main()
