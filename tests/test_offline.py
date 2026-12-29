import importlib
import pkgutil
import sys

import pandas as pd
import pytest

import src
from main_runner.offline import example_bars, example_config, main, run
from src.backtest.portfolio import Portfolio
from src.features.iv_surface import list_sessions_from_equities
from src.optimization.ga_optimizer import inject_ga_params, run_ga


@pytest.mark.parametrize("mode", ["equities", "options"])
def test_example(mode):
    first = run(mode)
    second = run(mode)
    assert first.closed_trades and not first.positions
    assert set(first.get_trade_log().trade_mode) == {mode}
    pd.testing.assert_frame_equal(first.get_trade_log(), second.get_trade_log())
    assert first.get_equity() == pytest.approx(first.get_equity_df().equity.iloc[-1])


def test_offline_csv(tmp_path, monkeypatch):
    path = tmp_path / "bars.csv"
    bars = example_bars()
    bars.to_csv(path, index_label="timestamp")
    output = tmp_path / "report"
    monkeypatch.setattr(
        sys, "argv", ["quantengine", "--csv", str(path), "--output", str(output)]
    )
    main()
    assert len(pd.read_csv(output / "backtest.csv")) == len(run().closed_trades)
    assert list_sessions_from_equities(
        tmp_path, bars.index[0].date(), bars.index[-1].date()
    ) == [bars.index[0].date()]
    with pytest.raises(SystemExit):
        main()


def test_reject_bad_input():
    with pytest.raises(ValueError):
        run(bars=example_bars().iloc[::-1])
    with pytest.raises(ValueError):
        run(bars=example_bars().assign(signal=2))
    with pytest.raises(ValueError):
        run("options", bars=example_bars())


def test_ga(tmp_path):
    class Evaluator:
        eval_count = cache_hits = 0

        def evaluate(self, params, apply_fn):
            self.eval_count += 1
            cfg = apply_fn({}, params)
            assert cfg["exits"] == params
            return {"trade_sharpe": 1, "total_trades": 100}

    population, logs, evaluations = run_ga(
        Evaluator(), population_size=6, generations=2, checkpoint_dir=str(tmp_path)
    )
    assert len(population) == 6 and logs and evaluations
    assert inject_ga_params({}, {"x": 1}) == {"exits": {"x": 1}}


def test_import_core():
    for item in pkgutil.walk_packages(src.__path__, "src."):
        importlib.import_module(item.name)


def test_policy_hooks():
    from main_runner.offline import example_config
    from src.backtest.engine import BacktestEngine
    from src.backtest.trade_logic import check_exit

    cfg = example_config("equities")
    bars = example_bars()
    blocked = BacktestEngine(
        cfg, bars, entry_filter=lambda df: pd.Series(False, index=df.index)
    )
    assert not blocked.run().closed_trades
    with pytest.raises(ValueError, match="aligned boolean"):
        BacktestEngine(cfg, bars, entry_filter=lambda df: pd.Series([True]))
    calls = []

    def rule(pos, bar, settings, **kwargs):
        calls.append(bar.timestamp)
        return check_exit(pos, bar, settings, **kwargs)

    book = BacktestEngine(cfg, bars, exit_rule=rule).run()
    assert calls and book.closed_trades


def _rising_bars():
    bars = example_bars()
    bars["open"] = bars["close"] = [100 + 0.1 * i for i in range(len(bars))]
    bars["high"], bars["low"] = bars.close + 0.05, bars.close - 0.05
    bars["signal"] = 0
    bars.iloc[1, bars.columns.get_loc("signal")] = 1
    return bars


class _RisingQuotes:
    def load_option_bars(self, symbol, start, end):
        times = pd.date_range(start, end, freq="min")
        price = [2 + 0.01 * i for i in range(len(times))]
        return pd.DataFrame(
            dict(open=price, high=price, low=price, close=price, volume=1), index=times
        )


@pytest.mark.parametrize(
    "mode, intrabar", [("equities", True), ("options", True), ("options", False)]
)
@pytest.mark.parametrize("direction", [1, -1])
def test_custom_exit_rule_sees_and_leaves_a_marked_position(mode, intrabar, direction):
    from src.backtest.engine import BacktestEngine

    cfg = example_config(mode)
    cfg["exits"] = {"profit_target_pct": 5000, "stop_loss_pct": 99, "eod_close": False}
    cfg["options"]["dte_buffer_minutes"] = 0
    if mode == "options":
        cfg["exits"]["zero_dte_safeguard"] = False
    cfg["backtest"] = {"intrabar_1min": intrabar}
    bars = _rising_bars()
    bars["signal"] *= direction
    seen = []

    def hold(pos, bar, settings, **kwargs):
        seen.append((bar.close, pos.current_price))
        return None

    def book(rule):
        loader = _RisingQuotes() if mode == "options" else None
        return BacktestEngine(cfg, bars, exit_rule=rule, options_loader=loader).run()

    expected, actual = book(None), book(hold)
    pd.testing.assert_frame_equal(actual.get_trade_log(), expected.get_trade_log())
    pd.testing.assert_frame_equal(actual.get_equity_df(), expected.get_equity_df())
    assert actual.get_equity_df().equity.nunique() > 50
    if mode == "equities":
        assert seen and all(close == mark for close, mark in seen)


@pytest.mark.parametrize("price", [float("nan"), float("inf"), -1.0])
def test_custom_exit_rule_with_an_invalid_fill_is_rejected(price):
    from src.backtest.engine import BacktestEngine
    from src.backtest.trade_logic import ExitResult

    engine = BacktestEngine(
        example_config("equities"),
        _rising_bars(),
        exit_rule=lambda *args, **kwargs: ExitResult("time", price),
    )
    with pytest.raises(ValueError, match="invalid fill price"):
        engine.run()


@pytest.mark.parametrize("mode", ["equities", "options"])
@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo", "US/Eastern"])
def test_engine_results_do_not_depend_on_the_bar_timezone(mode, zone):
    from main_runner.offline import ExampleQuotes
    from src.backtest.engine import BacktestEngine
    from tests.conftest import MockStrategy

    def book(bars, strategy=None):
        loader = ExampleQuotes() if mode == "options" else None
        return BacktestEngine(
            example_config(mode), bars, strategy=strategy, options_loader=loader
        ).run()

    expected, bars = book(example_bars()), example_bars().tz_convert(zone)
    # MockStrategy returns its own frame, so it also covers a strategy that
    # hands back bars in another timezone.
    for actual in (book(bars), book(bars, MockStrategy(bars, bars.signal))):
        assert not actual.get_trade_log().empty
        pd.testing.assert_frame_equal(actual.get_trade_log(), expected.get_trade_log())
        pd.testing.assert_frame_equal(actual.get_equity_df(), expected.get_equity_df())
    assert str(bars.index.tz) == zone


@pytest.mark.parametrize("kind", ["naive", "reversed", "duplicate", "rows", "nan"])
def test_engine_rejects_unusable_bars(kind):
    from src.backtest.engine import BacktestEngine

    bars = example_bars()
    bad = {
        "naive": lambda: bars.tz_localize(None),
        "reversed": lambda: bars.iloc[::-1],
        "duplicate": lambda: pd.concat([bars.iloc[:1], bars]),
        "rows": lambda: bars.reset_index(drop=True),
        "nan": lambda: bars.assign(close=bars.close.where(bars.close > bars.close.min())),
    }[kind]()
    with pytest.raises(ValueError, match="timezone-aware|must be finite"):
        BacktestEngine(example_config("equities"), bad)


def test_options_reject_bars_shorter_than_the_option_scan():
    from src.backtest.engine import BacktestEngine

    bars = example_bars()
    bars.index = pd.date_range(bars.index[0], periods=len(bars), freq="1min")
    with pytest.raises(ValueError, match="five-minute bars"):
        BacktestEngine(example_config("options"), bars)


def test_custom_intrabar_rule():
    from main_runner.offline import ExampleQuotes, example_config
    from src.backtest.engine import BacktestEngine

    calls = []

    def scan(position, window, exits):
        calls.append(len(window))
        return None

    BacktestEngine(
        example_config("options"),
        example_bars(),
        options_loader=ExampleQuotes(),
        intrabar_rule=scan,
    ).run()
    assert calls and min(calls) > 0


def test_custom_regime_provider():
    from main_runner.offline import example_config
    from src.backtest.engine import BacktestEngine

    cfg = example_config("options")
    cfg["position"].update(
        sizing_mode="vol_regime",
        vol_regime=dict(
            window=7,
            min_prior=3,
            min_contracts=1,
            max_contracts=6,
            low_contracts=2,
            mid_contracts=4,
            high_contracts=6,
        ),
    )
    engine = BacktestEngine(
        cfg,
        example_bars(),
        regime_provider=lambda df, settings: pd.Series("MID", index=df.index),
    )
    assert engine._compute_shares(100, engine.data.index[0]) == 4
    with pytest.raises(ValueError, match="aligned sizing"):
        BacktestEngine(
            cfg,
            example_bars(),
            regime_provider=lambda df, settings: pd.Series("unknown", index=df.index),
        )


def test_parameters_must_be_supplied():
    from src.indicators import compute_smi, compute_williams_r
    from src.utils.config_schema import ConfigSchema
    from main_runner.offline import example_config

    for indicator in (compute_smi, compute_williams_r):
        with pytest.raises(TypeError):
            indicator(example_bars())
    for section, key in [
        ("exits", "profit_target_pct"),
        ("exits", "stop_loss_pct"),
        ("options", "target_dte"),
    ]:
        cfg = example_config("options")
        del cfg[section][key]
        with pytest.raises(ValueError, match=key):
            ConfigSchema.model_validate(cfg)


def test_release_config_defaults():
    from src.utils.config_schema import validate_config
    from src.backtest.trade_logic import build_exit_config
    from src.constants import DEFAULT_EOD_CUTOFF

    cfg = dict(
        exits=dict(profit_target_pct=1, stop_loss_pct=2),
        costs=dict(slippage_pct=0.1),
        data=dict(max_exit_mark_staleness_minutes=3),
        options=dict(strike_search_count=6),
    )
    schema = validate_config(cfg)
    exits = build_exit_config(cfg)
    assert schema.exits.eod_cutoff_time == exits.eod_cutoff_time == DEFAULT_EOD_CUTOFF
    assert (
        schema.exits.zero_dte_cutoff_time
        == exits.zero_dte_cutoff_time
        == DEFAULT_EOD_CUTOFF
    )
    cfg["backtest"] = {"eod_cutoff_time": "14:30"}
    assert (
        validate_config(cfg).exits.eod_cutoff_time
        == build_exit_config(cfg).eod_cutoff_time
        == "14:30"
    )


def test_download_consent(tmp_path, monkeypatch):
    from src.data.provider import create_provider
    from src.data import databento_loader
    from unittest.mock import Mock

    download = Mock(side_effect=RuntimeError("authorized"))
    monkeypatch.setattr(databento_loader, "download_databento_equities", download)
    cfg = {
        "strategy": {"symbol": "XYZ"},
        "data": {
            "data_source": "databento",
            "databento_equities_dir": str(tmp_path / "bars"),
        },
    }
    for flag in (None, False, "false", True):
        if flag is not None:
            cfg["data"]["allow_download"] = flag
        with pytest.raises(
            RuntimeError if flag is True else FileNotFoundError,
            match="authorized" if flag is True else "allow_download",
        ):
            create_provider(cfg).ensure_data("2024-01-02", "2024-01-03", 0)
    download.assert_called_once()
    assert download.call_args.kwargs["symbol"] == "XYZ"


def test_symbol_resolution_and_gex(tmp_path):
    from src.data import resolve_underlying
    from src.indicators.regime.gex import _load_oi_csv, _load_greeks_csv

    cfg = {"data": {"databento_equities_dir": "data/ABC/5min/"}}
    assert resolve_underlying(cfg) == "ABC"
    cfg["strategy"] = {"symbol": "XYZ"}
    assert resolve_underlying(cfg) == "XYZ"
    for section, load in (("oi", _load_oi_csv), ("greeks", _load_greeks_csv)):
        folder = tmp_path / section / "XYZ"
        folder.mkdir(parents=True)
        (folder / "20240102.csv").write_text("strike,gamma\n10,0.5\n")
        assert load("20240102", tmp_path, "XYZ").iloc[0].strike == 10


def test_json_checkpoint(tmp_path):
    import json
    from src.optimization.ga_optimizer import _save_checkpoint
    from types import SimpleNamespace

    class Individual(list):
        fitness = SimpleNamespace(values=(1.5,))

    _save_checkpoint([Individual([1, 2])], [{"gen": 1}], 1, tmp_path)
    payload = json.loads((tmp_path / "checkpoint_gen1.json").read_text())
    assert payload["population"] == [{"genes": [1, 2], "fitness": [1.5]}]


def test_register_strategy_lifecycle():
    from main_runner.offline import example_config
    from src.backtest.engine import BacktestEngine
    from src.signals import (
        SignalStrategy,
        create_strategy,
        register_strategy,
        registered_strategies,
        unregister_strategy,
    )

    class AlwaysFlat(SignalStrategy):
        def compute_indicators(self, df, config):
            return df.copy()

        def generate_signals(self, df, config):
            return pd.Series(0, index=df.index, dtype=int)

    class AlwaysLong(SignalStrategy):
        def compute_indicators(self, df, config):
            return df.copy()

        def generate_signals(self, df, config):
            return pd.Series(1, index=df.index, dtype=int)

    name = "custom_offline_test_strategy"
    with pytest.raises(ValueError, match="Cannot override built-in"):
        register_strategy("demo", AlwaysFlat)
    with pytest.raises(ValueError, match="non-empty"):
        register_strategy("   ", AlwaysFlat)
    with pytest.raises(TypeError, match="subclass or callable"):
        register_strategy(name, object)
    with pytest.raises(ValueError, match="register_strategy"):
        create_strategy({"strategy": {"signal_system": name}})

    try:
        register_strategy(name, AlwaysFlat)
        assert name in registered_strategies()
        cfg = example_config("equities")
        cfg["strategy"]["signal_system"] = name
        assert isinstance(create_strategy(cfg), AlwaysFlat)
        assert not BacktestEngine(cfg, example_bars()).run().closed_trades

        with pytest.raises(ValueError, match="already registered"):
            register_strategy(name, AlwaysLong)

        register_strategy(name, lambda c: AlwaysLong(), overwrite=True)
        assert isinstance(create_strategy(cfg), AlwaysLong)

        register_strategy(name, lambda: AlwaysFlat(), overwrite=True)
        assert isinstance(create_strategy(cfg), AlwaysFlat)

        register_strategy(name, lambda: "not_a_strategy", overwrite=True)
        with pytest.raises(TypeError, match="SignalStrategy"):
            create_strategy(cfg)
    finally:
        if name in registered_strategies():
            unregister_strategy(name)

    assert name not in registered_strategies()
    with pytest.raises(ValueError, match="Cannot unregister built-in"):
        unregister_strategy("column")


def test_import_strategy_class_and_factories(tmp_path, monkeypatch):
    from src.signals import DemoStrategy, create_strategy

    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "example_factories.py").write_text(
        "from src.signals import DemoStrategy\n"
        "def make(config):\n"
        "    assert config['strategy']['label'] == 'custom'\n"
        "    return DemoStrategy()\n"
        "def empty():\n"
        "    return DemoStrategy()\n"
    )
    try:
        for attr in ("DemoStrategy", "make", "empty"):
            cfg = {"strategy": {"label": "custom", "signal_system": f"example_factories:{attr}"}}
            assert isinstance(create_strategy(cfg), DemoStrategy)
    finally:
        sys.modules.pop("example_factories", None)


@pytest.mark.parametrize("spec,error,match", [
    (":Example", ValueError, "module:ClassOrFactory"),
    ("src.signals:", ValueError, "module:ClassOrFactory"),
    ("src.signals:DemoStrategy:extra", ValueError, "module:ClassOrFactory"),
    ("missing_strategy_package.sub:Example", ValueError, "strategy module"),
    ("src.signals:Missing", ValueError, "Missing"),
    ("src.signals:__all__", TypeError, "subclass or callable"),
    ("builtins:dict", TypeError, "subclass or callable"),
    ("src.signals:registered_strategies", TypeError, "expected a SignalStrategy"),
])
def test_invalid_strategy_imports(spec, error, match):
    from src.signals import create_strategy

    with pytest.raises(error, match=match):
        create_strategy({"strategy": {"signal_system": spec}})


def test_load_strategy_modules(tmp_path, monkeypatch):
    from src.signals import DemoStrategy, create_strategy, load_strategy_modules, unregister_strategy

    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "example_registration.py").write_text(
        "from src.signals import DemoStrategy, register_strategy\n"
        "register_strategy('example_registered', DemoStrategy)\n"
    )
    load_strategy_modules(None)
    with pytest.raises(ValueError, match="dotted"):
        load_strategy_modules(["invalid:spec"])
    load_strategy_modules(["example_registration"])
    try:
        cfg = {"strategy": {"signal_system": "example_registered"}}
        assert isinstance(create_strategy(cfg), DemoStrategy)
    finally:
        unregister_strategy("example_registered")
        sys.modules.pop("example_registration", None)


@pytest.mark.parametrize("by_name", [True, False])
def test_offline_strategy_in_fresh_process(tmp_path, monkeypatch, by_name):
    import os
    import subprocess
    import yaml
    from main_runner.offline import example_config

    pkg = tmp_path / "example_plugins"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    (pkg / "first.py").write_text(
        "from src.signals import DemoStrategy, register_strategy\n"
        "register_strategy('first_custom', DemoStrategy)\n"
    )
    (pkg / "second.py").write_text(
        "from src.signals import DemoStrategy, register_strategy, registered_strategies\n"
        "assert 'first_custom' in registered_strategies()\n"
        "register_strategy('second_custom', DemoStrategy)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.getenv("PYTHONPATH", ""))
    cfg = example_config("equities")
    cfg["strategy"]["signal_system"] = "second_custom" if by_name else "example_plugins.first:DemoStrategy"
    config = tmp_path / "example.yaml"
    config.write_text(yaml.safe_dump(cfg))
    args = [sys.executable, "-B", "-m", "main_runner.offline", "--config", str(config)]
    if by_name:
        args.extend(["--strategy-module", "example_plugins.first",
                     "--strategy-module", "example_plugins.second"])
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "equities:" in result.stdout


@pytest.mark.parametrize("enabled", ["false", 0, None])
def test_strategy_enabled_flag_must_be_a_boolean(enabled):
    from main_runner.offline import example_config
    from src.utils.strategy_config import build_strategy_configs

    config = {
        **example_config("equities"),
        "strategies": [{"enabled": True, "strategy": {"label": "s0"}}],
    }
    assert len(build_strategy_configs(config)) == 1
    config["strategies"][0]["enabled"] = enabled
    with pytest.raises(ValueError, match="enabled"):
        build_strategy_configs(config)
    config["strategies"][0]["enabled"] = False
    assert build_strategy_configs(config) == []


def test_bad_times_strategy_names_and_quoted_data_settings_are_rejected():
    from pydantic import ValidationError
    from src.signals import SignalStrategy, register_strategy
    from src.utils.config_schema import validate_config

    base = {"exits": {"profit_target_pct": 25, "stop_loss_pct": 15}}
    for bad_time in ("14:60", "25:00", 940, "bad"):
        with pytest.raises(ValidationError):
            validate_config({**base, "exits": {**base["exits"], "eod_cutoff_time": bad_time}})
        with pytest.raises(ValidationError):
            validate_config({**base, "backtest": {"eod_cutoff_time": bad_time}})
        with pytest.raises(ValidationError):
            validate_config({**base, "backtest": {"entry_start_time": bad_time}})
        with pytest.raises(ValidationError):
            validate_config({**base, "backtest": {"entry_end_time": bad_time}})

    class Dummy(SignalStrategy):
        def compute_indicators(self, df, config):
            return df

        def generate_signals(self, df, config):
            return df["close"] * 0

    with pytest.raises(ValueError, match=":"):
        register_strategy("pkg:Dummy", Dummy)

    from main_runner.offline import example_bars, example_config, run as run_offline
    from src.utils.config_schema import DataSection

    with pytest.raises(ValidationError):
        DataSection.model_validate({"max_option_staleness_minutes": "5"})
    with pytest.raises(ValidationError):
        DataSection.model_validate({"max_exit_mark_staleness_minutes": "30"})

    single_cfg = {
        **example_config("equities"),
        "strategies": [{"enabled": True, "strategy": {"label": "s0"}}],
    }
    assert run_offline("equities", bars=example_bars(), config=single_cfg) is not None

    multi_cfg = {
        **example_config("equities"),
        "strategies": [
            {"enabled": True, "strategy": {"label": "s0"}},
            {"enabled": True, "strategy": {"label": "s1"}},
        ],
    }
    with pytest.raises(ValueError, match="exactly 1 enabled strategy"):
        run_offline("equities", bars=example_bars(), config=multi_cfg)


@pytest.mark.parametrize(
    "mode, section, values",
    [
        ("equities", "position", {"sizing_mode": "percent", "sizing_pct": 50}),
        ("equities", "position", {"sizing_pct": 50}),
        ("options", "options", {"strike_selection": "otm"}),
        ("options", "options", {"strike_selection": "3_OTM"}),
        ("options", "options", {"target_delta": 0.3}),
        ("options", "options", {"strike_interval": 0}),
        ("options", "options", {"strike_selection": "target_delta"}),
        ("options", "position", {"sizing_mode": "equity_pct", "sizing_pct": 50}),
        ("equities", "costs", {"commission": 5}),
        ("equities", "costs", {"commission_min_per_order": -1}),
        ("equities", "costs", {"slippage_sl_overshoot_pct": -1}),
        ("equities", "exits", {"trailing_stop": True, "trailing_gap_pct": 2}),
        ("options", "exits", {"trailing_stop": True}),
        ("equities", "exits", {"atr_period": 10}),
        ("equities", "strategy", {"selection_family": "x"}),
        ("equities", "backtest", {"dsr_experiment_id": "x"}),
        ("options", "costs", {"slippage_pct": 5}),
        ("equities", "costs", {"slippage_per_contract": 5}),
        ("equities", "costs", {"slippage_pct_of_premium": 5}),
        ("equities", "costs", {"slippage_sl_overshoot_pct": 5}),
        ("equities", "strategy", {"timeframe": "banana"}),
        ("equities", "strategy", {"initial_capital": -5}),
        ("equities", "strategy", {"initial_capital": 0}),
        ("equities", "strategy", {"initial_capital": float("inf")}),
        ("options", "exits", {"trailing_gap_pct": 5}),
        ("options", "exits", {"trailing_activate_pct": 5}),
    ],
)
def test_settings_without_effect_are_rejected(mode, section, values):
    cfg = example_config(mode)
    run(mode, config=cfg)
    cfg[section] = {**cfg.get(section, {}), **values}
    with pytest.raises(ValueError):
        run(mode, config=cfg)


def test_scale_out_with_percentage_sizing_is_rejected_before_the_run():
    cfg = example_config("equities")
    cfg["position"] = {
        "sizing_mode": "equity_pct", "sizing_pct": 50, "contracts_per_trade": 2,
    }
    cfg["scale_out"] = {"enabled": True, "tp_ladder": [10, 20]}
    with pytest.raises(ValueError, match="does not support scale_out"):
        run("equities", config=cfg)


def test_target_delta_selection_accepts_its_delta():
    cfg = example_config("options")
    cfg["options"].update(strike_selection="target_delta", target_delta=0.3)
    run("options", config=cfg)


def test_existing_output_directory_fails_before_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("main_runner.offline.run", lambda *a, **k: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["quantengine", "--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        main()
    assert "new directory" in capsys.readouterr().err


@pytest.mark.parametrize("pnl, shown", [([5.0], "n/a"), ([5.0, -2.5], "2.0")])
def test_profit_factor_is_not_a_number_without_a_loss(monkeypatch, capsys, pnl, shown):
    book = Portfolio(1_000)
    day = pd.Timestamp("2024-01-03 10:00", tz="America/New_York")
    book.closed_trades = [
        {"entry_time": day, "exit_time": day, "pnl": x, "pnl_pct": x} for x in pnl
    ]
    for equity in (1_000, 1_000 + sum(pnl)):
        book.equity_curve.append({"timestamp": day, "equity": equity, "cash": equity})
    monkeypatch.setattr("main_runner.offline.run", lambda *a, **k: book)
    monkeypatch.setattr(sys, "argv", ["quantengine"])
    main()
    assert f"profit factor {shown}" in capsys.readouterr().out


def test_gene_mutation_probability_is_used():
    from src.optimization.ga_optimizer import _build_toolbox

    for probability, changed in ((0.0, False), (1.0, True)):
        toolbox = _build_toolbox(probability)
        genome = toolbox.individual()
        before = list(genome)
        toolbox.mutate(genome)
        assert (list(genome) != before) is changed


@pytest.mark.parametrize("text", ["", "# only a comment\n", "- a list\n"])
def test_config_file_without_settings_is_rejected(tmp_path, monkeypatch, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    monkeypatch.setattr(sys, "argv", ["quantengine", "--config", str(path)])
    with pytest.raises(ValueError, match="nonempty config mapping"):
        main()


@pytest.mark.parametrize("mode", ["equities", "options"])
@pytest.mark.parametrize("bad", [2, -2, 0.5, float("nan"), float("inf")])
def test_strategy_signal_outside_the_contract_is_rejected(mode, bad):
    from src.backtest.engine import BacktestEngine
    from tests.conftest import MockStrategy

    bars = example_bars()
    signal = pd.Series(0.0, index=bars.index)
    signal.iloc[3] = bad
    with pytest.raises(ValueError, match="must return -1, 0 or 1"):
        BacktestEngine(example_config(mode), bars, strategy=MockStrategy(bars, signal))


def test_strategy_signal_on_another_index_is_rejected():
    from src.backtest.engine import BacktestEngine
    from tests.conftest import MockStrategy

    bars = example_bars()
    signal = pd.Series(1, index=range(len(bars)))
    with pytest.raises(ValueError, match="must return -1, 0 or 1"):
        BacktestEngine(
            example_config("equities"), bars, strategy=MockStrategy(bars, signal)
        )


@pytest.mark.parametrize("mode", ["equities", "options"])
@pytest.mark.parametrize("freq", ["6min", "10min", "15min", "30min", "1h", "1D"])
def test_bars_longer_than_five_minutes_are_rejected(mode, freq):
    from src.backtest.engine import BacktestEngine

    bars = example_bars()
    bars.index = pd.date_range(bars.index[0], periods=len(bars), freq=freq)
    with pytest.raises(ValueError, match="longer than five minutes"):
        BacktestEngine(example_config(mode), bars)


@pytest.mark.parametrize("mode", ["equities", "options"])
def test_missing_bars_do_not_look_like_longer_bars(mode):
    from main_runner.offline import ExampleQuotes
    from src.backtest.engine import BacktestEngine

    bars = example_bars()
    for gappy in (bars.drop(bars.index[[3, 4, 9, 20, 21, 22, 40]]), bars.iloc[[0, 2]]):
        loader = ExampleQuotes() if mode == "options" else None
        BacktestEngine(example_config(mode), gappy, options_loader=loader).run()


def test_one_minute_equity_bars_close_at_the_end_of_the_day():
    from src.backtest.engine import BacktestEngine

    index = pd.date_range("2024-01-03 09:30", "2024-01-03 15:59", freq="min", tz="America/New_York")
    bars = pd.DataFrame(
        dict(open=100.0, high=100.0, low=100.0, close=100.0, volume=1, signal=0),
        index=index,
    )
    bars.iloc[1, bars.columns.get_loc("signal")] = 1
    trade = BacktestEngine(example_config("equities"), bars).run().get_trade_log().iloc[0]
    assert trade.exit_reason == "eod_close"


@pytest.mark.parametrize(
    "costs",
    [
        {},
        {"commission_per_contract": 0.005},
        {"slippage_pct": 0.01},
        {"commission_min_per_order": 1.0},
        {"commission_per_contract": 0.5, "slippage_pct": 0.2, "commission_min_per_order": 5.0},
    ],
)
@pytest.mark.parametrize("direction", [1, -1])
def test_full_equity_sizing_leaves_room_for_costs(costs, direction):
    from src.backtest.engine import BacktestEngine

    cfg = example_config("equities")
    cfg["position"] = {"sizing_mode": "equity_pct", "sizing_pct": 100}
    cfg["costs"] = costs
    bars = example_bars()
    bars["signal"] *= direction
    engine = BacktestEngine(cfg, bars)
    trades = engine.run().get_trade_log()
    statuses = {record["status"] for record in engine.entry_attempt_records}
    assert statuses == {"filled"} and len(trades) > 5

    first = trades.iloc[0]
    notional = first.entry_price * first.contracts
    commission = max(
        costs.get("commission_per_contract", 0) * first.contracts,
        costs.get("commission_min_per_order", 0),
    )
    spent = notional * (1 + costs.get("slippage_pct", 0) / 100) + commission
    assert spent == pytest.approx(10_000, abs=1)


def test_costs_do_not_change_smaller_equity_percentages():
    from src.backtest.engine import BacktestEngine

    cfg = example_config("equities")
    cfg["position"] = {"sizing_mode": "equity_pct", "sizing_pct": 50}
    cfg["costs"] = {"slippage_pct": 0.1}
    engine = BacktestEngine(cfg, example_bars())
    assert engine._compute_shares(100.0) == 50.0
    engine.portfolio.cash = -10.0
    assert engine._compute_shares(100.0) == 0.0


@pytest.mark.parametrize(
    "mode, section, key, cutoff",
    [
        ("equities", "exits", "eod_cutoff_time", "16:00"),
        ("equities", "exits", "eod_cutoff_time", "15:56"),
        ("equities", "backtest", "eod_cutoff_time", "16:00"),
        ("options", "exits", "eod_cutoff_time", "16:00"),
        ("options", "exits", "zero_dte_cutoff_time", "16:00"),
    ],
)
def test_cutoff_that_no_bar_reaches_is_rejected(mode, section, key, cutoff):
    cfg = example_config(mode)
    cfg.setdefault(section, {})[key] = cutoff
    with pytest.raises(ValueError, match="never trigger; use 15:55 or earlier"):
        run(mode, config=cfg)


def _flat_session(day, start, end, freq="5min"):
    index = pd.date_range(f"{day} {start}", f"{day} {end}", freq=freq, tz="America/New_York")
    bars = pd.DataFrame(
        dict(open=100.0, high=100.0, low=100.0, close=100.0, volume=1, signal=0), index=index
    )
    bars.iloc[1, bars.columns.get_loc("signal")] = 1
    return bars


@pytest.mark.parametrize(
    "cutoff, end, freq, eod_close, exit_time",
    [
        ("15:55", "15:55", "5min", True, "15:55"),
        ("15:58", "15:59", "1min", True, "15:58"),
        ("16:00", "19:55", "5min", True, "16:00"),
        ("16:00", "15:55", "5min", False, "15:55"),
    ],
)
def test_reachable_or_unused_cutoffs_still_run(cutoff, end, freq, eod_close, exit_time):
    from src.backtest.engine import BacktestEngine

    cfg = example_config("equities")
    cfg["exits"].update(eod_cutoff_time=cutoff, eod_close=eod_close)
    bars = _flat_session("2024-01-03", "09:30", end, freq)
    trade = BacktestEngine(cfg, bars).run().get_trade_log().iloc[0]
    assert trade.exit_time.strftime("%H:%M") == exit_time
    assert trade.exit_reason == ("eod_close" if eod_close else "backtest_end")


@pytest.mark.parametrize("cutoff", ["9:50", "09:50"])
def test_early_close_keeps_an_earlier_cutoff(cutoff):
    from src.backtest.engine import BacktestEngine

    cfg = example_config("equities")
    cfg["exits"]["eod_cutoff_time"] = cutoff
    bars = _flat_session("2024-11-29", "09:30", "12:55")
    trade = BacktestEngine(cfg, bars).run().get_trade_log().iloc[0]
    assert trade.exit_time.strftime("%H:%M") == "09:50"


def test_option_results_do_not_depend_on_the_row_order_of_quotes():
    from main_runner.offline import ExampleQuotes
    from src.backtest.engine import BacktestEngine

    class Reversed(ExampleQuotes):
        def load_option_bars(self, symbol, start, end):
            return super().load_option_bars(symbol, start, end).iloc[::-1]

    logs = [
        BacktestEngine(example_config("options"), example_bars(), options_loader=loader)
        .run()
        .get_trade_log()
        for loader in (ExampleQuotes(), Reversed())
    ]
    assert not logs[0].empty
    pd.testing.assert_frame_equal(*logs)


@pytest.mark.parametrize("kind", ["thetadata", "thetadata_preloaded", "databento"])
def test_option_cache_files_are_served_in_time_order(tmp_path, kind):
    from src.data.databento_loader import DatabentoOptionsLoader
    from src.data.thetadata_loader import ThetaDataOptionsLoader

    symbol = "TEST  240103C00100000"
    index = pd.date_range("2024-01-03 09:30", periods=10, freq="min", tz="America/New_York")
    price = range(1, 11)
    quotes = pd.DataFrame(
        dict(open=price, high=price, low=price, close=price, volume=1),
        index=index.tz_convert("UTC").rename("timestamp"),
    )
    if kind == "databento":
        loader = DatabentoOptionsLoader(None, cache_dir=str(tmp_path))
    else:
        loader = ThetaDataOptionsLoader(cache_dir=str(tmp_path))
    quotes.iloc[::-1].to_csv(loader.get_cache_path(symbol))
    if kind == "thetadata_preloaded":
        loader = ThetaDataOptionsLoader.preload_all(cache_dir=str(tmp_path))
    served = loader.load_option_bars(symbol, index[2], index[7])
    assert served["close"].tolist() == [3, 4, 5, 6, 7, 8]
    assert served.index.is_monotonic_increasing


_VOL_REGIME = {
    "window": 5, "min_prior": 2, "min_contracts": 1, "max_contracts": 5,
    "low_contracts": 5, "mid_contracts": 3, "high_contracts": 1,
}


@pytest.mark.parametrize(
    "mode, changes, setting",
    [
        ("equities", {"backtest": {"fill_model": "next_1min_open"}}, "fill_model"),
        ("equities", {"backtest": {"intrabar_1min": False}}, "intrabar_1min"),
        ("options", {"position": {"vol_regime": _VOL_REGIME}}, "vol_regime"),
        ("equities", {"backtest": {"vol_gate_window_days": 5}}, "vol_gate_enabled"),
        ("equities", {"backtest": {"vol_gate_threshold_pct": 0.0}}, "vol_gate_enabled"),
        (
            "equities",
            {"backtest": {"entry_start_time": "14:00", "entry_end_time": "10:00"}},
            "entry_start_time",
        ),
        (
            "equities",
            {"backtest": {"entry_start_time": "10:00", "entry_end_time": "9:45"}},
            "entry_start_time",
        ),
        ("options", {"options": {"dte_buffer_minutes": -1}}, "dte_buffer_minutes"),
        ("equities", {"exits": {"eod_cutoff_time": "09:00"}}, "eod_cutoff_time"),
        ("equities", {"exits": {"eod_cutoff_time": "9:35"}}, "eod_cutoff_time"),
        ("equities", {"backtest": {"eod_cutoff_time": "09:30"}}, "eod_cutoff_time"),
        ("options", {"exits": {"eod_cutoff_time": "09:00"}}, "eod_cutoff_time"),
        ("equities", {"exits": {"zero_dte_cutoff_time": "15:00"}}, "zero_dte_cutoff_time"),
        ("equities", {"exits": {"zero_dte_safeguard": False}}, "zero_dte_safeguard"),
        ("options", {"exits": {"zero_dte_cutoff_time": "09:00"}}, "zero_dte_cutoff_time"),
        (
            "options",
            {"exits": {"zero_dte_safeguard": False, "zero_dte_cutoff_time": "09:00"}},
            "zero_dte_cutoff_time",
        ),
        ("options", {"exits": {"zero_dte_cutoff_time": "10:00"}}, "dte_buffer_minutes"),
        (
            "options",
            {"exits": {"zero_dte_cutoff_time": "10:00"}, "options": {"dte_buffer_minutes": 25}},
            "dte_buffer_minutes",
        ),
        (
            "equities",
            {"backtest": {"max_pending_entry_gap_minutes": 4}},
            "max_pending_entry_gap_minutes",
        ),
        (
            "options",
            {"backtest": {"max_pending_entry_gap_minutes": 1}},
            "max_pending_entry_gap_minutes",
        ),
    ],
)
def test_settings_that_change_nothing_or_block_every_entry_are_rejected(
    mode, changes, setting
):
    cfg = example_config(mode)
    assert run(mode, config=cfg).closed_trades
    for section, values in changes.items():
        cfg[section] = {**cfg.get(section, {}), **values}
    with pytest.raises(ValueError, match=setting):
        run(mode, config=cfg)


@pytest.mark.parametrize(
    "mode, changes",
    [
        (
            "equities",
            {"backtest": {
                "vol_gate_enabled": False, "vol_gate_window_days": 5,
                "vol_gate_threshold_pct": 0.0,
            }},
        ),
        ("equities", {"backtest": {"entry_start_time": "9:50", "entry_end_time": "10:00"}}),
        ("equities", {"backtest": {"entry_start_time": "11:00", "entry_end_time": "11:00"}}),
        ("equities", {"backtest": {"intrabar_1min": True}}),
        ("equities", {"exits": {"eod_close": False, "eod_cutoff_time": "09:00"}}),
        ("equities", {"exits": {"eod_cutoff_time": "9:40"}}),
        ("equities", {"exits": {"zero_dte_safeguard": True, "zero_dte_cutoff_time": "15:55"}}),
        ("equities", {"scale_out": {"enabled": False, "tp_ladder": "junk"}}),
        ("options", {"backtest": {"intrabar_1min": False}}),
        (
            "options",
            {"exits": {"zero_dte_cutoff_time": "09:00"}, "options": {"target_dte": 1}},
        ),
        ("options", {"exits": {"zero_dte_cutoff_time": "10:00"}, "options": {"dte_buffer_minutes": 0}}),
        ("options", {"exits": {"zero_dte_cutoff_time": "10:45"}}),
        ("options", {"exits": {"zero_dte_cutoff_time": "10:00"}, "options": {"target_dte": 1}}),
        ("options", {"backtest": {"max_pending_entry_gap_minutes": 5}}),
        (
            "options",
            {"position": {"sizing_mode": "vol_regime", "vol_regime": _VOL_REGIME}},
        ),
    ],
)
def test_settings_with_an_effect_still_run(mode, changes):
    cfg = example_config(mode)
    for section, values in changes.items():
        cfg[section] = {**cfg.get(section, {}), **values}
    assert run(mode, config=cfg).closed_trades


def test_one_minute_equity_bars_accept_a_one_minute_pending_gap():
    from src.backtest.engine import BacktestEngine

    cfg = example_config("equities")
    cfg["backtest"] = {"max_pending_entry_gap_minutes": 1}
    bars = _flat_session("2024-01-03", "09:30", "15:59", "1min")
    trade = BacktestEngine(cfg, bars).run().get_trade_log().iloc[0]
    assert trade.entry_time.strftime("%H:%M") == "09:32"


@pytest.mark.parametrize("mode", ["equities", "options"])
@pytest.mark.parametrize("sizing", [False, True])
def test_validated_defaults_survive_a_second_validation(mode, sizing):
    from src.utils.config_schema import validate_config

    cfg = example_config(mode)
    if sizing and mode == "options":
        cfg["position"].update(sizing_mode="vol_regime", vol_regime=_VOL_REGIME)
    elif sizing:
        cfg["position"].update(sizing_mode="equity_pct", sizing_pct=50)
    cfg["backtest"] = {"eod_cutoff_time": "15:50"}
    dumped = validate_config(cfg).model_dump(exclude_none=True)
    assert validate_config(dumped).model_dump(exclude_none=True) == dumped
    pd.testing.assert_frame_equal(
        run(mode, config=dumped).get_trade_log(), run(mode, config=cfg).get_trade_log()
    )


def test_rows_without_a_trade_do_not_become_option_prices():
    from main_runner.offline import ExampleQuotes
    from src.backtest.engine import BacktestEngine

    class Sparse(ExampleQuotes):
        """No trade in the last minute of each bar: empty prices, or no row at all."""

        def __init__(self, keep_rows):
            self.keep_rows = keep_rows

        def load_option_bars(self, symbol, start, end):
            bars = super().load_option_bars(symbol, start, end).astype(float)
            blank = bars.index.minute % 5 == 4
            if not self.keep_rows:
                return bars[~blank]
            bars.loc[blank, ["open", "high", "low", "close"]] = float("nan")
            return bars

    logs = [
        BacktestEngine(example_config("options"), example_bars(), options_loader=loader)
        .run()
        .get_trade_log()
        for loader in (Sparse(True), Sparse(False))
    ]
    assert not logs[0].empty
    assert logs[0][["entry_price", "exit_price"]].notna().all(axis=None)
    pd.testing.assert_frame_equal(*logs)
