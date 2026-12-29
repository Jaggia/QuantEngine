from main_runner.run_backtest_db import DatabentoRunner
from main_runner.run_backtest_tv import TradingViewRunner
from main_runner.run_backtest_with_alpaca import AlpacaRunner


class TestRunnerDataSource:
    def test_named_runners_override_config_data_source(self):
        config = {"data": {"data_source": "databento"}}

        assert (
            DatabentoRunner()._config_with_runner_source(config)["data"]["data_source"]
            == "databento"
        )
        assert (
            TradingViewRunner()._config_with_runner_source(config)["data"][
                "data_source"
            ]
            == "tv"
        )
        assert (
            AlpacaRunner()._config_with_runner_source(config)["data"]["data_source"]
            == "alpaca"
        )

    def test_data_source_override_does_not_mutate_original_config(self):
        config = {"data": {"data_source": "databento"}}

        updated = TradingViewRunner()._config_with_runner_source(config)

        assert updated["data"]["data_source"] == "tv"
        assert config["data"]["data_source"] == "databento"
