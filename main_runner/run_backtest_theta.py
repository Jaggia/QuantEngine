"""Options & Equities Backtesting System — CLI Entry Point (ThetaData Options).

Uses ThetaData for options data but existing Databento equity cache for equity bars.
This lets us compare option pricing from ThetaData vs Databento on the same equity signals.
"""

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logging_config import setup_logging
from main_runner.base_runner import BaseBacktestRunner

logger = logging.getLogger(__name__)


class ThetaDataRunner(BaseBacktestRunner):
    """Runner that uses Databento equity data but ThetaData options data.

    The `data_source` controls the *equity* provider (kept as "databento").
    Options loader selection is handled in the engine via `options_loader_source`.
    """

    source_name = "theta"
    data_source = "databento"

    def _config_with_runner_source(self, config):
        """Override to keep Databento for equity but flag ThetaData for options."""
        updated = super()._config_with_runner_source(config)

        data_cfg = dict(updated.get("data", {}))
        data_cfg["data_source"] = "databento"
        data_cfg["options_loader_source"] = "thetadata"
        updated["data"] = data_cfg
        return updated


if __name__ == "__main__":
    setup_logging()
    try:
        ThetaDataRunner().run()
    except KeyboardInterrupt:
        logger.error("Interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error("%s", e, exc_info=True)
        sys.exit(1)
