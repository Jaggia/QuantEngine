import importlib
import importlib.util
import logging
from datetime import datetime, timezone

import pytest

logger = logging.getLogger(__name__)


@pytest.fixture
def api():
    def load(name):
        qualified = f"src.results.{name}"
        assert importlib.util.find_spec(qualified) is not None, (
            f"Missing results contract: {name}"
        )
        return importlib.import_module(qualified)

    return load


@pytest.fixture
def protocol():
    return {
        "underlying": "QQQ",
        "trade_mode": "equities",
        "timeframe": "5min",
        "requested_start": "2025-01-02",
        "requested_end": "2025-01-03",
        "source": "db",
        "options_loader_source": None,
        "provenance_id": "db_equities_v1",
        "role": "standalone",
        "execution": {
            "fill_model": "next_open",
            "intrabar": False,
            "timing": "next_bar",
            "pending_entry": "next_only",
            "staleness": "one_bar",
        },
        "economics": {
            "commission": 0,
            "spread": 0,
            "slippage": 0,
            "multiplier": 1,
            "pricing": "ohlcv",
            "sizing": "fixed",
            "return_denominator": "entry_notional",
        },
        "benchmark": {
            "instrument": "QQQ",
            "entry": "first_trade_or_first_bar",
            "alignment": "next_available_close",
            "timezone": "America/New_York",
        },
    }


@pytest.fixture
def receipt():
    return {
        "actual_start": "2025-01-02",
        "actual_end": "2025-01-03",
        "coverage": {
            "entry_attempts": 3,
            "fills": 3,
            "cache_misses": 0,
            "guard_skips": 0,
            "date_coverage_pct": 100,
        },
        "engine_invariants_passed": True,
    }


@pytest.fixture
def seed_git():
    return {
        "commit": "a" * 40,
        "tracked_diff_sha256": "b" * 64,
        "untracked_manifest_sha256": "c" * 64,
        "dirty": False,
    }


@pytest.fixture
def write_raw(receipt):
    def write(root):
        (root / "backtest.csv").write_text(
            "entry_time,exit_time,pnl,pnl_pct\n"
            "2025-01-02T09:30:00-05:00,2025-01-02T09:35:00-05:00,10,10\n"
            "2025-01-02T09:35:00-05:00,2025-01-03T09:30:00-05:00,-7,-7\n"
            "2025-01-03T09:30:00-05:00,2025-01-03T09:35:00-05:00,11,11\n"
        )
        (root / "equity_data.csv").write_text(
            "timestamp,equity,cash\n"
            "2025-01-02T09:30:00-05:00,100,100\n"
            "2025-01-02T09:35:00-05:00,110,110\n"
            "2025-01-03T09:30:00-05:00,103,103\n"
            "2025-01-03T09:35:00-05:00,114,114\n"
        )
        (root / "price_data.csv").write_text(
            "timestamp,close\n2025-01-02T09:30:00-05:00,400\n"
            "2025-01-02T09:35:00-05:00,401\n2025-01-03T09:30:00-05:00,403\n"
            "2025-01-03T09:35:00-05:00,404\n"
        )
        return receipt

    return write


@pytest.fixture
def publisher(api, tmp_path, seed_git):
    def make(**kwargs):
        return api("artifacts").AtomicRunPublisher(
            api("catalog").ResultsCatalog(tmp_path),
            clock=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc),
            git_state=lambda: seed_git,
            **kwargs,
        )

    return make


@pytest.fixture
def request_doc(api, protocol):
    return api("artifacts").RunRequest(
        protocol=protocol,
        config={"strategy": {"name": "demo"}},
        label="baseline",
        command="run",
        arguments={"start": "2025-01-02", "end": "2025-01-03"},
        candidate_parameters={"strategy.stop": 2},
        candidate_fields=("strategy.stop",),
    )
