import pytest

from src.backtest.trade_logic import last_crossed_tier


LADDER = (20.0, 30.0, 40.0)
ENTRY = 1.00


class TestNoCrossing:
    def test_below_first_tier_returns_none(self):
        assert last_crossed_tier(LADDER, ENTRY, 1.19) is None

    def test_at_entry_returns_none(self):
        assert last_crossed_tier(LADDER, ENTRY, ENTRY) is None

    def test_loss_returns_none(self):
        assert last_crossed_tier(LADDER, ENTRY, 0.80) is None


class TestCrossing:
    def test_between_tiers_returns_lower_tier(self):

        assert last_crossed_tier(LADDER, ENTRY, 1.25) == pytest.approx(1.20)

    def test_worked_example_35pct_returns_second_tier(self):

        assert last_crossed_tier(LADDER, ENTRY, 1.35) == pytest.approx(1.30)

    def test_past_top_tier_returns_top_tier(self):

        assert last_crossed_tier(LADDER, ENTRY, 1.50) == pytest.approx(1.40)


class TestBoundary:
    @pytest.mark.parametrize(
        "observed,expected",
        [
            (1.20, 1.20),
            (1.30, 1.30),
            (1.40, 1.40),
        ],
    )
    def test_exact_tier_counts_as_crossed(self, observed, expected):
        assert last_crossed_tier(LADDER, ENTRY, observed) == pytest.approx(expected)

    def test_one_tick_below_tier_does_not_cross(self):
        assert last_crossed_tier(LADDER, ENTRY, 1.2999) == pytest.approx(1.20)


class TestInvariants:
    def test_idempotent(self):
        first = last_crossed_tier(LADDER, ENTRY, 1.35)
        second = last_crossed_tier(LADDER, ENTRY, 1.35)
        assert first == second

    def test_monotonic_in_observed_price(self):
        prices = [1.00, 1.19, 1.20, 1.25, 1.30, 1.35, 1.40, 1.50]
        tiers = [last_crossed_tier(LADDER, ENTRY, p) or 0.0 for p in prices]
        assert tiers == sorted(tiers)


class TestEdgeCases:
    def test_empty_ladder_returns_none(self):
        assert last_crossed_tier((), ENTRY, 2.00) is None

    def test_single_tier_ladder(self):
        assert last_crossed_tier((20.0,), ENTRY, 1.50) == pytest.approx(1.20)
        assert last_crossed_tier((20.0,), ENTRY, 1.10) is None

    def test_scales_with_entry_price(self):
        assert last_crossed_tier(LADDER, 2.00, 2.70) == pytest.approx(2.60)

    def test_unsorted_ladder_still_returns_highest_crossed(self):
        assert last_crossed_tier((40.0, 20.0, 30.0), ENTRY, 1.35) == pytest.approx(1.30)

    @pytest.mark.parametrize("bad_entry", [0.0, -1.0])
    def test_non_positive_entry_returns_none(self, bad_entry):
        assert last_crossed_tier(LADDER, bad_entry, 5.00) is None


class TestShortEquity:
    @pytest.mark.parametrize("observed,expected", [
        (100.5, None), (100.0, None), (99.5, None),
        (99.0, 99.0), (98.5, 99.0), (98.0, 98.0), (90.0, 97.0),
    ])
    def test_tiers_lie_below_the_entry(self, observed, expected):
        tier = last_crossed_tier((1.0, 2.0, 3.0), 100.0, observed, -1)
        assert tier == (None if expected is None else pytest.approx(expected))
