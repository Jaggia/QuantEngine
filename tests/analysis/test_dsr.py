import math

import numpy as np
import pytest

from src.analysis.metrics import (
    DSR_ESTIMATOR_ID,
    TradeSharpeInputs,
    _cross_trial_sigma_sr,
    _expected_max_sharpe,
    _norm_cdf,
    _norm_ppf,
    _psr,
    _trade_sharpe_inputs,
)


class TestNormPpf:
    def test_median_is_zero(self):
        assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)

    def test_cdf_of_one(self):
        assert _norm_ppf(0.8413447460685429) == pytest.approx(1.0, abs=1e-4)

    def test_95th_percentile(self):
        assert _norm_ppf(0.975) == pytest.approx(1.96, abs=0.01)

    def test_symmetry(self):
        assert _norm_ppf(0.025) == pytest.approx(-_norm_ppf(0.975), abs=1e-9)

    def test_roundtrip_cdf_ppf(self):
        for p in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
            assert _norm_cdf(_norm_ppf(p)) == pytest.approx(p, abs=1e-7)

    def test_roundtrip_ppf_cdf(self):
        for x in [-3.0, -1.0, 0.0, 1.0, 3.0]:
            assert _norm_ppf(_norm_cdf(x)) == pytest.approx(x, abs=1e-6)


class TestExpectedMaxSharpe:
    def test_single_trial_is_zero(self):
        assert _expected_max_sharpe(1) == pytest.approx(0.0, abs=1e-12)

    def test_two_trials_positive(self):
        assert _expected_max_sharpe(2) > 0.0

    def test_monotonically_increasing(self):
        vals = [_expected_max_sharpe(n) for n in [1, 2, 5, 10, 50, 100, 500]]
        for i in range(len(vals) - 1):
            assert vals[i] < vals[i + 1], (
                f"E[max SR] not monotonic: N={[1, 2, 5, 10, 50, 100, 500][i]} → {vals[i]}, "
                f"N={[1, 2, 5, 10, 50, 100, 500][i + 1]} → {vals[i + 1]}"
            )

    def test_known_value_n100(self):
        val = _expected_max_sharpe(100)
        assert 2.0 < val < 3.5, f"Expected ~2.5 for N=100, got {val}"


class TestTradeSharpeInputsDdof1:
    def test_known_value_matches_hand_computed_ddof1(self):
        result = _trade_sharpe_inputs([1.0, 2.0, 3.0])
        assert result.raw_sr == pytest.approx(2.0, abs=1e-12)
        assert result.n_observations == 3
        assert result.estimator_id == DSR_ESTIMATOR_ID
        assert result.undefined_reason is None

    def test_differs_from_population_ddof0(self):
        result = _trade_sharpe_inputs([1.0, 2.0, 3.0])
        ddof0_raw_sr = np.mean([1.0, 2.0, 3.0]) / np.std([1.0, 2.0, 3.0], ddof=0)
        assert result.raw_sr != pytest.approx(ddof0_raw_sr, abs=1e-9)


class TestTradeSharpeInputsUndefined:
    def test_empty_is_undefined(self):
        result = _trade_sharpe_inputs([])
        assert result.raw_sr is None
        assert result.n_observations == 0
        assert result.undefined_reason == "undefined_current_sharpe"

    def test_single_trade_is_undefined(self):
        result = _trade_sharpe_inputs([5.0])
        assert result.raw_sr is None
        assert result.n_observations == 1
        assert result.undefined_reason == "undefined_current_sharpe"

    def test_constant_returns_zero_variance_is_undefined(self):
        result = _trade_sharpe_inputs([1.0, 1.0, 1.0, 1.0])
        assert result.raw_sr is None
        assert result.undefined_reason == "undefined_current_sharpe"

    def test_nan_input_is_undefined(self):
        result = _trade_sharpe_inputs([1.0, float("nan"), 3.0])
        assert result.raw_sr is None
        assert result.undefined_reason == "undefined_current_sharpe"

    def test_infinite_input_is_undefined(self):
        result = _trade_sharpe_inputs([1.0, float("inf"), 3.0])
        assert result.raw_sr is None
        assert result.undefined_reason == "undefined_current_sharpe"

    def test_undefined_result_is_still_a_valid_estimator_record(self):
        result = _trade_sharpe_inputs([5.0])
        assert result.estimator_id == DSR_ESTIMATOR_ID
        assert isinstance(result, TradeSharpeInputs)


class TestCrossTrialSigmaSr:
    def test_zero_variance_when_all_identical(self):
        assert _cross_trial_sigma_sr([0.5, 0.5, 0.5]) == pytest.approx(0.0, abs=1e-12)

    def test_known_value_matches_hand_computed_ddof1(self):

        assert _cross_trial_sigma_sr([1.0, 2.0, 3.0]) == pytest.approx(1.0, abs=1e-12)

    def test_selected_candidate_counted_once_changes_dispersion(self):
        others = [0.1, 0.2, 0.3]
        selected = 0.9
        once = _cross_trial_sigma_sr(others + [selected])
        without = _cross_trial_sigma_sr(others)
        twice = _cross_trial_sigma_sr(others + [selected, selected])
        assert once != pytest.approx(without, abs=1e-9)
        assert once != pytest.approx(twice, abs=1e-9)

    def test_fewer_than_two_candidates_raises(self):
        with pytest.raises(ValueError):
            _cross_trial_sigma_sr([0.5])

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            _cross_trial_sigma_sr([])

    def test_non_finite_candidate_raises(self):
        with pytest.raises(ValueError):
            _cross_trial_sigma_sr([0.1, float("nan")])


class TestExpectedMaxSharpeFractionalN:
    def test_fractional_n_between_neighboring_integers(self):
        low = _expected_max_sharpe(10)
        mid = _expected_max_sharpe(10.5)
        high = _expected_max_sharpe(11)
        assert low < mid < high

    def test_published_fixture_n100_sigma1(self):
        assert _expected_max_sharpe(100, sr_std=1.0) == pytest.approx(
            2.530603, abs=1e-5
        )

    def test_negative_sr_std_still_rejected_with_fractional_n(self):
        with pytest.raises(ValueError):
            _expected_max_sharpe(10.5, sr_std=-0.1)
