import numpy as np
import pytest

from src.research.stability_analysis import _equivalence_verdict, _kl_divergence


def _draw(mean, n, sd=20.0, seed=0):
    return np.random.default_rng(seed).normal(mean, sd, n)


class TestEquivalenceVerdict:
    def test_identical_distributions_are_equivalent(self):
        verdict, *_ = _equivalence_verdict(
            _draw(8.4, 400, seed=1), _draw(8.4, 400, seed=2)
        )
        assert verdict is True

    def test_the_audits_degrading_strategy_is_caught(self):
        verdict, delta, lo, hi, margin = _equivalence_verdict(
            _draw(8.4, 400, seed=1), _draw(-17.3, 400, seed=2)
        )
        assert verdict is False, (
            f"degradation of {delta:.1f} was not flagged "
            f"(CI [{lo:.1f}, {hi:.1f}] vs margin ±{margin:.1f})"
        )

    def test_underpowered_samples_are_inconclusive_not_stable(self):
        verdict, *_ = _equivalence_verdict(
            _draw(8.4, 10, sd=60.0, seed=1), _draw(-17.3, 10, sd=60.0, seed=2)
        )
        assert verdict is None

    def test_a_well_powered_small_sample_still_catches_degradation(self):
        verdict, *_ = _equivalence_verdict(
            _draw(8.4, 12, sd=20.0, seed=1), _draw(-17.3, 12, sd=20.0, seed=2)
        )
        assert verdict is False

    def test_a_wide_sample_cannot_pass_by_being_noisy(self):
        verdict, *_ = _equivalence_verdict(
            _draw(8.4, 40, sd=200.0, seed=1), _draw(8.4, 40, sd=200.0, seed=2)
        )
        assert verdict is not True

    def test_improvement_is_not_reported_as_degraded(self):
        verdict, delta, *_ = _equivalence_verdict(
            _draw(0.0, 400, seed=1), _draw(40.0, 400, seed=2)
        )
        assert delta > 0
        assert verdict is not False

    def test_degenerate_inputs_are_inconclusive(self):
        assert _equivalence_verdict([], [])[0] is None
        assert _equivalence_verdict([1.0], [2.0])[0] is None

    def test_margin_scales_with_the_reference_period(self):
        _, _, _, _, small = _equivalence_verdict(
            _draw(1.0, 200, sd=1.0, seed=1), _draw(1.0, 200, sd=1.0, seed=2)
        )
        _, _, _, _, large = _equivalence_verdict(
            _draw(100.0, 200, sd=1.0, seed=1), _draw(100.0, 200, sd=1.0, seed=2)
        )
        assert large > small

    def test_returns_the_interval_it_decided_on(self):
        verdict, delta, lo, hi, margin = _equivalence_verdict(
            _draw(8.4, 200, seed=1), _draw(8.4, 200, seed=2)
        )
        assert lo <= delta <= hi
        assert margin > 0


class TestGateIsNotAPValue:
    def test_a_non_significant_ks_does_not_imply_stable(self):
        from scipy.stats import ks_2samp

        a = _draw(8.4, 10, sd=60.0, seed=1)
        b = _draw(-17.3, 10, sd=60.0, seed=2)
        _, ks_p = ks_2samp(a, b)
        verdict, *_ = _equivalence_verdict(a, b)

        assert ks_p > 0.05, "precondition: KS fails to reject at this sample size"
        assert verdict is not True, (
            f"a non-significant KS (p={ks_p:.2f}) was treated as evidence of "
            "stability — the inverted gate is back"
        )


class TestKlDivergence:
    def test_matches_the_closed_form_for_shifted_normals(self):
        # KL between equal-variance normals is (mean shift / sd)^2 / 2.
        p, q = _draw(0.0, 200_000, sd=1.0, seed=1), _draw(1.0, 200_000, sd=1.0, seed=2)
        assert _kl_divergence(p, q) == pytest.approx(0.5, abs=0.03)

    @pytest.mark.parametrize("scale", [0.01, 100.0])
    def test_does_not_depend_on_the_pnl_unit(self, scale):
        p, q = _draw(0.0, 500, seed=1), _draw(5.0, 400, seed=2)
        assert _kl_divergence(p * scale, q * scale) == pytest.approx(_kl_divergence(p, q))

    def test_identical_samples_have_no_divergence(self):
        p = _draw(0.0, 50, seed=1)
        assert _kl_divergence(p, p) == 0.0
        assert _kl_divergence(np.ones(5), np.ones(5)) == 0.0
