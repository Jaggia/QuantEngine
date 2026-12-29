import pytest

from src.options.greeks import compute_greeks
from src.options.option_pricer import black_scholes_price


class TestGreeks:
    def test_call_delta_positive(self):
        g = compute_greeks(S=400, K=400, T=7 / 365, sigma=0.25, option_type="C")
        assert 0 < g["delta"] < 1

    def test_put_delta_negative(self):
        g = compute_greeks(S=400, K=400, T=7 / 365, sigma=0.25, option_type="P")
        assert -1 < g["delta"] < 0

    def test_atm_delta_near_50(self):
        g = compute_greeks(S=400, K=400, T=30 / 365, sigma=0.25, option_type="C")
        assert 0.45 < g["delta"] < 0.65

    def test_gamma_positive(self):
        g = compute_greeks(S=400, K=400, T=7 / 365, sigma=0.25, option_type="C")
        assert g["gamma"] > 0

    def test_theta_negative_for_long(self):
        g = compute_greeks(S=400, K=400, T=7 / 365, sigma=0.25, option_type="C")
        assert g["theta"] < 0

    def test_expired_option(self):
        g = compute_greeks(S=400, K=395, T=0, sigma=0.25, option_type="C")
        assert g["price"] == pytest.approx(5.0)
        assert g["delta"] == 1.0

    def test_expired_otm(self):
        g = compute_greeks(S=400, K=405, T=0, sigma=0.25, option_type="C")
        assert g["price"] == 0.0
        assert g["delta"] == 0.0

    def test_price_positive(self):
        g = compute_greeks(S=400, K=400, T=7 / 365, sigma=0.25, option_type="C")
        assert g["price"] > 0

    def test_expired_atm_call_delta_half(self):
        g = compute_greeks(S=400, K=400, T=0, sigma=0.25, option_type="C")
        assert g["price"] == pytest.approx(0.0)
        assert g["delta"] == pytest.approx(0.5)

    def test_expired_atm_put_delta_neg_half(self):
        g = compute_greeks(S=400, K=400, T=0, sigma=0.25, option_type="P")
        assert g["price"] == pytest.approx(0.0)
        assert g["delta"] == pytest.approx(-0.5)

    def test_expired_itm_put(self):
        g = compute_greeks(S=390, K=400, T=0, sigma=0.25, option_type="P")
        assert g["price"] == pytest.approx(10.0)
        assert g["delta"] == pytest.approx(-1.0)

    def test_expired_otm_put(self):
        g = compute_greeks(S=410, K=400, T=0, sigma=0.25, option_type="P")
        assert g["price"] == pytest.approx(0.0)
        assert g["delta"] == pytest.approx(0.0)

    @pytest.mark.parametrize("S,K,option_type", [(120, 100, "C"), (80, 100, "P")])
    def test_zero_vol_before_expiry_matches_low_vol_limit(self, S, K, option_type):
        args = dict(S=S, K=K, T=1.0, r=0.05, option_type=option_type, q=0.03)
        zero, low = compute_greeks(sigma=0.0, **args), compute_greeks(sigma=0.01, **args)
        for name in ("delta", "gamma", "theta", "vega", "price"):
            assert zero[name] == pytest.approx(low[name], abs=1e-4)

    @pytest.mark.parametrize("sigma", [0.0, 0.25])
    def test_expiry_ignores_rates(self, sigma):
        g = compute_greeks(S=390, K=400, T=0, sigma=sigma, r=0.05, option_type="P", q=0.03)
        assert g == {"delta": -1.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "price": 10.0}

    def test_nonpositive_s_raises(self):
        with pytest.raises(ValueError, match="S must be positive"):
            compute_greeks(S=0, K=400, T=7 / 365, sigma=0.25)

    def test_negative_s_raises(self):
        with pytest.raises(ValueError, match="S must be positive"):
            compute_greeks(S=-10, K=400, T=7 / 365, sigma=0.25)

    def test_nonpositive_k_raises(self):
        with pytest.raises(ValueError, match="K must be positive"):
            compute_greeks(S=400, K=0, T=7 / 365, sigma=0.25)


class TestBlackScholesPricer:
    def test_call_price_positive(self):
        p = black_scholes_price(S=400, K=400, T=7 / 365, sigma=0.25, option_type="C")
        assert p > 0

    def test_put_price_positive(self):
        p = black_scholes_price(S=400, K=400, T=7 / 365, sigma=0.25, option_type="P")
        assert p > 0

    def test_put_call_parity(self):
        import math

        S, K, T, sigma, r = 400, 400, 30 / 365, 0.25, 0.05
        c = black_scholes_price(S, K, T, sigma, r, "C")
        p = black_scholes_price(S, K, T, sigma, r, "P")
        parity = S - K * math.exp(-r * T)
        assert c - p == pytest.approx(parity, abs=0.01)

    def test_deep_itm_call_near_intrinsic(self):
        p = black_scholes_price(S=400, K=350, T=1 / 365, sigma=0.25, option_type="C")
        assert p == pytest.approx(50, abs=1.0)

    def test_expired_intrinsic(self):
        p = black_scholes_price(S=400, K=395, T=0, sigma=0.25, option_type="C")
        assert p == pytest.approx(5.0)

    def test_nonpositive_s_raises(self):
        with pytest.raises(ValueError, match="S must be positive"):
            black_scholes_price(S=0, K=400, T=7 / 365, sigma=0.25)

    def test_nonpositive_k_raises(self):
        with pytest.raises(ValueError, match="K must be positive"):
            black_scholes_price(S=400, K=0, T=7 / 365, sigma=0.25)
