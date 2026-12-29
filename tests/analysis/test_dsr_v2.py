import hashlib
import json
import logging
from dataclasses import replace

import pytest

from src.analysis.dsr import (
    CORRELATION_METHOD,
    DsrCandidate,
    evaluate_experiment_dsr,
)
from src.analysis.metrics import (
    DSR_ESTIMATOR_ID,
    _cross_trial_sigma_sr,
    _expected_max_sharpe,
    _psr,
    _trade_sharpe_inputs,
)

logger = logging.getLogger(__name__)

WINDOW = ("2024-01-01", "2024-12-31")
SELECTED_RETURNS = (-0.01, 0.015, 0.02, 0.04)
OTHER_RETURNS = (-0.03, 0.005, 0.01, 0.015)


def candidate(candidate_id, returns=OTHER_RETURNS, **overrides):
    fields = {
        "returns": returns,
        "protocol_fingerprint": "protocol",
        "selection_window": WINDOW,
    }
    fields.update(overrides)
    return DsrCandidate(candidate_id=candidate_id, **fields)


@pytest.fixture
def pair():
    return [candidate("a", SELECTED_RETURNS, artifact_sha256="a" * 64), candidate("b")]


def evaluate(candidates, **overrides):
    inputs = {
        "experiment_id": "study",
        "experiment_kind": "grid_search",
        "sealed": True,
        "expected_candidate_ids": {record.candidate_id for record in candidates},
        "candidates": candidates,
        "protocol_fingerprint": "protocol",
        "selection_metric": DSR_ESTIMATOR_ID,
        "selection_window": WINDOW,
        "selected_candidate_id": "a",
    }
    return evaluate_experiment_dsr(**(inputs | overrides))


@pytest.mark.parametrize(
    "kind", ["grid_search", "ga_search", "walk_forward_is", "selection_is"]
)
def test_sealed_pair_pins_estimator_and_selected_once(pair, kind):
    result = evaluate(pair, experiment_kind=kind)
    selected = _trade_sharpe_inputs(SELECTED_RETURNS)
    other = _trade_sharpe_inputs(OTHER_RETURNS)
    sigma = _cross_trial_sigma_sr([selected.raw_sr, other.raw_sr])
    sr0 = _expected_max_sharpe(2, sr_std=sigma)

    assert result.eligible
    assert result.reason is None
    assert result.nominal_n == result.effective_n == 2
    assert result.effective_n_method == "nominal_n_unadjusted"
    assert result.sigma_sr == sigma
    assert result.sr0 == sr0
    assert result.selected_raw_sharpe == selected.raw_sr
    assert result.skewness == selected.skewness
    assert result.kurtosis == selected.kurtosis
    assert result.n_observations == 4
    assert result.psr == _psr(selected.raw_sr, 4, selected.skewness, selected.kurtosis)
    assert result.dsr == _psr(
        selected.raw_sr, 4, selected.skewness, selected.kurtosis, sr0
    )
    assert result.selected_raw_sharpe == pytest.approx(0.79017987601128)
    assert result.sigma_sr == pytest.approx(0.5587415486847215)
    assert result.sr0 == pytest.approx(0.2904089058896979)
    assert result.psr == 0.8838
    assert result.dsr == 0.7749
    assert result.estimator_version == DSR_ESTIMATOR_ID
    assert result.expected_max_version
    assert result.protocol_fingerprint == "protocol"
    assert result.experiment_id == "study"
    assert result.selected_candidate_id == "a"
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == result.to_dict()


def test_exact_reruns_do_not_change_dsr_or_nominal_n(pair):
    assert evaluate(
        [*pair, replace(pair[0], role="reproducibility"), pair[1]]
    ) == evaluate(pair)


def test_ten_near_identical_candidates_keep_all_identities():
    pool = [candidate("a", SELECTED_RETURNS)]
    pool.extend(
        candidate(str(i), tuple(val - i * 0.000001 for val in SELECTED_RETURNS))
        for i in range(1, 10)
    )
    result = evaluate(pool)
    assert result.eligible
    assert result.nominal_n == result.effective_n == 10
    assert 0 < result.sigma_sr < 0.001
    assert result.sr0 == _expected_max_sharpe(10, sr_std=result.sigma_sr)


def test_identical_candidate_sharpes_use_empirical_zero_variance():
    result = evaluate(
        [candidate(str(i), SELECTED_RETURNS) for i in range(10)],
        selected_candidate_id="0",
    )
    assert result.eligible
    assert result.reason == "empirical_zero_variance"
    assert result.sigma_sr == result.sr0 == 0.0
    assert result.dsr == result.psr


def test_scaled_copies_tie_on_sharpe_despite_float_noise():
    pool = [candidate("a", SELECTED_RETURNS)]
    pool.extend(
        candidate(str(i), tuple(value * (1 + i * 1e-3) for value in SELECTED_RETURNS))
        for i in range(1, 10)
    )
    sharpes = [_trade_sharpe_inputs(record.returns).raw_sr for record in pool]
    assert all(value is not None for value in sharpes)
    assert max(sharpes) - sharpes[0] > 0
    assert max(sharpes) - sharpes[0] < 1e-12
    result = evaluate(pool)
    assert result.eligible
    assert result.reason != "selection_metric_incompatible"
    assert result.nominal_n == 10
    assert result.sigma_sr == pytest.approx(0.0, abs=1e-12)
    assert result.dsr == pytest.approx(result.psr, abs=1e-12)


def test_genuinely_lower_selected_sharpe_is_still_rejected(pair):
    result = evaluate(pair, selected_candidate_id="b")
    assert not result.eligible
    assert result.reason == "selection_metric_incompatible"


def test_ten_executions_of_one_candidate_have_no_dsr(pair):
    result = evaluate([pair[0]] * 10)
    assert result.nominal_n == 1
    assert result.dsr is None
    assert result.reason == "single_trial_no_multiple_testing"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"experiment_kind": "standalone"}, "single_trial_no_multiple_testing"),
        ({"experiment_kind": "walk_forward_oos"}, "oos_excluded"),
        ({"sealed": False}, "experiment_not_sealed"),
        ({"expected_candidate_ids": {"a", "b", "c"}}, "incomplete_candidate_manifest"),
        ({"expected_candidate_ids": {"a"}}, "incomplete_candidate_manifest"),
        ({"selected_candidate_id": "absent"}, "incomplete_candidate_manifest"),
        ({"selection_metric": "profit_factor"}, "selection_metric_incompatible"),
        ({"selection_metric": "total_pnl"}, "selection_metric_incompatible"),
        ({"selection_metric": "penalized_sharpe"}, "selection_metric_incompatible"),
        ({"selection_metric": "ga_fitness"}, "selection_metric_incompatible"),
        ({"selected_candidate_id": "b"}, "selection_metric_incompatible"),
        ({"protocol_fingerprint": "other"}, "incompatible_protocol"),
        ({"artifact_identity_conflict": True}, "artifact_identity_conflict"),
    ],
)
def test_experiment_gates_emit_null_and_precise_reason(pair, overrides, reason):
    result = evaluate(pair, **overrides)
    assert not result.eligible
    assert result.dsr is None
    assert result.reason == result.status_reason == reason
    assert json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    ("index", "overrides", "reason"),
    [
        (1, {"status": "FAILED"}, "invalid_candidate_in_distribution"),
        (1, {"status": "INVALID"}, "invalid_candidate_in_distribution"),
        (1, {"status": "RUNNING"}, "incomplete_candidate_manifest"),
        (1, {"biased_cache": True}, "invalid_candidate_in_distribution"),
        (1, {"reportable": False}, "invalid_candidate_in_distribution"),
        (0, {"returns": (0, 0.1)}, "insufficient_observations"),
        (0, {"returns": (0, 0.1, float("nan"))}, "insufficient_observations"),
        (0, {"returns": (0.5, 0.5, 0.5)}, "undefined_selected_sharpe"),
        (0, {"returns": None}, "undefined_selected_sharpe"),
        (1, {"returns": (0.1, 0.2, float("inf"))}, "invalid_candidate_in_distribution"),
        (0, {"returns": (0.1, 0.2, 0.3, float("inf"))}, "undefined_selected_sharpe"),
        (1, {"estimator_version": "annualized"}, "incompatible_protocol"),
        (1, {"protocol_fingerprint": "other"}, "incompatible_protocol"),
        (
            1,
            {"selection_window": ("2023-01-01", "2023-12-31")},
            "selection_metric_incompatible",
        ),
        (1, {"role": "oos"}, "oos_excluded"),
        (1, {"contains_oos_returns": True}, "oos_excluded"),
        (1, {"artifact_identity_conflict": True}, "artifact_identity_conflict"),
    ],
)
def test_candidate_gates_emit_null_and_precise_reason(pair, index, overrides, reason):
    pair[index] = replace(pair[index], **overrides)
    result = evaluate(pair)
    assert not result.eligible
    assert result.dsr is None
    assert result.reason == reason
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "changes", [{"artifact_sha256": "b" * 64}, {"returns": OTHER_RETURNS}]
)
def test_rerun_with_conflicting_evidence_is_rejected(pair, changes):
    result = evaluate([*pair, replace(pair[0], **changes)])
    assert result.dsr is None
    assert result.reason == "artifact_identity_conflict"


@pytest.fixture
def correlation_file(tmp_path):
    path = tmp_path / "aligned.json"
    payload = {
        "experiment_id": "study",
        "protocol_fingerprint": "protocol",
        "selection_window": WINDOW,
        "observation_ids": ["day1", "day2", "day3", "day4"],
        "candidate_returns": {
            "a": [0.0, 0.01, 0.02, 0.03],
            "b": [0.0, 0.01, 0.02, 0.03],
        },
    }
    path.write_text(json.dumps(payload))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_correlation_requires_verified_aligned_matrix(pair, correlation_file):
    path, digest = correlation_file
    result = evaluate(pair, correlation_artifact=path)
    assert result.effective_n == 2
    assert result.effective_n_method == "nominal_n_unadjusted"
    assert result.correlation_artifact_sha256 is None

    result = evaluate(
        pair,
        correlation_artifact=path,
        correlation_artifact_sha256=digest,
        correlation_method=CORRELATION_METHOD,
    )
    assert result.eligible
    assert result.nominal_n == 2
    assert result.effective_n == pytest.approx(1)
    assert result.effective_n_method == CORRELATION_METHOD
    assert result.correlation_artifact_sha256 == digest


def test_correlation_hash_mismatch_rejects_dsr(pair, correlation_file):
    path, digest = correlation_file
    path.write_text("{}")
    result = evaluate(
        pair,
        correlation_artifact=path,
        correlation_artifact_sha256=digest,
        correlation_method=CORRELATION_METHOD,
    )
    assert result.dsr is None
    assert result.reason == "artifact_identity_conflict"


def test_hashed_matrix_with_wrong_candidate_membership_rejects_dsr(
    pair, correlation_file
):
    path, _ = correlation_file
    artifact = json.loads(path.read_text())
    artifact["candidate_returns"]["extra"] = [0, 1, 2, 3]
    path.write_text(json.dumps(artifact))
    result = evaluate(
        pair,
        correlation_artifact=path,
        correlation_artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        correlation_method=CORRELATION_METHOD,
    )
    assert result.dsr is None
    assert result.reason == "artifact_identity_conflict"


def test_partial_correlation_uses_fractional_effective_n(pair, correlation_file):
    path, _ = correlation_file
    artifact = json.loads(path.read_text())
    offset = 3**0.5
    artifact["candidate_returns"] = {
        "a": [-1, -1, 1, 1],
        "b": [-1 + offset, -1 - offset, 1 + offset, 1 - offset],
    }
    path.write_text(json.dumps(artifact))
    result = evaluate(
        pair,
        correlation_artifact=path,
        correlation_artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        correlation_method=CORRELATION_METHOD,
    )
    assert result.eligible
    assert result.effective_n == pytest.approx(1.5)
    assert result.sr0 == pytest.approx(
        _expected_max_sharpe(1.5, sr_std=result.sigma_sr)
    )
