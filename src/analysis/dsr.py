import hashlib
import json
import logging
import math
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from src.analysis.metrics import (
    DSR_ESTIMATOR_ID,
    _cross_trial_sigma_sr,
    _expected_max_sharpe,
    _psr,
    _trade_sharpe_inputs,
)

logger = logging.getLogger(__name__)

EXPECTED_MAX_VERSION = "bailey_lopez_de_prado_zero_null_v1"
CORRELATION_METHOD = "mean_pairwise_pearson_v1"
_SELECTION_KINDS = {"grid_search", "ga_search", "walk_forward_is", "selection_is"}
_SELECTION_ROLES = {"is", "selection_is", "walk_forward_is"}
_RERUN_ROLES = {"reproducibility", "reproducibility_check", "reproducibility_rerun"}
_NONTERMINAL_STATES = {"PENDING", "QUEUED", "RUNNING"}


_SHARPE_TIE_RTOL = 1e-12
_SHARPE_TIE_ATOL = 1e-12


@dataclass(frozen=True)
class DsrCandidate:
    """Selection evidence for one candidate execution, with fractional trade returns."""

    candidate_id: str
    returns: Sequence[float] | None
    protocol_fingerprint: str
    selection_window: tuple[str, str]
    estimator_version: str = DSR_ESTIMATOR_ID
    role: str = "selection_is"
    status: str = "COMPLETED"
    biased_cache: bool = False
    reportable: bool = True
    contains_oos_returns: bool = False
    artifact_identity_conflict: bool = False
    artifact_sha256: str | None = None


@dataclass(frozen=True)
class DsrEvaluationResult:
    eligible: bool
    dsr: float | None
    reason: str | None
    protocol_fingerprint: str
    experiment_id: str
    selected_candidate_id: str
    selected_raw_sharpe: float | None = None
    psr: float | None = None
    nominal_n: int = 0
    effective_n: float | None = None
    effective_n_method: str | None = None
    correlation_artifact_sha256: str | None = None
    sigma_sr: float | None = None
    sr0: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    n_observations: int | None = None
    estimator_version: str = DSR_ESTIMATOR_ID
    expected_max_version: str = EXPECTED_MAX_VERSION

    @property
    def status_reason(self) -> str | None:
        return self.reason

    def to_dict(self) -> dict:
        """Return the result as a strict JSON-compatible dictionary."""
        return {
            key: None
            if isinstance(value, float) and not math.isfinite(value)
            else value
            for key, value in asdict(self).items()
        }


def _is_oos(role: str) -> bool:
    return (
        "oos" in role.lower().replace("-", "_").split("_")
        or role.lower() == "out_of_sample"
    )


def _aligned_effective_n(
    path: Path,
    sha256: str,
    method: str,
    *,
    experiment_id: str,
    protocol_fingerprint: str,
    selection_window: tuple[str, str],
    candidate_ids: set[str],
) -> float:
    if method != CORRELATION_METHOD:
        raise ValueError(f"Unsupported correlation method: {method}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Correlation artifact SHA256 mismatch")
    artifact = json.loads(raw)
    if not isinstance(artifact, dict) or (
        artifact.get("experiment_id") != experiment_id
        or artifact.get("protocol_fingerprint") != protocol_fingerprint
        or artifact.get("selection_window") != list(selection_window)
    ):
        raise ValueError(
            "Correlation artifact does not match the experiment protocol and window"
        )

    columns = artifact.get("candidate_returns")
    if not isinstance(columns, dict) or columns.keys() != candidate_ids:
        raise ValueError("Correlation matrix must cover the exact candidate manifest")
    observations = artifact.get("observation_ids")
    if (
        not isinstance(observations, list)
        or len(observations) < 3
        or any(not isinstance(key, str) or not key.strip() for key in observations)
        or len(set(observations)) != len(observations)
    ):
        raise ValueError(
            "Correlation matrix requires at least three unique observation IDs"
        )

    matrix = np.asarray(
        [columns[candidate_id] for candidate_id in sorted(candidate_ids)], dtype=float
    )
    if (
        matrix.shape != (len(candidate_ids), len(observations))
        or not np.isfinite(matrix).all()
    ):
        raise ValueError(
            "Correlation matrix requires one finite return per candidate per observation"
        )

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        correlations = np.corrcoef(matrix)
    pairs = correlations[np.triu_indices(len(candidate_ids), k=1)]
    if not np.isfinite(pairs).all():
        raise ValueError("Correlation matrix has undefined pairwise correlations")
    rho = float(np.clip(pairs.mean(), 0.0, 1.0))
    if math.isclose(rho, 1.0, rel_tol=0.0, abs_tol=np.finfo(float).eps):
        return 1.0
    return rho + (1 - rho) * len(candidate_ids)


def evaluate_experiment_dsr(
    *,
    experiment_id: str,
    experiment_kind: str,
    sealed: bool,
    expected_candidate_ids: Collection[str],
    candidates: Sequence[DsrCandidate],
    protocol_fingerprint: str,
    selection_metric: str,
    selection_window: tuple[str, str],
    selected_candidate_id: str,
    artifact_identity_conflict: bool = False,
    correlation_artifact: Path | str | None = None,
    correlation_artifact_sha256: str | None = None,
    correlation_method: str | None = None,
) -> DsrEvaluationResult:
    """Deflate the verified winner against unique, protocol-compatible candidates.

    Supply the complete sealed candidate manifest via expected_candidate_ids.
    Recompute raw per-trade Sharpes from the candidate returns for the declared
    selection window. Exact reruns share a single entry in the Sharpe pool.
    """
    candidate_ids = {record.candidate_id for record in candidates}
    result = DsrEvaluationResult(
        eligible=False,
        dsr=None,
        reason=None,
        nominal_n=len(candidate_ids),
        experiment_id=experiment_id,
        protocol_fingerprint=protocol_fingerprint,
        selected_candidate_id=selected_candidate_id,
    )

    def unavailable(reason: str) -> DsrEvaluationResult:
        return replace(result, reason=reason)

    if _is_oos(experiment_kind) or any(
        _is_oos(record.role) or record.contains_oos_returns for record in candidates
    ):
        return unavailable("oos_excluded")
    if experiment_kind not in _SELECTION_KINDS:
        return unavailable("single_trial_no_multiple_testing")
    if not sealed:
        return unavailable("experiment_not_sealed")
    if (
        candidate_ids != set(expected_candidate_ids)
        or any(not candidate_id.strip() for candidate_id in candidate_ids)
        or any(record.status.upper() in _NONTERMINAL_STATES for record in candidates)
    ):
        return unavailable("incomplete_candidate_manifest")
    if len(candidate_ids) < 2:
        return unavailable("single_trial_no_multiple_testing")
    if selected_candidate_id not in candidate_ids:
        return unavailable("incomplete_candidate_manifest")
    if artifact_identity_conflict or any(
        record.artifact_identity_conflict for record in candidates
    ):
        return unavailable("artifact_identity_conflict")
    if any(
        record.status.upper() != "COMPLETED"
        or record.biased_cache
        or not record.reportable
        or record.role.lower() not in _SELECTION_ROLES | _RERUN_ROLES
        for record in candidates
    ):
        return unavailable("invalid_candidate_in_distribution")
    selectable_ids = {
        record.candidate_id
        for record in candidates
        if record.role.lower() in _SELECTION_ROLES
    }
    if selectable_ids != candidate_ids:
        return unavailable("incomplete_candidate_manifest")
    if not protocol_fingerprint.strip() or any(
        record.protocol_fingerprint != protocol_fingerprint
        or record.estimator_version != DSR_ESTIMATOR_ID
        for record in candidates
    ):
        return unavailable("incompatible_protocol")
    if (
        selection_metric != DSR_ESTIMATOR_ID
        or len(selection_window) != 2
        or not all(selection_window)
        or any(record.selection_window != selection_window for record in candidates)
    ):
        return unavailable("selection_metric_incompatible")

    unique_returns = {}
    digests = {}
    for record in candidates:
        candidate_id = record.candidate_id
        selected = candidate_id == selected_candidate_id
        invalid_reason = (
            "undefined_selected_sharpe"
            if selected
            else "invalid_candidate_in_distribution"
        )
        try:
            returns = np.asarray(record.returns, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return unavailable(invalid_reason)
        if returns.ndim != 1:
            return unavailable(invalid_reason)
        finite = np.isfinite(returns)
        if selected and np.count_nonzero(finite) < 3:
            return unavailable("insufficient_observations")
        if not finite.all():
            return unavailable(invalid_reason)

        original = unique_returns.setdefault(candidate_id, returns)
        if not np.array_equal(returns, original):
            return unavailable("artifact_identity_conflict")
        if record.artifact_sha256 is not None:
            digest = digests.setdefault(candidate_id, record.artifact_sha256)
            if digest != record.artifact_sha256:
                return unavailable("artifact_identity_conflict")

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        inputs = {
            candidate_id: _trade_sharpe_inputs(returns)
            for candidate_id, returns in sorted(unique_returns.items())
        }
    current = inputs[selected_candidate_id]
    result = replace(result, n_observations=current.n_observations)
    if current.raw_sr is None or not all(
        math.isfinite(value)
        for value in (current.raw_sr, current.skewness, current.kurtosis)
    ):
        return unavailable("undefined_selected_sharpe")
    sharpes = [value.raw_sr for value in inputs.values()]
    if any(sharpe is None or not math.isfinite(sharpe) for sharpe in sharpes):
        return unavailable("invalid_candidate_in_distribution")

    best = max(sharpes)
    if not math.isclose(
        current.raw_sr, best, rel_tol=_SHARPE_TIE_RTOL, abs_tol=_SHARPE_TIE_ATOL
    ):
        return unavailable("selection_metric_incompatible")

    nominal_n = result.nominal_n
    effective_n = float(nominal_n)
    effective_method = "nominal_n_unadjusted"
    verified_sha256 = None
    if (
        correlation_artifact is not None
        and correlation_artifact_sha256
        and correlation_method
    ):
        try:
            effective_n = _aligned_effective_n(
                Path(correlation_artifact),
                correlation_artifact_sha256,
                correlation_method,
                experiment_id=experiment_id,
                protocol_fingerprint=protocol_fingerprint,
                selection_window=selection_window,
                candidate_ids=candidate_ids,
            )
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            logger.warning(
                "Correlation artifact verification failed for %s: %s",
                experiment_id,
                exc,
            )
            return unavailable("artifact_identity_conflict")
        verified_sha256 = correlation_artifact_sha256
        effective_method = correlation_method

    with np.errstate(invalid="ignore", over="ignore"):
        sigma_sr = (
            0.0 if min(sharpes) == max(sharpes) else _cross_trial_sigma_sr(sharpes)
        )
    if not math.isfinite(sigma_sr):
        return unavailable("invalid_candidate_in_distribution")

    sr0 = _expected_max_sharpe(effective_n, sr_std=sigma_sr)
    if not math.isfinite(sr0):
        return unavailable("invalid_candidate_in_distribution")
    psr_args = (
        current.raw_sr,
        current.n_observations,
        current.skewness,
        current.kurtosis,
    )
    psr = _psr(*psr_args)
    dsr = _psr(*psr_args, benchmark_sharpe=sr0)
    if not (math.isfinite(psr) and math.isfinite(dsr)):
        return unavailable("undefined_selected_sharpe")

    return replace(
        result,
        eligible=True,
        dsr=dsr,
        reason="empirical_zero_variance" if sigma_sr == 0 else None,
        selected_raw_sharpe=current.raw_sr,
        psr=psr,
        effective_n=effective_n,
        effective_n_method=effective_method,
        correlation_artifact_sha256=verified_sha256,
        sigma_sr=sigma_sr,
        sr0=sr0,
        skewness=current.skewness,
        kurtosis=current.kurtosis,
    )
