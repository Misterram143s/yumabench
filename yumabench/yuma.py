"""A re-implementation of Bittensor's Yuma Consensus scoring path.

The chain turns a validator weight matrix plus validator stake into four
scalars per UID every tempo: consensus, incentive, dividends and validator
trust.  Those are the numbers that decide who gets emission, so a subnet
designer who wants to test a mechanism (or audit a live one) needs to be able
to compute them from the same inputs.

What is implemented here, in order:

1. row normalisation of the weight matrix
2. chain-side filters: inactive validators, validators below min_allowed_weights
3. consensus  C_j = stake-weighted median over validators of W[:, j], clipped to kappa
4. rank       R_j = sum_i S_i * min(W_ij, C_j) / sum_i S_i
5. incentive  I_j = R_j normalised to sum 1
6. trust      T_i = sum_j min(W_ij, C_j) / sum_j W_ij
7. dividends  D_i proportional to S_i * sum_j I_j * min(W_ij, C_j) / sum_j W_ij

Scope: this reproduces the scoring path.  It does not model emission pricing,
alpha/TAO pools, owner cuts or per-block emission, so nothing here should be
read as an emission forecast.  `docs/VALIDATION.md` records how closely the
recomputation matches live chain state, measured, not asserted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

U16_MAX = 65535.0


@dataclass
class YumaParams:
    """Parameters that change the scoring result."""

    kappa: float = 0.5                 # consensus clip (chain default 32767/65535)
    use_stake: bool = True             # False => every validator counts equally
    apply_activity_cutoff: bool = True
    apply_min_allowed_weights: bool = True
    epsilon: float = 1e-12


@dataclass
class YumaResult:
    consensus: np.ndarray       # (n,)
    rank: np.ndarray            # (n,)
    incentive: np.ndarray       # (n,) sums to 1
    trust: np.ndarray           # (n,) per validator
    dividends: np.ndarray       # (n,) sums to 1
    weights: np.ndarray         # (n, n) normalised weight matrix actually scored
    excluded: np.ndarray        # (n,) bool, validators whose weights were ignored
    params: YumaParams

    def as_u16(self, name: str) -> np.ndarray:
        v = getattr(self, name)
        return np.clip(np.round(np.asarray(v, dtype=float) * U16_MAX), 0, U16_MAX)


def normalize_rows(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    row = w.sum(axis=1, keepdims=True)
    out = np.zeros_like(w)
    nz = row[:, 0] > 0
    out[nz] = w[nz] / row[nz]
    return out


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Column-wise weighted median.

    values  (n_validators, n_uids), weights (n_validators,)
    returns (n_uids,)

    Ties are resolved toward the lower value, matching a cumulative-weight
    scan from the bottom.  When every weight is zero the median degenerates to
    the unweighted median, which is what the chain does when stake is absent.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float).ravel()
    n, m = values.shape
    if n == 0 or m == 0:
        return np.zeros(m)
    if weights.sum() <= 0:
        weights = np.ones(n, dtype=float)
    order = np.argsort(values, axis=0, kind="mergesort")
    v = np.take_along_axis(values, order, axis=0)
    w = weights[order]
    cum = np.cumsum(w, axis=0)
    half = 0.5 * w.sum(axis=0)          # per-column total stake
    idx = (cum >= half - 1e-12).argmax(axis=0)
    return v[idx, np.arange(m)]


def _validator_filters(
    w: np.ndarray,
    snapshot_last_update: Optional[np.ndarray],
    block: Optional[int],
    activity_cutoff: Optional[int],
    min_allowed_weights: Optional[int],
    params: YumaParams,
) -> np.ndarray:
    """Boolean mask of validators whose weights the chain would ignore."""
    n = w.shape[0]
    excluded = np.zeros(n, dtype=bool)
    if params.apply_activity_cutoff and snapshot_last_update is not None and block is not None and activity_cutoff:
        inactive = (block - snapshot_last_update) > activity_cutoff
        excluded |= inactive
    if params.apply_min_allowed_weights and min_allowed_weights:
        counts = (w > 0).sum(axis=1)
        excluded |= counts < min_allowed_weights
    return excluded


def run_yuma(
    w: np.ndarray,
    stake: np.ndarray,
    params: Optional[YumaParams] = None,
    last_update: Optional[np.ndarray] = None,
    block: Optional[int] = None,
    activity_cutoff: Optional[int] = None,
    min_allowed_weights: Optional[int] = None,
) -> YumaResult:
    params = params or YumaParams()
    w = normalize_rows(np.asarray(w, dtype=float))
    n = w.shape[0]
    stake = np.asarray(stake, dtype=float).ravel()
    if stake.size < n:
        stake = np.concatenate([stake, np.zeros(n - stake.size)])
    stake = np.clip(stake[:n], 0.0, None)

    excluded = _validator_filters(
        w,
        None if last_update is None else np.asarray(last_update, dtype=float),
        block,
        activity_cutoff,
        min_allowed_weights,
        params,
    )
    w_scored = w.copy()
    if excluded.any():
        w_scored[excluded, :] = 0.0

    weights_for_median = stake if (params.use_stake and stake.sum() > 0) else np.ones(n)
    if excluded.any():
        weights_for_median = np.where(excluded, 0.0, weights_for_median)

    consensus = weighted_median(w_scored, weights_for_median)
    consensus = np.clip(consensus, 0.0, params.kappa)

    clipped = np.minimum(w_scored, consensus[None, :])
    total_stake = weights_for_median.sum()
    if total_stake <= 0:
        total_stake = 1.0
    rank = (weights_for_median[:, None] * clipped).sum(axis=0) / total_stake

    rank_sum = rank.sum()
    incentive = rank / rank_sum if rank_sum > params.epsilon else np.zeros(n)

    row_agree = clipped.sum(axis=1)
    row_total = w.sum(axis=1)
    trust = np.divide(row_agree, row_total, out=np.zeros(n), where=row_total > params.epsilon)

    dividend_raw = stake * np.divide(row_agree, row_total, out=np.zeros(n), where=row_total > params.epsilon)
    # Each validator earns the incentive it correctly predicted, weighted by stake.
    dividend_raw = stake * (clipped @ incentive) / np.maximum(row_total, params.epsilon)
    dividend_sum = dividend_raw.sum()
    dividends = dividend_raw / dividend_sum if dividend_sum > params.epsilon else np.zeros(n)

    return YumaResult(
        consensus=consensus,
        rank=rank,
        incentive=incentive,
        trust=trust,
        dividends=dividends,
        weights=w_scored,
        excluded=excluded,
        params=params,
    )


def run_from_snapshot(snapshot, params: Optional[YumaParams] = None) -> YumaResult:
    kappa = params.kappa if params else None
    if kappa is None:
        kappa = snapshot.kappa if snapshot.kappa is not None else 0.5
    p = YumaParams(**(params.__dict__ if params else {}))
    p.kappa = float(kappa)
    lu = np.asarray(snapshot.last_update, dtype=float) if snapshot.last_update else None
    return run_yuma(
        snapshot.weight_matrix(),
        np.asarray(snapshot.stake, dtype=float),
        params=p,
        last_update=lu,
        block=snapshot.block,
        activity_cutoff=snapshot.activity_cutoff,
        min_allowed_weights=snapshot.min_allowed_weights,
    )


def compare_to_chain(result: YumaResult, snapshot) -> Dict[str, Dict[str, float]]:
    """Compare recomputed vectors with the chain's own, in u16 space."""
    from .metrics import vector_agreement

    out: Dict[str, Dict[str, float]] = {}
    for name in ("incentive", "dividends", "consensus", "trust", "validator_trust"):
        key = name
        if key == "trust" and snapshot.onchain_vector("trust") is None:
            key = "validator_trust"
        ref = snapshot.onchain_vector(key)
        if ref is None:
            continue
        mine = getattr(result, "trust" if name == "validator_trust" else name)
        out[name] = vector_agreement(np.asarray(mine, dtype=float), ref)
    return out
