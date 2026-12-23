"""Agreement and concentration metrics.

Two families:

* agreement  -- how close a recomputed vector is to the chain's own vector
* concentration -- how lopsided a distribution of incentive is

Concentration is what an incentive mechanism is judged on in practice: a
mechanism where the top miner takes 80% of emission is a different product
from one where it takes 8%, and both can be "correct" under their own rules.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (Spearman needs this)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # average ties
    uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(uniq) < len(x):
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return ranks


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size < 2:
        return float("nan")
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(_rankdata(a), _rankdata(b))


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    k = max(1, min(k, a.size))
    ta = set(np.argsort(-a, kind="mergesort")[:k].tolist())
    tb = set(np.argsort(-b, kind="mergesort")[:k].tolist())
    return len(ta & tb) / float(k)


def vector_agreement(mine: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Agreement of a recomputed u16-scale vector with the chain's vector."""
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if mine.size != ref.size:
        n = min(mine.size, ref.size)
        mine, ref = mine[:n], ref[:n]
    diff = mine - ref
    return {
        "pearson": pearson(mine, ref),
        "spearman": spearman(mine, ref),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "top10_overlap": topk_overlap(mine, ref, 10),
        "top20_overlap": topk_overlap(mine, ref, 20),
        "n": float(mine.size),
    }


def gini(x: np.ndarray) -> float:
    """Gini coefficient of a non-negative distribution (0 equal, 1 maximal)."""
    x = np.sort(np.clip(np.asarray(x, dtype=float).ravel(), 0, None))
    n = x.size
    if n == 0 or x.sum() <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * (idx * x).sum()) / (n * x.sum()) - (n + 1.0) / n)


def hhi(x: np.ndarray) -> float:
    """Herfindahl-Hirschman index on shares (0..1; 1 = one holder)."""
    x = np.clip(np.asarray(x, dtype=float).ravel(), 0, None)
    total = x.sum()
    if total <= 0:
        return 0.0
    s = x / total
    return float((s ** 2).sum())


def top_share(x: np.ndarray, k: int) -> float:
    x = np.clip(np.asarray(x, dtype=float).ravel(), 0, None)
    total = x.sum()
    if total <= 0:
        return 0.0
    k = max(1, min(k, x.size))
    return float(np.sort(x)[::-1][:k].sum() / total)


def effective_holders(x: np.ndarray) -> float:
    """1 / HHI -- the equivalent number of equal-sized holders."""
    h = hhi(x)
    return float(1.0 / h) if h > 0 else 0.0


def concentration(x: np.ndarray, ks: Iterable[int] = (1, 5, 10)) -> Dict[str, float]:
    out = {"gini": gini(x), "hhi": hhi(x), "effective_holders": effective_holders(x)}
    for k in ks:
        out[f"top{k}_share"] = top_share(x, k)
    return out


def l1(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(a.size, b.size)
    return float(np.abs(a[:n] - b[:n]).sum())


def robustness_score(baseline_incentive: np.ndarray, attacked_incentive: np.ndarray,
                     attacker_uids: Iterable[int], honest_uid_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """How much an attack moved emission, as a 0-100 score (100 = unmoved).

    Three measured components, equal weight:

    * retention   -- share of honest incentive that survived the attack
    * containment -- how little of total incentive the attacker ended up with
    * stability   -- 1 - L1 distance between the two incentive distributions

    The weights are a stated design choice, not a physical constant; they are
    here so different mechanisms can be compared on the same scale.
    """
    base = np.asarray(baseline_incentive, dtype=float)
    atk = np.asarray(attacked_incentive, dtype=float)
    n = min(base.size, atk.size)
    base, atk = base[:n], atk[:n]
    attackers = [i for i in attacker_uids if 0 <= i < n]
    mask = np.ones(n, dtype=bool)
    mask[attackers] = False
    if honest_uid_mask is not None:
        mask &= np.asarray(honest_uid_mask, dtype=bool)[:n]
    base_honest = base[mask].sum()
    atk_honest = atk[mask].sum()
    retention = float(atk_honest / base_honest) if base_honest > 0 else 1.0
    captured = float(atk[attackers].sum()) if attackers else 0.0
    containment = 1.0 - captured
    stability = 1.0 - 0.5 * l1(base, atk)
    score = 100.0 * (max(0.0, min(1.0, retention)) + max(0.0, min(1.0, containment)) + max(0.0, min(1.0, stability))) / 3.0
    return {
        "score": score,
        "honest_retention": retention,
        "attacker_share": captured,
        "containment": containment,
        "distribution_stability": stability,
    }
