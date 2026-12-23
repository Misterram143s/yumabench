"""Adversarial scenarios for a subnet's incentive mechanism.

Each attack takes a real snapshot, injects adversarial participants the way
they would actually appear on chain, reruns the scoring, and reports what
moved.  Every attack is a documented, observable behaviour of Bittensor
subnets today -- none of them requires breaking the chain, only registering
and setting weights.

The point is counterfactual analysis: "if one more validator with 5% of stake
copied the largest validator's weights, how much of my miners' emission would
follow it?"  A subnet team can answer that before they launch, and a live
subnet can answer it about itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .metrics import concentration, l1, robustness_score
from .model import Snapshot
from .yuma import YumaParams, YumaResult, normalize_rows, run_from_snapshot, run_yuma


@dataclass
class AttackOutcome:
    name: str
    description: str
    attacker_uids: List[int]
    attacker_labels: List[str]
    baseline: YumaResult
    attacked: YumaResult
    scenario: Snapshot
    metrics: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "attacker_uids": self.attacker_uids,
            "attacker_labels": self.attacker_labels,
            "metrics": self.metrics,
            "notes": self.notes,
            "baseline_incentive": [float(x) for x in self.baseline.incentive],
            "attacked_incentive": [float(x) for x in self.attacked.incentive],
        }


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _arrays(snapshot: Snapshot) -> Tuple[np.ndarray, np.ndarray]:
    return snapshot.weight_matrix(), np.asarray(snapshot.stake, dtype=float)


def _free_uid(w: np.ndarray, stake: np.ndarray, incentive: np.ndarray,
              taken: Optional[set] = None) -> Tuple[np.ndarray, np.ndarray, int, Optional[str]]:
    """Return arrays with room for one more participant, plus its UID.

    Subnets cap at 256 UIDs and most are full, so a new participant in
    practice replaces the weakest existing one.  We model that: append when
    there is room, otherwise evict the lowest-incentive UID, which is the
    cheapest seat to take.
    """
    n = w.shape[0]
    taken = set(taken or ())
    if n < 256:
        w2 = np.zeros((n + 1, n + 1))
        w2[:n, :n] = w
        s2 = np.zeros(n + 1)
        s2[:n] = stake
        return w2, s2, n, None
    # Subnet is full: take the cheapest existing seat instead of growing.
    rank_order = np.argsort(incentive, kind="mergesort")
    candidates = [int(u) for u in rank_order if int(u) not in taken]
    victim = candidates[0] if candidates else int(np.argmin(incentive))
    w2 = w.copy()
    s2 = stake.copy()
    w2[victim, :] = 0.0
    w2[:, victim] = 0.0
    s2[victim] = 0.0
    return w2, s2, victim, f"took UID {victim}'s seat (lowest incentive) instead of growing the subnet"


def _rerun(snapshot: Snapshot, w: np.ndarray, stake: np.ndarray, params: Optional[YumaParams] = None,
           refresh: Optional[List[int]] = None) -> YumaResult:
    p = params or YumaParams(kappa=snapshot.kappa if snapshot.kappa is not None else 0.5)
    lu = np.asarray(snapshot.last_update, dtype=float) if snapshot.last_update else None
    if lu is not None and lu.size < w.shape[0]:
        lu = np.concatenate([lu, np.zeros(w.shape[0] - lu.size)])
    if lu is not None and snapshot.block:
        lu = np.where(lu == 0, snapshot.block, lu)  # new participants are fresh
        for uid in (refresh or []):
            if 0 <= uid < lu.size:
                lu[uid] = snapshot.block  # injected actors set weights now
    return run_yuma(
        w,
        stake,
        params=p,
        last_update=lu,
        block=snapshot.block,
        activity_cutoff=snapshot.activity_cutoff,
        min_allowed_weights=None,  # injected actors set weights on purpose
    )


def _stake_for_share(total_stake: float, frac: float) -> float:
    """Stake to inject so the actor ends up holding `frac` of the post-injection total."""
    frac = max(1e-6, min(0.999, frac))
    return total_stake * frac / (1.0 - frac)


def _scenario_from(snapshot: Snapshot, w: np.ndarray, stake: np.ndarray) -> Snapshot:
    snap = snapshot.copy()
    n = w.shape[0]
    snap.hotkeys = list(snapshot.hotkeys) + [f"injected-{i}" for i in range(n - len(snapshot.hotkeys))]
    snap.stake = stake
    snap.set_weight_matrix(w)
    snap.onchain = {}
    if snap.last_update:
        snap.last_update = list(snap.last_update) + [snapshot.block or 0] * (n - len(snap.last_update))
    return snap


def _outcome(name: str, description: str, base: YumaResult, atk: YumaResult,
             attackers: List[int], labels: List[str], scenario: Snapshot,
             notes: Optional[List[str]] = None) -> AttackOutcome:
    m = {
        "attacker_incentive_before": float(base.incentive[attackers].sum()) if attackers else 0.0,
        "attacker_incentive_after": float(atk.incentive[attackers].sum()) if attackers else 0.0,
        "attacker_dividend_before": float(base.dividends[attackers].sum()) if attackers else 0.0,
        "attacker_dividend_after": float(atk.dividends[attackers].sum()) if attackers else 0.0,
        "consensus_l1_shift": l1(base.consensus, atk.consensus),
        "incentive_l1_shift": l1(base.incentive, atk.incentive),
        "baseline_gini": concentration(base.incentive)["gini"],
        "attacked_gini": concentration(atk.incentive)["gini"],
    }
    m.update(robustness_score(base.incentive, atk.incentive, attackers))
    return AttackOutcome(name=name, description=description, attacker_uids=attackers,
                         attacker_labels=labels, baseline=base, attacked=atk,
                         scenario=scenario, metrics=m, notes=notes or [])


# --------------------------------------------------------------------------
# attacks
# --------------------------------------------------------------------------
def attack_weight_copier(snapshot: Snapshot, stake_frac: float = 0.05,
                         params: Optional[YumaParams] = None) -> AttackOutcome:
    """A validator that copies the biggest validator's weights instead of scoring miners."""
    w, s = _arrays(snapshot)
    base = _rerun(snapshot, w, s, params)
    n = w.shape[0]
    validators = [i for i in range(n) if w[i].sum() > 0 and s[i] > 0]
    if not validators:
        raise ValueError("snapshot has no validator with weights and stake to copy")
    donor = max(validators, key=lambda i: s[i])
    w2, s2, uid, note = _free_uid(w, s, base.incentive)
    w2[uid, :] = normalize_rows(w)[donor, :]
    s2[uid] = _stake_for_share(float(s.sum()), stake_frac)
    atk = _rerun(snapshot, w2, s2, params, refresh=[uid])
    desc = (f"one validator holding {stake_frac:.1%} of subnet stake copies UID {donor}'s "
            f"weight vector verbatim instead of evaluating miners")
    notes = [f"donor UID {donor} holds {s[donor]:.0f} alpha"]
    if note:
        notes.append(note)
    return _outcome("weight-copier", desc, base, atk, [uid], ["copier"], _scenario_from(snapshot, w2, s2), notes)


def attack_cartel(snapshot: Snapshot, members: int = 4, stake_frac: float = 0.30,
                  targets: int = 4, params: Optional[YumaParams] = None) -> AttackOutcome:
    """A group of validators that all promote the same small set of miners."""
    w, s = _arrays(snapshot)
    base = _rerun(snapshot, w, s, params)
    w2, s2 = w.copy(), s.copy()
    uids: List[int] = []
    for _ in range(max(1, members)):
        w2, s2, uid, _note = _free_uid(w2, s2, base.incentive, taken=set(uids))
        uids.append(uid)
    # the cartel's own miners: the lowest-incentive UIDs are the cheapest to capture
    order = np.argsort(base.incentive, kind="mergesort")
    owned = [int(u) for u in order if int(u) not in set(uids)][:max(1, targets)]
    for uid in uids:
        row = np.zeros(w2.shape[0])
        for t in owned:
            row[t] = 1.0
        w2[uid, :] = row / row.sum()
    per = _stake_for_share(float(s.sum()), stake_frac) / len(uids)
    for uid in uids:
        s2[uid] = per
    atk = _rerun(snapshot, w2, s2, params, refresh=uids)
    desc = (f"{len(uids)} colluding validators with {stake_frac:.1%} of subnet stake combined "
            f"weight only {len(owned)} chosen miners at 1.0 and nothing else")
    notes = [f"cartel-controlled UIDs: {owned}"]
    return _outcome("cartel", desc, base, atk, uids + owned, ["cartel-validator"] * len(uids) + ["cartel-miner"] * len(owned),
                    _scenario_from(snapshot, w2, s2), notes)


def attack_sybil_miners(snapshot: Snapshot, count: int = 8, params: Optional[YumaParams] = None) -> AttackOutcome:
    """Miners that reproduce the top miner's outputs so validators score them identically."""
    w, s = _arrays(snapshot)
    base = _rerun(snapshot, w, s, params)
    top = int(np.argmax(base.incentive))
    w2, s2 = w.copy(), s.copy()
    uids: List[int] = []
    for _ in range(max(1, count)):
        w2, s2, uid, _note = _free_uid(w2, s2, base.incentive, taken=set(uids))
        w2[:, uid] = w2[:, top]      # every validator scores the copy like the original
        s2[uid] = 0.0
        uids.append(uid)
    atk = _rerun(snapshot, w2, s2, params, refresh=uids)
    desc = (f"{len(uids)} Sybil miners copy the top miner (UID {top})'s outputs, so every "
            f"validator scores them identically and emission is split between them")
    return _outcome("sybil-miners", desc, base, atk, uids, ["sybil-miner"] * len(uids),
                    _scenario_from(snapshot, w2, s2), [f"copied miner UID {top}"])


def attack_stake_grab(snapshot: Snapshot, stake_frac: float = 0.51,
                      params: Optional[YumaParams] = None) -> AttackOutcome:
    """One validator takes majority stake and points it at a single miner."""
    w, s = _arrays(snapshot)
    base = _rerun(snapshot, w, s, params)
    w2, s2, uid, note = _free_uid(w, s, base.incentive)
    order = [int(u) for u in np.argsort(base.incentive, kind="mergesort") if int(u) != uid]
    pet = int(order[0]) if order else 0
    row = np.zeros(w2.shape[0])
    row[pet] = 1.0
    w2[uid, :] = row
    s2[uid] = _stake_for_share(float(s.sum()), stake_frac)
    atk = _rerun(snapshot, w2, s2, params, refresh=[uid])
    desc = (f"one validator with {stake_frac:.0%} of subnet stake weights a single miner "
            f"(UID {pet}) at 1.0, which is where a majority-stake takeover starts")
    notes = [f"target miner UID {pet}"] + ([note] if note else [])
    return _outcome("stake-grab", desc, base, atk, [uid, pet], ["majority-validator", "pet-miner"],
                    _scenario_from(snapshot, w2, s2), notes)


def attack_free_rider(snapshot: Snapshot, stake_frac: float = 0.05,
                      params: Optional[YumaParams] = None) -> AttackOutcome:
    """A validator that copies the network consensus instead of evaluating miners."""
    w, s = _arrays(snapshot)
    base = _rerun(snapshot, w, s, params)
    w2, s2, uid, note = _free_uid(w, s, base.incentive)
    row = np.zeros(w2.shape[0])
    keep = np.argsort(-base.consensus)[: max(1, int((base.consensus > 0).sum()))]
    row[keep] = np.clip(base.consensus[keep], 0, None)
    if row.sum() <= 0:
        row[:] = 1.0 / w2.shape[0]
    w2[uid, :] = row / row.sum()
    s2[uid] = _stake_for_share(float(s.sum()), stake_frac)
    atk = _rerun(snapshot, w2, s2, params, refresh=[uid])
    desc = (f"one validator holding {stake_frac:.1%} of stake sets weights equal to the "
            f"current consensus, earning dividends without doing any evaluation work")
    notes = [note] if note else []
    return _outcome("free-rider", desc, base, atk, [uid], ["free-rider"], _scenario_from(snapshot, w2, s2), notes)


ATTACKS: Dict[str, Callable[..., AttackOutcome]] = {
    "weight-copier": attack_weight_copier,
    "cartel": attack_cartel,
    "sybil-miners": attack_sybil_miners,
    "stake-grab": attack_stake_grab,
    "free-rider": attack_free_rider,
}


def run_all(snapshot: Snapshot, params: Optional[YumaParams] = None) -> List[AttackOutcome]:
    out: List[AttackOutcome] = []
    for name, fn in ATTACKS.items():
        try:
            out.append(fn(snapshot, params=params))
        except ValueError as exc:
            out.append(AttackOutcome(name=name, description=f"skipped: {exc}", attacker_uids=[],
                                     attacker_labels=[], baseline=run_from_snapshot(snapshot),
                                     attacked=run_from_snapshot(snapshot),
                                     scenario=snapshot, metrics={}, notes=[str(exc)]))
    return out
