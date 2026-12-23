"""Data model for a subnet snapshot.

A Snapshot is a point-in-time copy of one Bittensor subnet's incentive state:
the weight matrix validators set, the stake behind each validator, and the
values the chain itself computed from them (incentive, dividends, consensus,
validator trust).  Everything downstream -- validation, attack simulation,
reporting -- operates on this plain object, so the engine can run offline
against a recorded fixture with no chain connection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

U16_MAX = 65535.0


def _as_float_list(x: Any, n: int, default: float = 0.0) -> List[float]:
    out = [default] * n
    if isinstance(x, list):
        for i, v in enumerate(x[:n]):
            out[i] = float(v)
    return out


@dataclass
class Snapshot:
    netuid: int
    hotkeys: List[str]
    stake: np.ndarray                      # alpha stake per UID (validator weight)
    weights: List[List[List[int]]]         # per validator UID: [[uid, u16 weight], ...]
    block: Optional[int] = None
    chain: str = "Bittensor"
    tempo: Optional[int] = None
    kappa: Optional[float] = None
    activity_cutoff: Optional[int] = None
    min_allowed_weights: Optional[int] = None
    max_uids: int = 256
    last_update: Optional[List[int]] = None
    onchain: Dict[str, List[float]] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    # ---- construction -------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.hotkeys)

    def weight_matrix(self) -> np.ndarray:
        """Dense (n, n) float matrix in [0, 1] from the sparse u16 weights."""
        n = self.n
        w = np.zeros((n, n), dtype=float)
        for i, row in enumerate(self.weights[:n]):
            if not row:
                continue
            for pair in row:
                if not pair:
                    continue
                j, val = int(pair[0]), float(pair[1])
                if 0 <= j < n:
                    w[i, j] = val / U16_MAX
        return w

    def set_weight_matrix(self, w: np.ndarray) -> None:
        """Write a dense matrix back into sparse u16 form (chain representation)."""
        n = w.shape[0]
        rows: List[List[List[int]]] = []
        for i in range(n):
            row: List[List[int]] = []
            for j in range(n):
                v = int(round(float(w[i, j]) * U16_MAX))
                if v > 0:
                    row.append([j, v])
            rows.append(row)
        self.weights = rows

    def onchain_vector(self, name: str) -> Optional[np.ndarray]:
        """On-chain vector scaled to [0, 1] (chain stores u16)."""
        v = self.onchain.get(name)
        if not v:
            return None
        arr = np.asarray(_as_float_list(v, self.n), dtype=float)
        return arr / U16_MAX

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "netuid": self.netuid,
            "chain": self.chain,
            "block": self.block,
            "tempo": self.tempo,
            "kappa": self.kappa,
            "activity_cutoff": self.activity_cutoff,
            "min_allowed_weights": self.min_allowed_weights,
            "max_uids": self.max_uids,
            "hotkeys": list(self.hotkeys),
            "stake": [float(x) for x in np.asarray(self.stake, dtype=float)],
            "weights": self.weights,
            "last_update": list(self.last_update or []),
            "onchain": {k: [float(x) for x in v] for k, v in self.onchain.items()},
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Snapshot":
        return cls(
            netuid=int(d["netuid"]),
            chain=d.get("chain", "Bittensor"),
            block=d.get("block"),
            tempo=d.get("tempo"),
            kappa=d.get("kappa"),
            activity_cutoff=d.get("activity_cutoff"),
            min_allowed_weights=d.get("min_allowed_weights"),
            max_uids=int(d.get("max_uids", 256)),
            hotkeys=list(d["hotkeys"]),
            stake=np.asarray(d.get("stake") or [], dtype=float),
            weights=[[[int(a), int(b)] for a, b in row] for row in (d.get("weights") or [])],
            last_update=d.get("last_update") or None,
            onchain=d.get("onchain") or {},
            meta=d.get("meta") or {},
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "Snapshot":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def copy(self) -> "Snapshot":
        return Snapshot.from_dict(self.to_dict())
