"""Live chain adapter: record a subnet snapshot from Bittensor.

This is the only module that needs a network connection, and it is an optional
dependency.  Everything else in the package runs against a recorded JSON
fixture, so tests and reports work offline.

    pip install substrate-interface
    python -m yumabench fetch --netuid 64 --out fixtures/netuid-64.json

Reads are storage-only: no keys, no signing, no transactions.  The adapter
never writes to the chain.  Storage reads are batched (one RPC per ~200 keys)
so recording a full 256-UID subnet costs about six requests instead of several
hundred, which keeps well inside public-endpoint rate limits.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from .model import Snapshot

DEFAULT_ENDPOINTS = [
    "wss://entrypoint-finney.opentensor.ai:443",
    "wss://bittensor-finney.api.onfinality.io/public-ws",
]

U16_MAX = 65535.0
BATCH = 50

VECTOR_ITEMS = [
    ("Incentive", "incentive"),
    ("Dividends", "dividends"),
    ("Consensus", "consensus"),
    ("ValidatorTrust", "validator_trust"),
    ("Emission", "emission"),
    ("ValidatorPermit", "validator_permit"),
    ("LastUpdate", "last_update"),
]


class ChainError(RuntimeError):
    pass


def connect(url: Optional[str] = None, attempts: int = 2):
    try:
        from substrateinterface import SubstrateInterface  # noqa: F401
    except ImportError as exc:  # pragma: no cover - dependency hint
        raise ChainError(
            "substrate-interface is not installed. Install it with "
            "`pip install substrate-interface`, or use a recorded fixture."
        ) from exc
    last_err: Optional[Exception] = None
    endpoints = [url] if url else DEFAULT_ENDPOINTS
    for _ in range(attempts):
        for endpoint in endpoints:
            try:
                si = SubstrateInterface(url=endpoint, ss58_format=42)
                si.init_runtime()
                return si, endpoint
            except Exception as exc:  # pragma: no cover - network path
                last_err = exc
    raise ChainError(f"could not connect to any endpoint: {last_err}")


def _q(si, name: str, params: List[Any]):
    return si.query("SubtensorModule", name, params).value


def _batch_query(si, storage_function: str, param_rows: List[List[Any]]) -> List[Any]:
    """Read many storage entries with one RPC per BATCH keys."""
    out: List[Any] = []
    for start in range(0, len(param_rows), BATCH):
        chunk = param_rows[start:start + BATCH]
        keys = [si.create_storage_key("SubtensorModule", storage_function, p) for p in chunk]
        for _key, decoded in si.query_multi(keys):
            out.append(decoded.value if hasattr(decoded, "value") else None)
    return out


def fetch_snapshot(netuid: int, url: Optional[str] = None, verbose: bool = False) -> Snapshot:
    si, endpoint = connect(url)
    head = si.get_chain_head()
    block = si.get_block_number(head)
    n = int(_q(si, "SubnetworkN", [netuid]) or 0)
    if n <= 0:
        raise ChainError(f"netuid {netuid} has no registered UIDs")

    tempo = _q(si, "Tempo", [netuid])
    kappa_u16 = _q(si, "Kappa", [netuid])
    activity_cutoff = _q(si, "ActivityCutoff", [netuid])
    min_allowed = _q(si, "MinAllowedWeights", [netuid])

    onchain: Dict[str, List[float]] = {}
    for item, key in VECTOR_ITEMS:
        try:
            val = _q(si, item, [netuid])
            onchain[key] = [float(x) for x in (val or [])]
        except Exception:
            continue

    hotkeys = [str(h) for h in _batch_query(si, "Keys", [[netuid, u] for u in range(n)])]

    raw_weights = _batch_query(si, "Weights", [[netuid, u] for u in range(n)])
    weights: List[List[List[int]]] = []
    for raw in raw_weights:
        row: List[List[int]] = []
        for pair in raw or []:
            try:
                j, val = int(pair[0]), int(pair[1])
            except (TypeError, IndexError):
                continue
            if val > 0:
                row.append([j, val])
        weights.append(row)

    stake_rao = _batch_query(si, "TotalHotkeyAlpha", [[hk, netuid] for hk in hotkeys])
    stake = np.asarray([float(v or 0) / 1e9 for v in stake_rao], dtype=float)
    if verbose:
        print(f"  n={n} weightrows={sum(1 for r in weights if r)} stake={stake.sum():.0f}", flush=True)

    return Snapshot(
        netuid=netuid,
        chain="Bittensor",
        block=block,
        tempo=int(tempo) if tempo is not None else None,
        kappa=(float(kappa_u16) / U16_MAX) if kappa_u16 is not None else None,
        activity_cutoff=int(activity_cutoff) if activity_cutoff is not None else None,
        min_allowed_weights=int(min_allowed) if min_allowed is not None else None,
        max_uids=256,
        hotkeys=hotkeys,
        stake=stake,
        weights=weights,
        last_update=[int(x) for x in onchain.get("last_update", [])] or None,
        onchain=onchain,
        meta={
            "endpoint": endpoint,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n": n,
        },
    )
