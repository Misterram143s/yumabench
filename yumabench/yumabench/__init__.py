"""YumaBench: validate and stress-test a Bittensor subnet's incentive mechanism.

Public surface:

    Snapshot        a recorded subnet state (weights, stake, the chain's own numbers)
    run_from_snapshot(snapshot) -> YumaResult
    attacks.run_all(snapshot)
    chain.fetch_snapshot(netuid)     (optional: needs substrate-interface)
"""
from .model import Snapshot  # noqa: F401
from .yuma import YumaParams, YumaResult, run_from_snapshot, run_yuma  # noqa: F401

__version__ = "0.1.0"
__all__ = ["Snapshot", "YumaParams", "YumaResult", "run_from_snapshot", "run_yuma", "__version__"]
