"""Command line interface.

    python -m yumabench fetch   --netuid 64 --out fixtures/netuid-64.json
    python -m yumabench validate --snapshot fixtures/netuid-64.json
    python -m yumabench attack  --snapshot fixtures/netuid-64.json
    python -m yumabench report  --snapshot fixtures/netuid-64.json --out reports/
    python -m yumabench demo    --snapshot fixtures/netuid-64.json --out reports/

`fetch` is the only command that touches the network.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

from . import attacks as attacks_mod
from .metrics import vector_agreement
from .model import Snapshot
from .report import render_html, render_markdown
from .yuma import YumaParams, run_from_snapshot


def _agreement(snapshot: Snapshot, result) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    pairs = [
        ("incentive", result.incentive, "incentive"),
        ("dividends", result.dividends, "dividends"),
        ("consensus", result.consensus, "consensus"),
        ("validator_trust", result.trust, "validator_trust"),
    ]
    for label, mine, key in pairs:
        ref = snapshot.onchain_vector(key)
        if ref is None:
            continue
        out[label] = vector_agreement(mine, ref)
    return out


def _print_agreement(agreement: Dict[str, Dict[str, float]]) -> None:
    print(f"{'vector':18s}{'pearson':>9s}{'spearman':>10s}{'mae':>9s}{'max':>9s}{'top10':>8s}")
    for name, m in agreement.items():
        print(f"{name:18s}{m['pearson']:9.3f}{m['spearman']:10.3f}{m['mae']:9.4f}{m['max_abs']:9.4f}{m['top10_overlap']:8.2f}")


def cmd_fetch(args) -> int:
    from .chain import fetch_snapshot  # imported lazily: needs substrate-interface

    snap = fetch_snapshot(args.netuid, url=args.url, verbose=not args.quiet)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    snap.save(args.out)
    print(f"wrote {args.out}: netuid {snap.netuid}, block {snap.block}, {snap.n} UIDs, "
          f"{sum(1 for r in snap.weights if r)} validators set weights")
    return 0


def cmd_validate(args) -> int:
    snap = Snapshot.load(args.snapshot)
    result = run_from_snapshot(snap)
    agreement = _agreement(snap, result)
    print(f"subnet {snap.netuid} at block {snap.block}, {snap.n} UIDs")
    if not agreement:
        print("snapshot has no on-chain vectors to compare against")
        return 1
    _print_agreement(agreement)
    if args.json:
        print(json.dumps(agreement, indent=1))
    worst = min(m["pearson"] for m in agreement.values())
    return 0 if worst >= args.min_pearson else 2


def cmd_attack(args) -> int:
    snap = Snapshot.load(args.snapshot)
    base = run_from_snapshot(snap)
    if args.attack == "all":
        outcomes = attacks_mod.run_all(snap)
    else:
        fn = attacks_mod.ATTACKS[args.attack]
        outcomes = [fn(snap)]
    print(f"{'attack':16s}{'score':>7s}{'retain':>8s}{'emission':>10s}{'divs':>7s}{'l1':>8s}")
    for o in outcomes:
        m = o.metrics
        print(f"{o.name:16s}{m.get('score', 0):7.1f}{m.get('honest_retention', 0):8.3f}"
              f"{m.get('attacker_incentive_after', 0):10.3f}{m.get('attacker_dividend_after', 0):7.3f}"
              f"{m.get('consensus_l1_shift', 0):8.4f}")
    if args.json:
        print(json.dumps([o.to_dict() for o in outcomes], indent=1))
    return 0


def cmd_report(args) -> int:
    snap = Snapshot.load(args.snapshot)
    result = run_from_snapshot(snap)
    agreement = _agreement(snap, result)
    outcomes = attacks_mod.run_all(snap) if not args.no_attacks else []
    os.makedirs(args.out, exist_ok=True)
    stem = f"subnet-{snap.netuid}-block-{snap.block}"
    md_path = os.path.join(args.out, stem + ".md")
    html_path = os.path.join(args.out, stem + ".html")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(snap, result, agreement, outcomes))
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(render_html(snap, result, agreement, outcomes))
    print(f"wrote {md_path}")
    print(f"wrote {html_path}")
    return 0


def cmd_demo(args) -> int:
    rc = cmd_validate(argparse.Namespace(snapshot=args.snapshot, json=False, min_pearson=0.0))
    print()
    cmd_attack(argparse.Namespace(snapshot=args.snapshot, attack="all", json=False))
    print()
    cmd_report(argparse.Namespace(snapshot=args.snapshot, out=args.out, no_attacks=False))
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yumabench",
                                description="Validate and stress-test a Bittensor subnet's incentive mechanism.")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="record a live subnet snapshot from the chain")
    f.add_argument("--netuid", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--url", default=None)
    f.add_argument("--quiet", action="store_true")
    f.set_defaults(func=cmd_fetch)

    v = sub.add_parser("validate", help="compare the engine's output with the chain's own numbers")
    v.add_argument("--snapshot", required=True)
    v.add_argument("--json", action="store_true")
    v.add_argument("--min-pearson", type=float, default=0.9)
    v.set_defaults(func=cmd_validate)

    a = sub.add_parser("attack", help="run adversarial scenarios against the snapshot")
    a.add_argument("--snapshot", required=True)
    a.add_argument("--attack", default="all", choices=["all"] + list(attacks_mod.ATTACKS))
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_attack)

    r = sub.add_parser("report", help="write a markdown and HTML report")
    r.add_argument("--snapshot", required=True)
    r.add_argument("--out", default="reports")
    r.add_argument("--no-attacks", action="store_true")
    r.set_defaults(func=cmd_report)

    d = sub.add_parser("demo", help="validate, attack and report in one go")
    d.add_argument("--snapshot", required=True)
    d.add_argument("--out", default="reports")
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
