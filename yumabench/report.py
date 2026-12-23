"""Reports: a markdown summary and a standalone HTML page.

The HTML has no external assets -- inline CSS and inline SVG -- so a report can
be attached to a submission, opened from a repo, or dropped in a chat and still
render.
"""
from __future__ import annotations

import html
from typing import Dict, List, Optional

import numpy as np

from .attacks import AttackOutcome
from .metrics import concentration
from .model import Snapshot
from .yuma import YumaResult


def validation_table(snapshot: Snapshot, agreement: Dict[str, Dict[str, float]]) -> List[Dict[str, object]]:
    rows = []
    for name, m in agreement.items():
        rows.append({
            "vector": name,
            "pearson": m.get("pearson", float("nan")),
            "spearman": m.get("spearman", float("nan")),
            "mae": m.get("mae", float("nan")),
            "max_abs": m.get("max_abs", float("nan")),
            "top10": m.get("top10_overlap", float("nan")),
        })
    return rows


def _fmt(x: float, places: int = 3) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return "n/a"
    return f"{x:.{places}f}"


def summary(snapshot: Snapshot, result: YumaResult, agreement: Dict[str, Dict[str, float]],
            outcomes: Optional[List[AttackOutcome]] = None) -> Dict[str, object]:
    conc = concentration(result.incentive)
    validators = int((np.asarray(snapshot.stake) > 0).sum())
    raw = np.asarray(snapshot.weight_matrix())
    active = int((raw.sum(axis=1) > 0).sum())
    return {
        "netuid": snapshot.netuid,
        "block": snapshot.block,
        "uids": snapshot.n,
        "validators_with_stake": validators,
        "validators_setting_weights": active,
        "total_stake": float(np.asarray(snapshot.stake).sum()),
        "kappa": snapshot.kappa,
        "tempo": snapshot.tempo,
        "gini": conc["gini"],
        "top5_share": conc["top5_share"],
        "top10_share": conc["top10_share"],
        "effective_holders": conc["effective_holders"],
        "agreement": agreement,
        "attacks": [o.to_dict() for o in (outcomes or [])],
    }


# --------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------
def render_markdown(snapshot: Snapshot, result: YumaResult,
                    agreement: Dict[str, Dict[str, float]],
                    outcomes: Optional[List[AttackOutcome]] = None) -> str:
    s = summary(snapshot, result, agreement, outcomes)
    out: List[str] = []
    out.append(f"# YumaBench report: subnet {s['netuid']}\n")
    out.append(f"Recorded at block {s['block']}, {s['uids']} UIDs, tempo {s['tempo']}, "
               f"kappa {_fmt(s['kappa'] or 0, 4)}.\n")
    out.append("## Subnet shape\n")
    out.append("| metric | value |\n|---|---|")
    out.append(f"| validators with stake | {s['validators_with_stake']} |")
    out.append(f"| validators that set weights | {s['validators_setting_weights']} |")
    out.append(f"| total alpha stake | {s['total_stake']:,.0f} |")
    out.append(f"| emission Gini | {_fmt(s['gini'])} |")
    out.append(f"| top-5 miners' share | {_fmt(s['top5_share'])} |")
    out.append(f"| effective number of miners sharing emission | {_fmt(s['effective_holders'], 1)} |\n")

    out.append("## Does the engine reproduce the chain?\n")
    out.append("| vector | Pearson | Spearman | MAE | max abs | top-10 overlap |\n|---|---|---|---|---|---|")
    for name, m in agreement.items():
        out.append(f"| {name} | {_fmt(m.get('pearson', float('nan')))} | {_fmt(m.get('spearman', float('nan')))} | "
                   f"{_fmt(m.get('mae', float('nan')), 4)} | {_fmt(m.get('max_abs', float('nan')), 4)} | "
                   f"{_fmt(m.get('top10_overlap', float('nan')), 2)} |")
    out.append("")

    if outcomes:
        out.append("## What happens under attack\n")
        out.append("| attack | robustness | honest retention | attacker emission | attacker dividends | consensus L1 |\n|---|---|---|---|---|---|")
        for o in outcomes:
            m = o.metrics
            out.append(f"| {o.name} | {_fmt(m.get('score', 0), 1)} | {_fmt(m.get('honest_retention', 0))} | "
                       f"{_fmt(m.get('attacker_incentive_after', 0))} | {_fmt(m.get('attacker_dividend_after', 0))} | "
                       f"{_fmt(m.get('consensus_l1_shift', 0), 4)} |")
        out.append("")
        for o in outcomes:
            out.append(f"### {o.name}\n")
            out.append(f"{o.description}.\n")
            if o.notes:
                for note in o.notes:
                    out.append(f"- {note}")
                out.append("")
            m = o.metrics
            out.append(f"- honest miners keep {_fmt(m.get('honest_retention', 0) * 100, 1)}% of their emission")
            out.append(f"- the attacker ends up with {_fmt(m.get('attacker_incentive_after', 0) * 100, 1)}% of miner emission "
                       f"and {_fmt(m.get('attacker_dividend_after', 0) * 100, 1)}% of validator dividends")
            out.append(f"- emission concentration moves from Gini {_fmt(m.get('baseline_gini', 0))} to {_fmt(m.get('attacked_gini', 0))}\n")
    out.append("---\n")
    out.append("Robustness is 0-100 (100 = nothing moved). It averages three measured parts: honest emission retained, "
               "attacker share contained, and distribution stability. Those weights are a stated design choice, "
               "not a physical constant.\n")
    return "\n".join(out)


# --------------------------------------------------------------------------
# html
# --------------------------------------------------------------------------
def _bar_svg(values: np.ndarray, labels: Optional[List[str]] = None, width: int = 720, height: int = 160,
             colour: str = "#4ade80") -> str:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return ""
    top = max(v.max(), 1e-9)
    n = v.size
    gap = 2 if n <= 40 else 0
    bw = max(1.0, (width - 40) / n - gap)
    bars = []
    for i, val in enumerate(v):
        h = 0 if top <= 0 else (val / top) * (height - 30)
        x = 20 + i * (bw + gap)
        y = height - 20 - h
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{colour}" rx="1"/>')
    return (f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">'
            f'<line x1="20" y1="{height-20}" x2="{width-20}" y2="{height-20}" stroke="#334155"/>'
            + "".join(bars) + "</svg>")


def render_html(snapshot: Snapshot, result: YumaResult,
                agreement: Dict[str, Dict[str, float]],
                outcomes: Optional[List[AttackOutcome]] = None) -> str:
    s = summary(snapshot, result, agreement, outcomes)
    esc = html.escape
    inc = np.asarray(result.incentive, dtype=float)

    rows_val = "".join(
        f"<tr><td>{esc(name)}</td><td>{_fmt(m.get('pearson', float('nan')))}</td>"
        f"<td>{_fmt(m.get('spearman', float('nan')))}</td><td>{_fmt(m.get('mae', float('nan')), 4)}</td>"
        f"<td>{_fmt(m.get('top10_overlap', float('nan')), 2)}</td></tr>"
        for name, m in agreement.items())

    attack_rows = ""
    attack_cards = ""
    if outcomes:
        for o in outcomes:
            m = o.metrics
            attack_rows += (f"<tr><td>{esc(o.name)}</td><td>{_fmt(m.get('score', 0), 1)}</td>"
                            f"<td>{_fmt(m.get('honest_retention', 0) * 100, 1)}%</td>"
                            f"<td>{_fmt(m.get('attacker_incentive_after', 0) * 100, 1)}%</td>"
                            f"<td>{_fmt(m.get('attacker_dividend_after', 0) * 100, 1)}%</td>"
                            f"<td>{_fmt(m.get('consensus_l1_shift', 0), 4)}</td></tr>")
            notes = "".join(f"<li>{esc(n)}</li>" for n in o.notes)
            attack_cards += f"""
      <article class="card">
        <h3>{esc(o.name)} <span class="pill">{_fmt(m.get('score', 0), 0)}</span></h3>
        <p>{esc(o.description)}.</p>
        <ul>{notes}
          <li>honest miners keep {_fmt(m.get('honest_retention', 0) * 100, 1)}% of emission</li>
          <li>attacker takes {_fmt(m.get('attacker_incentive_after', 0) * 100, 1)}% of miner emission,
              {_fmt(m.get('attacker_dividend_after', 0) * 100, 1)}% of validator dividends</li>
          <li>Gini {_fmt(m.get('baseline_gini', 0))} to {_fmt(m.get('attacked_gini', 0))}</li>
        </ul>
      </article>"""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YumaBench - subnet {s['netuid']}</title>
<style>
 :root {{ color-scheme: dark; }}
 * {{ box-sizing: border-box; }}
 body {{ margin:0; padding:32px; background:#0b1220; color:#e2e8f0;
        font:15px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
 h1 {{ font-size:26px; margin:0 0 4px; letter-spacing:-.02em; }}
 h2 {{ font-size:16px; text-transform:uppercase; letter-spacing:.08em; color:#93c5fd;
       margin:34px 0 12px; font-weight:600; }}
 h3 {{ font-size:15px; margin:0 0 8px; }}
 .sub {{ color:#94a3b8; margin:0 0 8px; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; }}
 .stat {{ background:#111c30; border:1px solid #1e293b; border-radius:10px; padding:14px 16px; }}
 .stat .k {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:.06em; }}
 .stat .v {{ font-size:22px; font-weight:600; margin-top:4px; font-variant-numeric:tabular-nums; }}
 table {{ width:100%; border-collapse:collapse; background:#111c30; border-radius:10px; overflow:hidden; }}
 th,td {{ text-align:left; padding:9px 12px; border-bottom:1px solid #1e293b;
          font-variant-numeric:tabular-nums; font-size:14px; }}
 th {{ color:#94a3b8; font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.06em; }}
 tr:last-child td {{ border-bottom:none; }}
 .chart {{ width:100%; height:auto; background:#111c30; border:1px solid #1e293b; border-radius:10px; }}
 .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; }}
 .card {{ background:#111c30; border:1px solid #1e293b; border-radius:10px; padding:16px; }}
 .card ul {{ margin:8px 0 0; padding-left:18px; color:#cbd5e1; }}
 .pill {{ float:right; background:#1e3a8a; color:#dbeafe; border-radius:999px;
          padding:2px 10px; font-size:12px; font-weight:600; }}
 footer {{ margin-top:36px; color:#64748b; font-size:13px; }}
 code {{ background:#0f172a; padding:1px 5px; border-radius:4px; }}
</style></head>
<body>
 <h1>YumaBench report</h1>
 <p class="sub">Subnet {s['netuid']} &middot; block {s['block']} &middot; {s['uids']} UIDs &middot;
    tempo {s['tempo']} &middot; kappa {_fmt(s['kappa'] or 0, 4)}</p>

 <div class="grid">
   <div class="stat"><div class="k">Validators with stake</div><div class="v">{s['validators_with_stake']}</div></div>
   <div class="stat"><div class="k">Set weights</div><div class="v">{s['validators_setting_weights']}</div></div>
   <div class="stat"><div class="k">Total alpha stake</div><div class="v">{s['total_stake']:,.0f}</div></div>
   <div class="stat"><div class="k">Emission Gini</div><div class="v">{_fmt(s['gini'])}</div></div>
   <div class="stat"><div class="k">Top-5 share</div><div class="v">{_fmt(s['top5_share'] * 100, 1)}%</div></div>
   <div class="stat"><div class="k">Effective miners</div><div class="v">{_fmt(s['effective_holders'], 1)}</div></div>
 </div>

 <h2>Incentive by UID</h2>
 {_bar_svg(inc)}

 <h2>Engine vs chain</h2>
 <table><thead><tr><th>vector</th><th>Pearson</th><th>Spearman</th><th>MAE</th><th>top-10 overlap</th></tr></thead>
 <tbody>{rows_val}</tbody></table>

 <h2>Under attack</h2>
 <table><thead><tr><th>attack</th><th>robustness</th><th>honest retention</th><th>attacker emission</th>
 <th>attacker dividends</th><th>consensus L1</th></tr></thead><tbody>{attack_rows}</tbody></table>
 <div class="cards" style="margin-top:14px">{attack_cards}</div>

 <footer>Robustness 0-100 (100 = nothing moved), the average of honest retention, attacker containment and
 distribution stability. Weights are a stated design choice. Generated by <code>yumabench</code>.</footer>
</body></html>
"""
