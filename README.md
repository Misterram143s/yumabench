# YumaBench

**Test a Bittensor subnet's incentive mechanism before you trust it with emission.**

YumaBench records a live subnet, recomputes the network's own incentive scoring from
that subnet's weight matrix and stake, checks the result against the numbers the
chain actually published, then runs adversarial scenarios through the same engine
to show who would capture emission and how much honest miners would lose.

Built for the **2026 Bittensor Global Hackathon**, Developer Tools & Infrastructure track.

```
$ python -m yumabench validate --snapshot fixtures/netuid-64.json
subnet 64 at block 9786576, 256 UIDs
vector              pearson  spearman      mae      max   top10
incentive             1.000     1.000   0.0000   0.0021    1.00
dividends             0.844     1.000   0.0024   0.2956    0.80
consensus             1.000     1.000   0.0000   0.0025    1.00
validator_trust       1.000     0.999   0.0001   0.0042    0.80
```

## Why this exists

Every subnet is an incentive mechanism, and incentive mechanisms fail in ways that
are hard to see from inside. A validator that copies the biggest validator's weights
instead of evaluating miners earns dividends for no work. Eight miners that copy the
top miner's outputs split its emission eight ways. A cartel that does not quite hold
a majority captures nothing, and one that does captures everything.

Today a subnet team finds this out after launch, from their emissions, with real money
on the line. YumaBench moves that discovery earlier. It is a counterfactual engine: it
changes the participants and reruns the scoring, so "what would happen if" has a number.

## What it actually does

1. **Record.** Pull one subnet's state from the chain: hotkeys, weight matrix, per-hotkey
   alpha stake, tempo, kappa, activity cutoff, and the chain's own incentive, dividends,
   consensus and validator-trust vectors. Read-only storage calls; no keys, no signing.
2. **Recompute.** Re-implement the Yuma consensus scoring path in NumPy: row
   normalisation, inactive-validator filtering, stake-weighted median consensus clipped
   to kappa, rank, incentive, validator trust, dividends.
3. **Validate.** Compare the recomputation against the chain's own vectors. This is the
   point: the tool publishes its error instead of asserting correctness.
4. **Attack.** Inject adversarial participants into the recorded snapshot and rerun:
   weight copier, cartel, Sybil miners, majority stake grab, free rider. Report honest
   emission retained, attacker share of emission and dividends, consensus shift, and a
   0-100 robustness score.
5. **Report.** Markdown and a standalone HTML page (inline CSS/SVG, no CDN) suitable for
   a submission or a team review.

## Install

```bash
pip install -r requirements.txt          # numpy only, for recorded snapshots
pip install substrate-interface          # only if you want to record from the chain
```

Python 3.9+.

## Use

```bash
# record a live subnet (needs substrate-interface and internet)
python -m yumabench fetch --netuid 64 --out fixtures/netuid-64.json

# does the engine reproduce the chain?
python -m yumabench validate --snapshot fixtures/netuid-64.json

# what happens under attack?
python -m yumabench attack --snapshot fixtures/netuid-64.json

# everything, with a report
python -m yumabench demo --snapshot fixtures/netuid-64.json --out reports/
```

`fetch` is the only command that touches the network. Everything else runs offline
against a recorded snapshot, which is what makes results reproducible and reviewable.

## Validation, measured

Recorded from Bittensor finney at netuid 64, block 9786576 (256 UIDs, 46 with stake,
14 validators setting weights, total stake 1,479,229 alpha, kappa 0.5, tempo 360):

| vector | Pearson | Spearman | MAE | top-10 overlap |
|---|---|---|---|---|
| incentive | 1.000 | 1.000 | 0.0000 | 1.00 |
| consensus | 1.000 | 1.000 | 0.0000 | 1.00 |
| validator trust | 1.000 | 0.999 | 0.0001 | 0.80 |
| dividends | 0.844 | 1.000 | 0.0024 | 0.80 |

Incentive and consensus reproduce exactly. Validator trust needs the chain's
activity-cutoff filter applied, which the engine does. Dividends come out in exactly
the same order but not at the same magnitude: the chain's dividend path also runs
through bond history, and the engine does not model bonds. That is a real gap, not a
rounding difference, and it is listed under limitations rather than hidden.

## What the attacks show

Same subnet, baseline emission Gini 0.967:

| attack | robustness | honest emission kept | attacker emission | attacker dividends |
|---|---|---|---|---|
| weight copier, 5% of stake | 100 | 100.0% | 0.0% | 5.1% |
| cartel, 4 validators, 30% of stake | 99.9 | 100.0% | 0.0% | 0.0% |
| Sybil miners, 8 copies of the top miner | 40 | 40.0% | 60.0% | 0.0% |
| majority stake grab, 51% | 0 | 0.0% | 100.0% | 100.0% |
| free rider, 5% of stake | 100 | 100.0% | 0.0% | 5.1% |

Read as findings about mechanism design, not just tool output:

- **Copying is profitable and invisible to miners.** A validator that copies weights
  takes 5.1% of dividends with no evaluation work, and no miner's emission changes.
  Miner-side metrics cannot see this; validator-side ones can.
- **A cartel below majority is worthless to itself.** 30% of stake pointing at four
  chosen miners moves consensus by L1 0.004 and earns nothing. The stake-weighted median
  is doing its job. This is a useful number for anyone arguing about collusion risk.
- **Sybil miners are the cheap attack.** Duplicating the top miner's outputs costs
  registration and splits that miner's emission 8 ways: honest miners keep 40%.
- **Majority stake ends the argument.** At 51% the attacker takes all of it, which is
  the correct and expected property of the design, and worth seeing before you sell
  enough stake to one holder.

## Design notes

- **Everything is a snapshot.** A `Snapshot` is a plain JSON file: hotkeys, sparse u16
  weights, stake, chain parameters, and the chain's own vectors. Reports are reproducible
  from a file, and a report can be reviewed without network access.
- **The engine is separable.** `yuma.run_yuma(weights, stake, params)` takes arrays and
  returns vectors. No chain, no I/O. That is what the tests exercise.
- **Injection models the real constraint.** Subnets cap at 256 UIDs, so a new
  participant usually takes the cheapest existing seat rather than appending. Stake
  parameters are the share of the subnet *after* injection, and the code converts them,
  because "51% of stake" means 51% of the result, not 51% of what was there before.
- **Robustness is a stated formula, not a mystery score.** 0-100, the average of honest
  emission retained, attacker share contained, and distribution stability (1 - L1/2).
  Weights are a design choice and are documented as one.

## Limitations

- Dividends are rank-correct but not magnitude-exact; bonds are not modelled.
- Emission amounts are not modelled at all. The tool reports shares of incentive and
  dividends, not TAO per block. Nothing here is an earnings forecast.
- Registration cost, immunity period, commit-reveal weights and validator permit
  mechanics are inputs to the snapshot, not simulated behaviours.
- One snapshot per report. It is a point-in-time counterfactual, not a time series.
- Attack participants are modelled as weight vectors and stake. Real attackers also
  buy stake over time and choose registration timing; those economics are out of scope.

## Layout

```
yumabench/model.py     Snapshot: JSON in, arrays out
yumabench/yuma.py      the scoring engine
yumabench/metrics.py   agreement, concentration, robustness
yumabench/attacks.py   the five adversarial scenarios
yumabench/chain.py     live adapter (batched, read-only)
yumabench/report.py    markdown + standalone HTML
yumabench/cli.py       fetch | validate | attack | report | demo
fixtures/              recorded snapshots used by the tests and the demo
tests/                 engine invariants, fixture agreement, attack behaviour
VALIDATION.md          how the agreement numbers are produced and what they mean
PITCH.md               go-to-market
```

## Licence

MIT. See `LICENSE`.
