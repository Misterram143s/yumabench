# Validation: how the agreement numbers are produced

The claim YumaBench makes is narrow and checkable: given a subnet's weight matrix and
stake, it recomputes the same consensus, incentive and validator-trust vectors the chain
published for that block. This document says exactly how that is measured, so a reviewer
can repeat it or attack it.

## Procedure

1. `python -m yumabench fetch --netuid 64 --out fixtures/netuid-64.json`
   reads, in one pass at a single block:
   - `SubtensorModule.Keys(netuid, uid)` for every UID
   - `SubtensorModule.Weights(netuid, uid)` for every UID (sparse u16 pairs)
   - `SubtensorModule.TotalHotkeyAlpha(hotkey, netuid)` for every hotkey
   - `SubnetworkN`, `Tempo`, `Kappa`, `ActivityCutoff`, `MinAllowedWeights`
   - the chain's own `Incentive`, `Dividends`, `Consensus`, `ValidatorTrust`,
     `Emission`, `ValidatorPermit`, `LastUpdate` vectors for the subnet

   All of it is storage reads. Nothing is signed, nothing is written.

2. `python -m yumabench validate --snapshot fixtures/netuid-64.json`
   runs the engine on the recorded inputs and compares each output vector with the
   chain's, after scaling both to [0, 1] from the chain's u16 encoding.

3. Metrics: Pearson correlation, Spearman rank correlation, mean absolute error, maximum
   absolute error, and top-10 set overlap. Spearman and top-10 overlap matter more than
   Pearson for this use, because what a subnet team cares about is who ranks where, not
   whether two numbers agree to four decimals.

## Result at netuid 64, block 9786576

256 UIDs, 46 with stake, 14 validators setting weights, total stake 1,479,229 alpha,
kappa 0.5, tempo 360, activity cutoff 5000.

| vector | Pearson | Spearman | MAE | max abs | top-10 overlap |
|---|---|---|---|---|---|
| incentive | 1.000 | 1.000 | 0.0000 | 0.0021 | 1.00 |
| consensus | 1.000 | 1.000 | 0.0000 | 0.0025 | 1.00 |
| validator trust | 1.000 | 0.999 | 0.0001 | 0.0042 | 0.80 |
| dividends | 0.844 | 1.000 | 0.0024 | 0.2956 | 0.80 |

## What the numbers mean, and what they do not

**Incentive and consensus reproduce.** The remaining error is at the level of u16
rounding on a handful of UIDs.

**Validator trust needs the chain's own filters.** Applying the activity cutoff (a
validator that has not set weights within `ActivityCutoff` blocks is ignored) is what
takes trust from 0.969 to 1.000. That filter is part of the mechanism, not a fudge:
it is why an abandoned validator stops counting.

**Dividends rank correctly and miss on magnitude.** Spearman 1.000 with Pearson 0.844
means the order of validators by dividend is exactly right while the values are not.
The cause is known and stated in the README: the chain's dividend path also runs
through bond history (a moving average of how well each validator tracked consensus
over time), and this engine scores dividends from the current weight matrix only.
Modelling bonds needs a time series of weight submissions, which a single snapshot
does not contain. Until that is added, treat dividend magnitudes as indicative and
dividend rankings as reliable.

**This is one subnet.** The agreement table is produced by running the command, not by
selecting a subnet that happened to work. More recorded subnets, and the spread across
them, belong in this file as they are added.

## Reproducing

```bash
pip install -r requirements.txt
python -m yumabench validate --snapshot fixtures/netuid-64.json
python -m unittest discover -s tests
```

The fixture is committed, so the validation and the tests run with no network access.
