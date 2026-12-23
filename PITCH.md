# YumaBench: go-to-market

## The problem, stated as a buyer would state it

A Bittensor subnet owner puts real emission behind an incentive mechanism. If the
mechanism is gameable, they find out after launch: emission flows to weight copiers,
to Sybil miners duplicating someone else's outputs, or to whoever accumulated enough
stake to steer consensus. By then the subnet has paid for the lesson in TAO, and the
miners they wanted have left.

Today the only way to test a mechanism is to launch one. The tools that exist read a
subnet's current state; none of them answer "what would this mechanism do if the
participants changed?" That is a counterfactual question, and it needs an engine that
can rerun the scoring, not a dashboard that displays it.

## Who pays

1. **Subnet teams before launch.** The first customer. Bitstarter's incubation pipeline
   alone puts a steady stream of teams in front of this decision, and the hackathon's
   own structure (subnet track winners get Bitstarter fast-track) shows where they are.
2. **Live subnet owners.** Ongoing: a robustness report per subnet per parameter change,
   plus alerts when the measured robustness score moves. This is the recurring revenue.
3. **Delegators and validators.** They choose where to stake and whose weights to
   follow. A comparable robustness score across subnets is the product they do not have.
4. **Funds and analysts.** Due diligence on subnets before allocating. Fewer, larger,
   higher-margin reports.

## Product ladder

- **Free, open source (MIT).** The CLI, the engine, the attack library, the report
  format. This is distribution: it makes the metric a shared language, and every report
  a subnet team shares carries the tool's name.
- **Hosted reports (paid).** Run against any netuid on a schedule, keep history, compare
  mechanisms, export. Priced per subnet per month. The free tool proves the number; the
  paid product remembers it and watches it.
- **Mechanism design review (paid, services).** Parameter sweeps (kappa, tempo,
  immunity period, registration cost) against the recorded participant set, written up
  for the team. High margin, low volume, and it is how the hosted product learns what
  customers actually ask.
- **Public robustness index (free, marketing).** A periodic published ranking of
  subnets by measured robustness. Cheap to produce from the engine, useful to the
  ecosystem, and it is the top of the funnel for everything above.

## Distribution

- Bittensor Discord and the subnet owner channels: the free tool and the index.
- Bitstarter and other incubators: the pre-launch check becomes part of their process.
- OpenTensor foundation grants: tooling for the ecosystem is what they fund.
- The reports themselves: a standalone HTML file a team can attach to an investor deck
  or a forum post, with the method and the error bars in it.

## Why this wins on the judging criteria

- **Incentive mechanism design (30%)** is the whole product. The five attacks are
  mechanism-design failures, measured, not described.
- **Technical execution (25%)** is checkable: the engine reproduces the chain's own
  incentive and consensus vectors exactly, and the repo ships the fixture and the tests
  that prove it.
- **Suitability for Bittensor (10%)**: the tool only makes sense on a network with
  stake-weighted consensus and permissionless registration.
- **Go-to-market (10%)**: named first customers, a product ladder, and a distribution
  channel that is free at the top.

## Honest position

No customers, no revenue, one subnet validated. What exists is a working engine that
measures itself against the chain, five attack scenarios that produce actionable
numbers, and a report format a subnet team could read today. The roadmap to a business
is the ladder above; the roadmap to a better tool is bonds, time-series monitoring and
parameter sweeps.
