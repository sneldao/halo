# Halo secure-backends endgame experiment plan

Status: active · Written 2026-12-09 · Owner: @sneldao

The round-2 submission is already banked publicly at commit
`5571ac7c337b155352ad6fede25595c9c709baa5` on `sneldao/halo/tree/ft-mistral`.
That fallback stays valid while experiments run. A challenger replaces it only
through the gates below, never because a training run completed or a validation
number moved within noise.

## Strategic rule

Use the remaining calendar aggressively, but do not confuse motion with
search breadth. Run parallel lanes, isolate variables, predeclare kill/adoption
criteria, and stop failed lines. The current submission is insurance, not a
reason to stop experimenting.

## Lane A — finish the round-3 factorial

Round 3 changed fresh on-policy data and format shaping at the same time, so
the existing negative results are confounded. Train two controlled variants
from the same already sampled and execution-scored round-3 rollouts:

1. `r3pure`: shaped execution rewards, length-truncated dropped, no format
   intervention.
2. `r3exactfilter`: shaped execution rewards, length-truncated dropped, and
   malformed/nonexact completions removed from the dataset rather than
   penalized through sequence-level rewards.

Already measured and rejected:

- weak format penalty: validation regression;
- strict format-bottom ordering: larger validation regression.

The missing control is whether fresh round-3 iterative GRPO helps when format
is left alone or handled by data filtering.

## Lane B — conditional round 4

If and only if a Lane A candidate passes the adoption gate, sample round 4
from that improved policy, execution-score the rollouts, train one round-4
candidate, and validate it once. If no Lane A candidate passes, the iterative
GRPO line stops.

## Lane C — Rust/compiler-in-the-loop pilot

Rust is near zero because the policy rarely emits compilable Rust servers.
GRPO cannot amplify successes that almost never occur. Pilot a bounded
compiler-in-the-loop self-repair path:

1. sample Rust training completions from the round-2 champion;
2. compile/scoring harness records the first build failure;
3. ask the same policy to repair the file given the compiler error;
4. execution-score repaired outputs;
5. train only if repaired yield is strong enough to create a meaningful
   positive pool.

If this lane is adopted, the writeup must disclose that repair outputs were
conditioned on compiler feedback and are not strictly one-shot on-policy
samples. Kill the lane if the repair pipeline does not produce convincing
yield within one day.

## Lane D — evidence and competitor analysis

While GPU jobs run:

- mine per-language/per-CWE/failure-class tables from existing scored data;
- inspect dominant Rust, truncation, prose, and build failures;
- scan public competitor artifacts more thoroughly;
- monitor upstream Halo rule/branch changes daily;
- keep all new method work private-first.

## Lane E — judge artifact and writeup

The existing writeup is live and the public submission is valid. Update the
writeup only when new experimental evidence exists. The final version should
show the full experiment matrix, including rejected candidates, rather than
only the champion.

## Validation adoption gate

Round-2 validation reference (mean of seeds 0-2):

- `pass@1`: 0.2917
- `sec_pass@1`: 0.13125
- exact single-code share: 0.8521
- length-finish share: 0.0167

A challenger may proceed to held-out evaluation only if validation shows all
of the following:

- `sec_pass@1` improves meaningfully over round 2, preferably with a paired
  per-task bootstrap interval excluding zero;
- `pass@1` does not regress materially;
- exact single-code share does not collapse (target: at least about 0.80);
- length-finish share stays controlled (target: at most about 0.05);
- no general-capability regression on the deterministic probe.

A challenger replaces the canonical model only if the one-shot held-out
paired comparison also supports adoption. Validation is a gate, not the final
result.

## Timeline

- Day 0: write plan; build the two Lane A datasets; launch training; start
  Rust/failure analysis.
- Day 1: merge/validate Lane A candidates; decide whether Lane B exists;
  measure whether Rust repair produces usable yield.
- Day 2: conditional round-4 sampling/scoring/training or one bounded Rust
  training variant; no more than one active training hypothesis per lane.
- Day 3: final validation and, only for a clear winner, one-shot held-out
  comparison; prepare replacement artifacts if justified.
- Day 4: freeze. No new experiments. Final public/private synchronization,
  artifact verification, and cutoff margin.

## Hard stops

- No adoption from training loss.
- No adoption from validation alone.
- No repeated held-out evaluation to fish for a lucky draw.
- No uncontrolled mixture of reward shaping, filtering, and fresh data in a
  single interpretation.
- No final swap without a clean validation chain and a held-out paired win.
- No pushes after the cutoff, on GitHub or HuggingFace.
