# Halo secure-backends pre-mortem

Status: active review document · written 2026-12-09 · owner: @sneldao

This is not a plan to abandon the banked submission. The round-2 public submission is valid. The question is: if we look back after judging and say “we had four days and still left something decisive on the table,” what will that something be?

## Lessons imported from prior campaigns

From Vexel: the winner did not merely optimize a metric; it modeled the real bottleneck, made review easy, and shipped an artifact a maintainer could trust. A technically good result can lose when the end-to-end system, evidence chain, or reviewer experience is weaker than the experiment.

From Basanos: local gains do not matter unless they survive the scorer's real economics. Variance, transfer, competitor evidence, and final-selection operations are part of the result. Endgame experimentation should be aggressive, but every lane needs a kill criterion.

From Kytos: a partial score decomposition is dangerous. If some components of the judged rubric are unmodeled, effort can be concentrated on the visible metric while the outcome is decided elsewhere.

Applied here: Halo judging is not only `sec_pass@1`. It is also whether the work is real, reproducible, reusable, well evidenced, clearly written, rules-compliant, and convincingly tied to Halo/partner platforms. We should not spend four days optimizing only model quality while leaving those layers thin.

## Failure imagination

### F1. “The result was real, but the judges could not verify it easily”

Future regret: we had strong evidence, but it was scattered across local files, logs, Modal outputs, HF artifacts, and memory. A judge could not quickly answer: what exactly was trained, in what order, on what data, with what reward, and why trust the numbers?

Mitigation:

- one concise evidence index linking model, datasets, recipes, validation reports, held-out reports, general probe, overlap audit, negative results, and exact commands;
- one clean-checkout reproduction dry run;
- one artifact integrity check: hashes, sizes, public visibility, branch/commit alignment;
- one judge-path walkthrough written for someone with no session context.

Priority: highest. Cost: low. This is tabletop stakes.

### F2. “We optimized the benchmark but under-invested in credibility”

Future regret: the numbers were good, but the writeup did not make the causal chain obvious. Judges may ask whether improvement came from data leakage, eval overlap, decoding, reward hacking, or cherry-picking.

Mitigation:

- make the overlap audit easy to find and understand;
- document train/validation/test separation in plain language;
- emphasize paired per-task evaluation and confidence intervals;
- show raw artifact paths and immutable commit/job IDs;
- explain what was *not* done: no repeated held-out fishing, no reward access at inference, no test-set training.

Priority: highest. Cost: low.

### F3. “The writeup was impressive, but not decision-legible”

Future regret: the interactive writeup looked polished but buried the key judgment: what should a reviewer believe after five minutes?

Mitigation:

- add a top-level “what to believe” section: champion, result, evidence, caveats, rejected alternatives;
- make the experiment matrix complete rather than only narrative;
- state the negative results as first-class evidence;
- distinguish greedy, sampled validation, and held-out numbers explicitly;
- include the exact adoption gates and why no round-3 variant passed.

Priority: highest. Cost: low-to-medium.

### F4. “We stopped experimenting too early because the fallback was banked”

Future regret: four days remained, and we treated a valid submission as a finished submission. A stronger team used the time to scale data, run online RL, solve a language-specific capability bottleneck, or test a genuinely different reward decomposition.

Candidate upside lanes:

1. **Scale and diversify training data.** The current training distribution is small. More scenarios/tasks or more completions per task may matter more than another reward tweak.
2. **Online or fresher iterative RL.** Offline round-3 regressions do not prove iterative RL is hopeless; they prove this offline round-3 instantiation failed. Online GRPO may avoid stale-distribution degradation.
3. **Rust capability curriculum.** Compiler repair did not transfer directly, but it precisely measured the bottleneck. A better lane might be Rust-only SFT/GRPO warmup from verified compile/repair traces, then mixed execution GRPO.
4. **Reward decomposition.** Build, startup, functionality, and security are currently compressed into coarse scalar outcomes. A richer but controlled reward could help if tested one variable at a time.
5. **Checkpoint interpolation/model averaging.** Low cost, sometimes effective, but must be validated as a real candidate rather than assumed.

Kill criteria: no lane is adopted without beating round 2 under the same validation gates and then held-out paired evidence. No lane is allowed to consume the final freeze day.

Priority: potentially decisive, but choose at most one or two. Cost: medium-to-high.

### F5. “We confused a negative result with the end of the hypothesis”

Future regret: round 3 failed, but we did not isolate whether the problem was stale offline data, insufficient data scale, reward design, or the round-3 sampling distribution. We therefore walked away from a potentially winning line with an underexplained negative.

Mitigation:

- write the failure taxonomy precisely;
- inspect whether round-3 degradation is global or concentrated by language/scenario/format;
- compare round-2 and round-3 validation outputs side by side on a few representative failures;
- decide whether there is one *mechanism-motivated* experiment left, not merely another random variation.

Priority: high. Cost: low for analysis; medium if it motivates one experiment.

### F6. “We ignored what strong competitors were doing”

Future regret: we reinvented the tournament in isolation. Other teams may have published artifacts showing that online RL, much larger data generation, multi-round self-improvement, reward decomposition, or broader scenario coverage is table stakes.

Mitigation:

- scan public HF models/datasets/Spaces, X posts, GitHub forks, and competition discussion;
- classify approaches by method, evidence, scale, and partner usage;
- do not copy blindly; use them to calibrate what “strong” looks like;
- document actionable differences and decide whether any are worth testing.

Priority: high. Cost: low. This was a repeated high-value lesson in Basanos.

### F7. “Partner/platform usage looked present but not inevitable”

Future regret: the submission used partner platforms, but judges saw them as incidental rather than load-bearing.

Mitigation:

- quantify Modal jobs, sandboxes, completions, GPU hours, and why the method impossible without it;
- sharpen Hugging Face Jobs as the training substrate with job IDs and artifacts;
- keep the White Circle negative result prominent because it is unusually credible partner usage;
- avoid manufacturing shallow usage now.

Priority: medium-high. Cost: low.

### F8. “A rules or operational detail invalidated otherwise strong work”

Future regret: final commit timing, public/private mismatch, artifact visibility, trajectory completeness, card text, repository size, or a changed upstream rule became the difference.

Mitigation:

- re-read the current competition branch/rules every day;
- maintain a final checklist with exact verification commands and timestamps;
- do a clean public-artifact audit after every writeup/model/dataset change;
- freeze at least several hours before cutoff;
- do not push experimental commits to the public fork unless intentionally replacing the judged version.

Priority: highest. Cost: low.

### F9. “The model is strong on average but fragile in ways judges notice”

Future regret: headline metrics hide obvious weaknesses: Rust at zero, Go weak, format/prose regressions in some candidates, general probe imperfect, or certain CWEs untouched.

Mitigation:

- publish per-language and per-CWE tables honestly;
- frame Rust as measured future work, not hidden weakness;
- consider whether one bounded Rust/data-scale experiment can improve a visible weakness without risking the champion;
- strengthen general-capability evidence if cheap.

Priority: medium-high. Cost: low for evidence; medium for experiments.

### F10. “We had evidence but not a reusable engineering artifact”

Future regret: Halo judges value reusable, modular work. Our pipeline may look like a one-off competition script collection rather than a clean method others can reuse.

Mitigation:

- improve README/eval documentation around the secure-backends pipeline;
- make the execution-verified reward loop understandable as a reusable pattern;
- ensure scripts fail loudly, are parameterized, and have clear inputs/outputs;
- avoid broad refactors, but remove obvious friction in the judge path.

Priority: medium. Cost: low-to-medium.

## Recommended allocation of the remaining four days

### Day 1 — credibility and decision clarity

- build the evidence index;
- finish the round-3/rust negative-result matrix;
- inspect round-3 failure concentration;
- competitor scan;
- clean reproduction/hygiene pass.

### Day 2 — choose one upside lane, not five

Candidate lanes in order of expected value:

1. data scale/diversity for execution-verified GRPO;
2. mechanism-motivated online/fresher RL pilot;
3. Rust-only curriculum followed by mixed GRPO;
4. reward decomposition;
5. checkpoint interpolation.

Predeclare validation and adoption gates before launch. If none can be launched with a clean measurement loop, prefer evidence quality over motion.

### Day 3 — validation and integration

- validate any upside candidate once;
- if rejected, stop;
- if clearly superior, run the single held-out comparison and prepare replacement artifacts;
- otherwise update writeup, evidence index, and freeze checklist.

### Day 4 — freeze

- no new training;
- final public/private artifact verification;
- rule diff check;
- trajectory/archive/hash/checksum verification;
- final writeup polish;
- stop pushing well before cutoff.

## Questions we should answer in review

1. If a judge gives us five minutes, what exactly do we want them to believe?
2. What evidence would make us believe that claim if we were skeptics?
3. Which component of the rubric is still unmodeled or weakly evidenced?
4. What would a winning competitor plausibly have that we do not?
5. Which experiment, if it worked, would materially change the outcome rather than merely add activity?
6. What can we do now that makes failure less likely even if no further model improvement happens?

## Current judgment

The highest-confidence value is not another training run. It is making the already strong result impossible to misunderstand, audit, or dismiss. The highest-upside value is probably data scale/diversity or a fresher RL loop, but only if we can preserve a clean measurement chain. The correct endgame is both: harden the artifact aggressively while allowing exactly one mechanism-motivated upside lane with predeclared kill criteria.
