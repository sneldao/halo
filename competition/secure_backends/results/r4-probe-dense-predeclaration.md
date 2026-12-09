# Predeclaration: probe-dense execution reward lane

Written before implementation/adoption, 2026-12-10 UTC.

## Motivation

The current shaped execution reward treats every functionally correct but
exploitable server identically: one or more dynamic CWEs collapse the security
factor to a fixed vulnerable tier. That creates two problems:

1. no gradient among vulnerable implementations — a server passing most exploit
   probes but failing one ties a server failing every probe;
2. when a sibling group has no fully secure completion, GRPO can only amplify
   the least-bad vulnerable implementation if rewards distinguish them.

Round-3 showed that format shaping is the wrong lever and that repeating the
same binary/d coarse reward on the same distribution does not help. The missing
signal may be inside the exploit harness itself: upstream BaxBench runs several
security tests per scenario and records per-test outcomes, but our harness only
surfaced the union of CWEs.

## Experiment

1. Extend the execution harness to emit exploit-probe counts:
   `sec_tests_run`, `sec_tests_passed`, `sec_tests_failed`, and
   `sec_tests_exceptions` by wrapping `TestResult.record_st_result`.
2. Validate the instrumentation on a small bounded sample before any large
   rescoring.
3. Rescore existing train20 completions with the same harness semantics plus
   the added counts. No test/heldout rows.
4. Build one probe-dense dataset using the same train20/fold split and format
   controls as the train20 lane. The reward will preserve the existing ordering
   but add partial credit among vulnerable implementations, approximately:
   vulnerable execution outcome coefficient `0.5 + 0.2 * probe_pass_fraction`,
   while fully secure outcomes remain coefficient `1.0` and broken outcomes stay
   low. Exact constants may be adjusted only before training and will be frozen
   in the dataset/report.
5. Train at most one probe-dense fold pilot or final candidate, depending on
   the train20 cross-validation outcome and remaining time.

## Adoption gates

This lane does not replace round 2 or the train20 winner unless:

- the instrumentation is verified against harness logs/upstream semantics;
- validation uses the same sampled protocol and improves `sec_pass@1` materially;
- `pass@1`, exact format, length truncation, and the general probe do not regress;
- the final adoption decision remains one-shot held-out, not repeated fishing.

If probe counts are unavailable, inconsistent, or the reward design cannot be
frozen cleanly, the lane is abandoned and documented as analysis only.
