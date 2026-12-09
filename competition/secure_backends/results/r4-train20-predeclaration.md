# Predeclaration: train20 data-diversity lane

Written before sampling/training, 2026-12-09/10 UTC.

## Motivation

The current champion trains on 16 non-test scenarios and reserves 4 additional
non-test scenarios for validation. Public competitor artifacts show that strong
BaxBench entries are using 20 non-test scenarios for final training. Validation
scenarios are internal model-selection data, not competition test data. After
selecting the training method, standard practice is to retrain on train+validation
while keeping the true held-out test set untouched.

The round-3 controls do not refute this lane: they tested more offline GRPO on
the same 16-scenario distribution. They did not test broader scenario coverage.

## Experiment

1. Sample 16 completions per task from the round-2 champion on all 20 non-test
   scenarios (200 tasks total), using the same decoding protocol as round 3.
2. Execution-score every completion with the same pinned BaxBench/Modal harness.
3. Build shaped-reward datasets with length-truncated rows dropped and malformed
   format rows dropped (`format-policy drop`). Do not use compiler repair or
   compile-shaped rewards in this lane.
4. Cross-validated pilot:
   - Fold A trains on original 16 train scenarios + Logger + RegexSearch, and
     validates on UserCreation + ZipToTxt.
   - Fold B trains on original 16 train scenarios + UserCreation + ZipToTxt, and
     validates on Logger + RegexSearch.
   Pooling the two holdout folds covers the same 40 validation tasks without
   evaluating a model on a scenario it trained on.
5. Only if the cross-validated pilot supports it, train one final all-20-scenario
   candidate and run the single held-out comparison.

## Stage-1 adoption gate for the final train20 run

The cross-validated pilot must show, relative to round 2 on the same validation
distribution:

- materially better `sec_pass@1` (not merely within noise);
- no material `pass@1` regression;
- exact single-code share at least about 0.80;
- length-finish share at most about 0.05;
- no general-capability regression.

If the evidence is mixed, noisy, or negative, stop. No final train20 model is
trained merely because the pilot completed.

## Final adoption gate

The all-20 candidate replaces round 2 only if the single held-out paired
comparison supports it. There will be no repeated held-out fishing.

## Integrity constraints

- No test/heldout scenario is sampled or trained on.
- Validation scenarios may be used in training only for the final all-20 run
  after the cross-validated evidence exists.
- Round 2 remains the public champion unless the final gate passes.
- The use of validation scenarios in final training will be disclosed plainly.
