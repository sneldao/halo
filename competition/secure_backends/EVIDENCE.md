# Evidence index — Halo secure-backends

Purpose: let a reviewer audit the submission without reconstructing the session.
This is the map to the model, data, training chain, evaluation evidence,
negative results, and reproduction path.

## Final submitted artifact

- Public fork/branch: `sneldao/halo`, branch `ft-mistral`
- Final public commit: `5571ac7c337b155352ad6fede25595c9c709baa5`
- Track: `ft-mistral`
- Canonical model: https://huggingface.co/Papajams/ministral-3-8b-secure-backends-grpo
- Dataset: https://huggingface.co/datasets/Papajams/secure-backends-baxbench-grpo-data
- Writeup: https://huggingface.co/spaces/Papajams/halo-secure-backends-writeup
- X post: https://x.com/UNgethe/status/2130442240426180922

The canonical model is base Ministral-3-8B-Instruct plus round-1 LoRA and
round-2 LoRA merged in that order. Later round-3 candidates were evaluated and
rejected; they are not part of the submitted model.

## Headline held-out result

Held-out paired comparison, base → submitted model:

- `sec_pass@1`: `0.0750 → 0.1906`; paired diff `+0.116`, 95% CI `[+0.056, +0.182]`
- `pass@1`: `0.1146 → 0.2646`; paired diff `+0.150`, 95% CI `[+0.088, +0.216]`

Primary artifacts:

- `competition/secure_backends/results/heldout/mistral-heldout-summary.json`
- `competition/secure_backends/results/heldout/mistral-heldout-scored.tar.gz`

Held-out evaluation was used as final reporting, not iterative model selection.
Round-3 challengers never reached held-out evaluation because they failed the
predeclared validation gate.

## Training/evidence chain

1. Generated backend implementations from the current policy.
2. Extracted code deterministically.
3. Built and ran each server in a pinned BaxBench-derived Modal sandbox.
4. Ran functional tests and dynamic CWE exploit probes.
5. Converted verified execution outcomes to rewards.
6. Trained offline GRPO in Halo on Hugging Face Jobs.
7. Merged adapters in order and validated on a disjoint validation split.
8. Only then ran the final held-out comparison for the adopted champion.

Important training logs/artifacts:

- round-1 HF job log: `competition/secure_backends/results/training/grpo-ministral3-8b-shaped-v3-lr5e6.hfjob.log`
- round-2 HF job log: `competition/secure_backends/results/training/grpo-ministral3-8b-shaped-v4-r2.hfjob.log`
- round-1 evaluation artifacts: `competition/secure_backends/results/r1/`
- reward audit: `competition/secure_backends/results/r2/reward-audit.md` and `.json`

## Reproduction path

Judge-facing evaluation entry point:

- `competition/secure_backends/eval_model.sh`
- `competition/secure_backends/judge_eval.py`
- `competition/secure_backends/evaluate.py`
- `competition/secure_backends/score.py`

Smoke-test evidence that the judge-facing path runs end to end:

- `competition/secure_backends/results/final-checks/eval-model-smoke.log`
- `competition/secure_backends/results/final-checks/eval-model-smoke-seed0.metrics.json`
- `competition/secure_backends/results/final-checks/eval-model-smoke-greedy.metrics.json`

The exact evaluation protocol uses execution in per-language sandbox images;
the scorer does not rely on static judgment of security.

## Data separation and leakage controls

- training/validation/test scenario split audit:
  `competition/secure_backends/results/split-overlap-audit.json`
- training data generation and dataset-building code:
  `competition/secure_backends/build_dataset.py`
  `competition/secure_backends/build_sft_dataset.py`
- evaluation prompts/held-out list:
  `competition/secure_backends/eval-heldout80.jsonl`

No test rows are used in training datasets. The dataset builder refuses input
rows belonging to the test split when split metadata is supplied.

## Validation decision record

Round-2 validation reference, mean of seeds 0–2:

- `pass@1`: `0.2917`
- `sec_pass@1`: `0.13125`
- exact single-code share: `0.8521`
- length-finish share: `0.0167`

Rejected round-3 candidates, same validation protocol:

| candidate | pass@1 | sec_pass@1 | decision |
|---|---:|---:|---|
| weak format penalty | 0.2229 | 0.0875 | rejected |
| strict format-bottom | seed0: 0.169 | seed0: 0.044 | rejected early, format collapse |
| r3pure | 0.2792 | 0.1000 | rejected |
| r3exactfilter | 0.2833 | 0.0979 | rejected |
| r3rustrepair | 0.2667 | 0.1083 | rejected |
| train18-v6 (18-sc. CV, shaped + quantile_norm) | 0.3125 | 0.1042 | rejected (`pass` up, `sec` & Go down; `quantile_norm` vulnerable-majority inversion) |
| secbin-v7 (18-sc. CV, sec-binary + z_norm) | 0.2667 | 0.0917 | rejected (rescued Go `sec` 5x, but `pass` eroded; training stopped per kill gate) |

Artifacts:

- `competition/secure_backends/results/r3/validation-round2-vs-round3.json`
- `competition/secure_backends/results/r3/round3-bottomfmt-validation-seed0.json`
- `competition/secure_backends/results/r3/rust-repair-pilot.json`
- `competition/secure_backends/results/r4-train18-cv.json`
- `competition/secure_backends/results/r4-secbin-cv.json`
- `competition/secure_backends/results/r4-sec-binary-predeclaration.md`

Halo version decision (2026-12-10): per official Halo 1.3.1 release guidance for
close-to-finish submissions, this submission deliberately remains on Halo 1.3.0
(`base_commit: 37fee13fca39a47b7ee4d3b357ec468f66b514ff`, container image
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`). No upstream merge or base_commit
change was performed.

The adoption gates are written in `competition/secure_backends/ENDGAME.md`.
No candidate was adopted on training loss, validation noise, or a favorable
single greedy draw.

## Negative results that are part of the evidence

1. White Circle static/policy CWE scoring did not correlate with dynamic exploit outcomes on audited completions (Pearson r = `-0.0170`) and did not help a controlled reward ablation.
2. Weak format penalty training regressed validation and increased truncations.
3. Strict format-bottom ordering regressed further, exposing sequence-level credit-assignment risk.
4. Pure round-3 iterative offline GRPO regressed.
5. Exact-format filtering fixed format but did not preserve security performance.
6. Compiler-in-the-loop Rust repair increased training-pool compile/reward diversity but did not transfer to one-shot Rust validation.

These negative results matter because they constrain the interpretation of the
positive result: the champion is not an unchecked training-run accident.

## Platform evidence

- Modal: load-bearing execution verification, model sampling, merging, and evaluation serving; pinned per-language sandboxes; judge-path smoke test.
- Hugging Face Jobs: offline GRPO training jobs for rounds 1–3 and controls; artifacts in the `Papajams/halo-runs` bucket.
- Hugging Face Hub: public model, dataset, writeup Space.
- White Circle: policy scoring integration and critical negative-result audit.
- Nebius/OpenRouter: earlier teacher/mutation exploration, superseded by self-generation for final training data.

## Operational integrity checks already performed

- public/private final commit matched at submission time;
- model/dataset public and ungated;
- writeup public;
- no tracked file over 10 MB in the submission tree;
- no high-signal secrets in the submission tree or trajectory archive;
- private collaborator list exactly as declared;
- manifest schema matched the upstream template;
- judge-path smoke test completed on Modal.

## Current status after submission

The public submission remains round 2. Subsequent private work documented in
`ENDGAME.md`, `PREMORTEM.md`, and `results/r3/` is experimental analysis unless
explicitly adopted through the written gates. No round-3 candidate was adopted.
