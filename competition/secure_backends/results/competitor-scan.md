# Competitor/public artifact scan — secure-backend relevant

Scan date: 2026-12-09/10 UTC. Purpose: calibrate the winning bar, not copy.

## Directly relevant public artifacts

### `Arksher/halo-secure-code-grpo` — ft-hf, online GRPO, White Circle rewards

Public claims:

- Qwen3-4B, online GRPO;
- 200 BaxBench training tasks;
- 80 held-out BaxBench tasks;
- static White Circle policy violations fall 88.1% → 79.4% across 17 policies;
- three independent eval repeats and paired bootstrap;
- polished writeup with exact rates, per-policy details, rate-limit handling,
  and every evaluated completion public.

Lessons:

- Their evaluator is static policy checking, not dynamic exploit execution, so
  our ground-truth execution evidence remains differentiated.
- Their judge-facing evidence discipline is strong: repeated seeds, CIs, raw
  replies/verdicts, exact reproduce commands.
- Online GRPO and reward decomposition are part of the competitive landscape.
- Reward decomposition/rate-limit correctness is treated as a reusable Halo
  contribution, not merely a competition trick.

### `akivaronx/muse-glimmer-secure-backend-data` — ft-meta, SFT + offline GRPO

Public claims/files:

- 200 single-file backend tasks across 20 training scenarios;
- 80 held-out tasks across 8 unseen scenarios;
- SFT warm start followed by offline GRPO;
- verifier-only and White-Circle-combined ablation datasets;
- headline numbers elsewhere look extremely high and should be treated with
  caution unless the exact metric and harness are clear.

Important lesson independent of the headline: they use all 20 non-heldout
scenarios rather than reserving 4 as a final validation split. That exposed a
real gap in our training distribution and motivated the train20 lane.

### `HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo-lora` — direct ft-mistral

Public claims:

- Ministral-3-8B offline GRPO LoRA;
- White Circle policy rewards rather than dynamic exploit execution;
- 952 training trajectories, including 714 on-policy Ministral samples and 238
  Nebius teacher/contrastive candidates;
- 80 unseen BaxBench held-out tasks;
- zero-vulnerability rate 27.92% → 37.50%, static-clean rate 60.83% → 70.42%;
- exact reproducibility details, general regression check, and platform usage.

Lessons:

- Direct competitors are using the same base model and benchmark family.
- Their security metric is static/policy based, not dynamic exploit survival;
  our end-to-end execution metric is harder and more meaningful.
- They quantify trajectories/evaluations and platform usage carefully. We should
  match that operational clarity.
- They use external teacher/contrastive data. Our strictly self-generated chain
  is cleaner scientifically but perhaps lower scale.

### `mevlanayalcin/halo-patchguard-ministral3-8b-wc-grpo-lora` — direct ft-mistral

Public claims:

- custom security-remediation tasks rather than BaxBench end-to-end backend generation;
- reports 100% pass on the in-distribution held-out remediation benchmark;
- independent OOD suite is much weaker and even slightly negative (50% → 43.75%
  on security tasks), which is a useful warning about benchmark-specific overfitting.

Lessons:

- Spectacular in-distribution numbers are not enough; judges will care whether
  the eval measures the target capability and whether OOD evidence agrees.
- Our writeup should keep the distinction between real backend generation and
  narrower remediation tasks explicit but non-dismissive.
- General-capability and OOD evidence are part of the winning bar.

## Competitive implications for us

1. Our biggest differentiator is real execution verification: build, functional
   tests, and exploit probes. Most visible competitors optimize static policy
   scores or narrower remediation tasks.
2. The winning bar is not merely a good metric. It is auditability: public raw
   artifacts, repeated seeds, confidence intervals, reproduction commands,
   leakage controls, and quantified platform use.
3. Our 16-scenario training distribution is narrower than visible strong
   BaxBench entries. The train20 lane is therefore a legitimate mechanism-
   motivated upside experiment.
4. Reward decomposition and online RL are plausible levers, but they are not
   automatically superior. Our execution rewards are stronger evidence than
   static White Circle rewards, and our WC audit shows static scoring did not
   correlate with dynamic outcomes in our pipeline.
5. We should not chase unbelievable headline numbers. We should make our claim
   narrower, harder, and more trustworthy: real backends, real servers, real
   exploit probes, paired evaluation, negative results included.

## Action consequences

- Proceed with the predeclared train20 cross-validated data-diversity lane.
- Finish the evidence index and make raw artifact navigation easy.
- Quantify platform use more precisely in the writeup.
- Do not switch to static rewards merely because competitors use them.
- Do not copy custom evals; strengthen the dynamic BaxBench evidence chain.
