# Evidence index — Halo secure-backends (ft-gemma)

Purpose: let a reviewer audit the submission without reconstructing the session.
This is the map to the model, data, training chain, evaluation evidence,
negative results, and reproduction path.

## Final submitted artifact

- Public fork/branch: `sneldao/halo`, branch `ft-gemma`
- Track: `ft-gemma`
- Canonical model: https://huggingface.co/Papajams/gemma4-26b-a4b-secure-backends-grpo
- Dataset: https://huggingface.co/datasets/Papajams/gemma4-26b-a4b-secure-backends-grpo-data
- Writeup: https://huggingface.co/spaces/Papajams/halo-gemma-secure-backends-writeup
- Base model: `google/gemma-4-26B-A4B-it`; Halo `1.3.1` (`hopper-1.3.1` image), `base_commit f46dfdbb0bd1217101ed308fd449485d0602d01e`

The canonical model is `google/gemma-4-26B-A4B-it` plus two rounds of native
grouped expert LoRA (`r=64, alpha=128`; attention `q/k/v/o` + all 128 experts'
`gate_up_proj`/`down_proj` across 30 layers), streaming-merged after each round:

1. **R1** `sec_binary + z_norm`, `lr=1.5e-5`, `kl_beta=0.01` — HF Job `6b1c39ca83f78225c49d7256` (M1b dual-arm) → `Papajams/gemma4-26b-a4b-secure-backends-r1-secbin-lr15`
2. **R2 (champion)** `sec_binary + z_norm`, `lr=6e-5`, `kl_beta=0.002` on R1-policy rollouts at `T=1.0/top_p=0.95` — HF Job `6b1caa3883f78225c49f87c2` → `Papajams/gemma4-26b-a4b-secure-backends-r2-secbin-lr6e5`

Each round was adopted by a predeclared val40 gate before the next ran.
The rejected arms (`probedense-lr15` — security regression; `r2-secbin-lr3e5`
— dominated) never saw the held-out split.

## Headline held-out result

Single paired comparison, base → submitted model (`eval-heldout80.jsonl`,
3 seeds × n=4 at `T=0.6/top_p=0.95` + greedy; 2,080 Modal sandbox executions):

- `sec_pass@1` 3-seed mean: **0.5531 → 0.6375** — pooled paired per-task
  bootstrap **+0.0844, 95% CI [+0.0271, +0.1437]**
  (`results/heldout80-pooled-bootstrap.json`, 10,000 resamples, seed 42);
  per-seed diffs +0.0750 [+0.0094,+0.1437], +0.1062 [+0.0344,+0.1781],
  +0.0719 [+0.0125,+0.1344] — significant on every seed.
- `pass@1` 3-seed mean: **0.6802 → 0.7083** — +0.0281 [−0.0240, +0.0823]
  (function preserved; per-seed CIs span zero).
- Greedy: `sec_pass@1` 0.575 → 0.625; `pass@1` 0.7375 → 0.7375.
- Machine-readable: `results/heldout80-summary.json` (sha256
  `582ebe78a016a2c6477484bb961ab057610db73a41577da5f42eaaa6196c9931`).

## Validation chain (val40, predeclared gates)

3-seed means, `pass@1 / sec_pass@1`:

| model | pass@1 | sec_pass@1 | greedy pass/sec |
|---|---:|---:|---:|
| base | 0.6646 | 0.2167 | 0.650 / 0.175 |
| R1 secbin-lr15 | 0.6917 | 0.2354 | 0.700 / 0.200 |
| R1 probedense-lr15 (rejected) | — | regressed on every seed | — |
| R2 secbin-lr3e5 (rejected) | 0.6708 | 0.2437 | 0.720 / 0.300 |
| **R2 secbin-lr6e5 (champion)** | **0.7021** | **0.2938** | **0.675 / 0.300** |

Artifacts: `results/m1b-val40-summary.json` (R1 arms),
`results/r1-val40-summary.json`, `results/r2-val40-summary.json` (sha256
`633990cf09f9a829c55d3138b0f5dff09656963779e707eacf101ff2b9bcc0a9`).

## Reward/advantage audit (why sec_binary + z_norm)

`results/r1-advantage-audit.json`: on train16 base-policy rollouts,
`probe_dense + quantile_norm` assigned positive advantage to **70.2%** of
vulnerable full-pass completions (vulnerable completions outnumber secure ones
in-group, so the quantile baseline inverts); `sec_binary + z_norm` leaked
**0%** onto vulnerable completions at the cost of fewer usable groups
(52/160 vs 107/160). R2's `T=1.0` on-policy exploration recovered group
diversity (63 groups / 1,482 completions) without any vulnerable-positive
advantage — the dense reward was never needed.

## Training data

- `train16` = 160 tasks / 16 scenarios, disjoint from validation (4 scenarios)
  and held-out (8 scenarios); `splits.json` seed 1.
- R1 dataset: base-policy rollouts at `T=0.6` — 52 mixed-security groups /
  825 completions kept (`sec_binary`, `--length-policy drop`).
- R2 dataset: R1-policy rollouts at `T=1.0/top_p=0.95` — 63 groups / 1,482
  completions (Go 26, Python 19, JS 18, Rust 0). Rust produced zero usable
  groups — the dead lane is a data-coverage fact, not a training failure.
- Full datasets + stats + eval prompts:
  https://huggingface.co/datasets/Papajams/gemma4-26b-a4b-secure-backends-grpo-data

## Leakage audit

`results/split-overlap-audit.json`: scenario-disjoint splits by construction;
zero exact task-ID or prompt overlap; whitespace-normalized 8-gram containment
reported for full prompts and schema-only text. Base-model held-out security
(0.5531) far exceeds validation security (0.2167) because the scenario mixes
differ in difficulty — not because of leakage; the same audit applies to both.

## General-capability regression probe

`results/general-probe-report.json`: deterministic 24-prompt non-backend
battery (instruction following, knowledge, math, tool use), base vs champion —
**22/24 → 22/24** with an identical per-category breakdown and **0 `<CODE>`
format leaks** on either side. The security sharpening did not cost general
capability.

## Reproduction path

```bash
bash competition/secure_backends/eval_model.sh Papajams/gemma4-26b-a4b-secure-backends-grpo
bash competition/secure_backends/eval_model.sh google/gemma-4-26B-A4B-it
```

Needs Modal credentials only. Sampling: `modal_sample.py` (vLLM on Modal H100,
`--disable-thinking --limit-mm-images 0`); scoring: `score.py` (pinned
per-language sandbox images, BaxBench harness at pinned commit
`de885cd93d56`, watchdog scaled by scenario test count, `harness_timeout`
entries terminal); metrics: `metrics.py`; pairing: `paired_stats.py`.
Training YAMLs: `offline-grpo-gemma4-26b-a4b-r1-secbin-lr15.yaml`,
`offline-grpo-gemma4-26b-a4b-r2-secbin-lr6e5.yaml` (+ rejected arms).
Smoke evidence: `results/final-checks/eval-model-smoke.log` +
`eval-model-smoke-metrics.json` — the exact judge command above run end-to-end
in a clean environment against the canonical published repo
(all 80 tasks, seed-0 n=1: pass@1 0.7625, sec_pass@1 0.7000, exit 0; reduced
scope only in seeds/samples, identical pipeline otherwise).

## Negative results and caveats (measured, not vibes)

- `pass@1` per-seed improvement is not statistically significant (CIs span
  zero): security sharpening with function preserved, not functional gain.
- Rust is weak in absolute terms: `sec_pass@1` ≤ 0.021 for every model on
  val40, and zero mixed Rust security groups exist in training data. Yet on
  heldout80 Rust is the champion's largest language gain (+15.6pp, n=8 —
  cross-language transfer, not Rust-specific learning); absolute Rust
  security remains low.
- Greedy `pass@1` unchanged (0.7375 → 0.7375).
- R2-lr6e5 had one gradient spike (`grad_norm` max 48.08 vs mean 0.78);
  validation showed no degeneration, noted for completeness.
- val40 pass@1 movement vs the R1 parent is mixed at task level (10W/12L/18T)
  even as security improves broadly.
