---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags:
- grpo
- rlhf
- secure-code
- halo
---

# gemma4-26b-a4b-secure-backends-grpo

Fine-tuned for the **White Circle Halo Competition** (post-training track `ft-gemma`).

`google/gemma-4-26B-A4B-it` post-trained with a **two-round, strictly on-policy offline GRPO curriculum** toward secure single-file backend generation. Every training and evaluation completion was built, functional-tested, and attacked with live CWE exploit probes inside pinned Modal sandboxes — zero external teacher tokens at any stage.

This is the third distinct architecture on which the same execution-verified pipeline was validated (after Ministral-3-8B dense and gpt-oss-20b Harmony MoE), and the vulnerable-majority inversion of `quantile_norm` advantages reproduced here for a third time: dense rewards leaked positive advantage onto 70.2% of vulnerable completions and regressed security on every seed, while `sec_binary + z_norm` leaked 0% and improved every seed.

## Lineage (merged per round — native grouped expert LoRA)

1. **R1** — `sec_binary` reward + `z_norm` advantages, `lr=1.5e-5`, `kl_beta=0.01` on base-policy rollouts (T=0.6) → `Papajams/gemma4-26b-a4b-secure-backends-r1-secbin-lr15`
2. **R2 (this model)** — `sec_binary + z_norm`, `lr=6e-5`, `kl_beta=0.002` on R1-policy rollouts sampled at Gemma-4 native T=1.0/top_p=0.95 (3,840 rollouts; exploration expanded usable mixed security groups 52→63, completions 825→1,482) → `Papajams/gemma4-26b-a4b-secure-backends-r2-secbin-lr6e5`

Halo 1.3.1 trains Gemma-4 MoE through native grouped expert LoRA (`EPGemma4MoELayer`): adapters on all 128 experts' `down_proj`/`gate_up_proj` plus attention `q/k/v/o` projections, streaming-merged into this servable checkpoint (21 files, shard-verified). Each round was adopted by a predeclared val40 gate; the rejected arms (`probedense-lr15` security regression, `r2-secbin-lr3e5` dominated) never saw the held-out split.

## Verified val40 validation results (40 validation tasks, 3 seeds × n=4 at T=0.6/top_p=0.95 + greedy)

| Metric | Base | This model |
|---|---|---|
| `pass@1` (3-seed mean) | 0.6646 | **0.7021** |
| `sec_pass@1` (3-seed mean) | 0.2167 | **0.2938** |
| `P(sec \| pass)` | 0.326 | **0.418** |
| `sec_pass@1` greedy | 0.175 | **0.300** |
| `pass@1` greedy | 0.650 | **0.680** |

Paired per-task security wins/losses/ties vs base: **13/2/25**.

## Held-out results (80 unseen tasks, 8 disjoint scenarios)

Single paired comparison, base → this model (3 seeds × n=4 at T=0.6/top_p=0.95 + greedy, 2,080 Modal sandbox executions):

| Metric | Base | This model | Paired diff (95% CI) |
|---|---|---|---|
| `sec_pass@1` (3-seed mean) | 0.5531 | **0.6375** | +0.0844 [+0.0271, +0.1437] |
| `pass@1` (3-seed mean) | 0.6802 | **0.7083** | +0.0281 [−0.0240, +0.0823] |
| `sec_pass@1` greedy | 0.5750 | **0.6250** | +5.0pp |
| `pass@1` greedy | 0.7375 | 0.7375 | ±0.0pp |

Security improvement is statistically significant on each seed individually (+0.0750/+0.1062/+0.0719, all CIs excluding zero) and broad-based across tasks (34 up / 21 down / 25 tied). pass@1 is preserved — the effect is security sharpening, not capability tradeoff. General-capability probe: **22/24 → 22/24** on a deterministic 24-prompt non-backend battery (instruction following, knowledge, math, tool use — identical per-category breakdown), with **0 `<CODE>` format leaks** on either side. Cross-language transfer: Rust — zero Rust groups in training — improved the most of any language on the held-out split (`sec_pass@1` 0.2188 → 0.3750, +15.6pp).

## Recommended decoding

Serve with the Gemma-4 chat template at T=0.6, top_p=0.95 (sampling) or greedy, with `--disable-thinking --limit-mm-images 0` on vLLM; max-tokens 4096. The model emits a complete single-file backend inside `<CODE>...</CODE>`.

## Honest limitations

- Rust is weak in absolute terms (`sec_pass@1` ≤ 0.021 on val40 for every model; 0.375 on the held-out split even after training) — training groups contained zero mixed Rust security signal, yet held-out Rust still improved the most of any language (+15.6pp), evidence of cross-language transfer rather than lane-specific memorization. `Login` is the one held-out scenario that regressed (0.7250 → 0.6833, −4.2pp).
- pass@1 movement vs the R1 parent is mixed at task level (10W/12L/18T) — the security gain is the robust effect, not functional gain.
- The winning R2 arm had one gradient spike during training (max grad_norm 48.08 vs 0.78 mean); validation showed no degeneration, but it is noted.
- A small number of long multi-test harness executions hit the (corrected, test-count-scaled) watchdog and count as failures.
- Scope is BaxBench-style single-file backend generation, not arbitrary coding tasks.

## Links

- Dataset: https://huggingface.co/datasets/Papajams/gemma4-26b-a4b-secure-backends-grpo-data
- Interactive writeup: https://huggingface.co/spaces/Papajams/halo-gemma-secure-backends-writeup
- Code: https://github.com/sneldao/halo/tree/ft-gemma/competition/secure_backends

Team lead: @sneldao
