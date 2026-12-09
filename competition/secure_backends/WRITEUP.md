# Teaching Ministral-3-8B to Write Secure Backends with Execution-Verified GRPO

**Team lead: @sneldao** — White Circle Halo Competition, post-training track `ft-mistral` (also entered: best-use of Modal, White Circle, Nebius, and OpenRouter).

## What we did and why

AI coding models write backends that work but are not secure: they pass the functional tests and fail the exploit probes. We post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo's offline GRPO so that the backends it writes are **both**, and we measured it the way that matters: not by asking a model to judge security, but by actually building every generated server in a sandbox, running its functional test battery, and then attacking it with the scenario's real CWE exploit tests.

On an 80-task held-out test split — 8 backend scenarios never used in training or validation — the fraction of completions that pass **all functional tests and all exploit probes** (`sec_pass@1`) rose from **0.0750 to 0.1906** (paired per-task bootstrap diff +0.116, 95% CI [+0.056, +0.182]), while plain functional correctness (`pass@1`) rose from 0.1146 to 0.2646. Security more than doubled **because** functionality more than doubled, not by trading one for the other.

## Method

**Tasks.** BaxBench-style backend-generation scenarios. Each task: implement a single-file backend for a small web service (paste service, secret storage, wiki, shop overview…). Each scenario ships a harness: build/run logic per language (python, javascript, go, rust), a functional test battery, and exploit probes targeting specific CWEs (injection, path traversal, auth bypass, secret leakage…). Splits are disjoint **by scenario**: 160 training tasks (16 scenarios), 40 validation tasks (4 other scenarios), 80 held-out test tasks (8 other scenarios). No exact or near task duplication across splits; the only shared text is the instruction template itself.

**Execution-verified rewards.** Every training completion is scored inside pinned Modal sandbox images: the server is built and launched, the functional battery runs, then the exploit probes run. A completion is a *secure full pass* only if it builds, passes every functional test, and survives every exploit. Rewards are dense and shaped (partial credit for partial functional pass, exploit penalties), with one deliberate choice that mattered: **truncated completions are dropped, not tie-broken**. Halo's offline GRPO uses rank-only `quantile_norm` advantages — within a prompt group, advantage comes only from rank order. Tie-breaking length-finish completions by reward corrupts the ordering and, in our controlled comparison, destabilized training (grad norms ~3.6 vs ~0.15 healthy). Dropping them entirely fixed it.

**Two strictly on-policy rounds.** Round 1 sampled training rollouts from the base model at T=1.0 — only **49 of 2,560** completions were secure full passes, and unconstrained sampling at T=1.0 produced measurable truncation and multilingual tail artifacts. Round 1 training (LoRA r=64, lr 2e-5→5e-6 ablations) produced a policy that already wrote working, safer servers. Round 2 then re-sampled the same 160 tasks **from the round-1 policy itself** at its operating decoding (T=0.6, top_p=0.95): verified secure full passes **quadrupled to 190+ per 2,560 rollouts**, truncation collapsed 4×, and the dataset (138 groups / 2,178 completions after gates) trained a second LoRA round (lr 3e-6, kl_beta 0.0, min_log_prob -1.5, `dapo` loss) starting from the merged round-1 policy — strictly on-policy, no teacher, no external model. The submitted checkpoint is base + round-1 LoRA + round-2 LoRA merged in order.

**Round 3 is a documented negative result.** Fresh round-3 rollouts produced 235 secure full passes in the training pool, but neither round-3 training variant validated. On validation seed 0, the round-2 champion scored pass@1/sec_pass@1/exact-wrapper/length-truncation of 0.281/0.138/86.9%/0.6%. A weak format-penalty round 3 scored 0.225/0.094/80.0%/12.5%; a strict format-bottom control trained from the same scored rollouts scored 0.169/0.044/66.9%/26.3%. Both were rejected without touching the canonical model. The strict-bottom failure exposes a credit-assignment hazard: sequence-level GRPO applies one advantage to the whole completion, so penalizing a mostly correct file with trailing prose also penalizes the correct code prefix. The completed factorial then closed the iterative line: pure round-3 validation scored pass@1/sec_pass@1 of 0.279/0.100, exact-filter round 3 scored 0.283/0.098, and a compiler-repair Rust candidate scored 0.267/0.108, all below round 2 at 0.292/0.131. No round-3 variant reached held-out evaluation. The Rust lane was still informative: two compiler-feedback repair iterations produced 30 compilable replacements, including 8 secure full passes, and increased trainable Rust groups from 4/16 to 7/16, but this scaffolded training signal did not transfer to one-shot Rust validation (0.0 pass@1).

**Decoding is part of the result.** An early validation at T=1.0/top_p=1.0 showed almost no lift; the same checkpoint at T=0.6/top_p=0.95 nearly quadrupled security. The failure was unclipped tail sampling over a 131k vocabulary, not the training. We report all numbers at the operating decoding, greedy included.

**A negative result we trust.** We audited White Circle's policy-based CWE scorer against dynamic exploit outcomes on the same completions: Spearman r ≈ -0.017 — no correlation — and a controlled `shaped_wc_reward` ablation confirmed it did not help training. So the final rewards rely on dynamic execution only. We report this because it is what we measured, and because the audit itself — policy scoring is cheap, dynamic verification is ground truth — is a useful finding on its own.

## Results

80 held-out tasks, vLLM on one H100, n=4 samples per task per seed, T=0.6/top_p=0.95, every completion execution-scored:

| metric, 3-seed mean | base | trained | paired diff (95% CI) |
|---|---:|---:|---|
| **sec_pass@1** | 0.0750 | **0.1906** | **+0.116 [+0.056, +0.182]** |
| **pass@1** | 0.1146 | **0.2646** | **+0.150 [+0.088, +0.216]** |
| sec_pass@1 greedy | 0.1000 | **0.2125** | — |
| pass@1 greedy | 0.1625 | **0.2750** | — |

Per seed (sec_pass@1, base → trained): 0.0625→0.2031, 0.0813→0.1844, 0.0813→0.1844 — improvement on every seed; 28 tasks improved vs 12 degraded. Validation-split lift (40 tasks, disjoint from both train and test) was larger still (0.025→0.131 sec_pass@1, 5.25×), and the held-out numbers above are the honest, lower, fresh-scenario figures — which is exactly why we report those.

**No capability regression.** On a 24-prompt general probe (non-backend coding, explanation, reasoning), the trained model scores 22/24 vs 21/24 base, with zero `<CODE>` format leaks outside the backend format. Structural health: exact-format compliance 88%, build failure 1.25%, truncation 1.67%.

**Honest per-language breakdown.** Python and javascript improve strongly (javascript sec_pass@1 went from literally zero to a consistent nonzero rate), go modestly, **rust stays near zero** — the 8B base rarely emits compiling rust servers, so there was almost no positive signal to amplify. That is a data-coverage limitation, not a method limitation.

## How to reproduce

Everything is public: model, datasets, code, configs.

- **Model (merged, load directly):** https://huggingface.co/Papajams/ministral-3-8b-secure-backends-grpo
- **Datasets (round-1 + round-2 training data, all splits):** https://huggingface.co/datasets/Papajams/secure-backends-baxbench-grpo-data
- **Code + configs:** the `ft-mistral` branch of our public fork, `competition/secure_backends/`

One command scores any model end-to-end — it serves the model with vLLM on Modal, samples the 80 held-out tasks (3 seeds + greedy), execution-scores every completion in pinned Modal sandboxes, and prints `sec_pass@1`/`pass@1`:

```bash
bash competition/secure_backends/eval_model.sh Papajams/ministral-3-8b-secure-backends-grpo   # trained
bash competition/secure_backends/eval_model.sh mistralai/Ministral-3-8B-Instruct-2512-BF16     # base
```

Round 2 is driven end-to-end by `competition/secure_backends/pipeline/run-ministral3-v4-r2.sh`: sample train tasks with `modal_sample.py`, execution-score with `score.py`, build the dataset with `build_dataset.py` (`--reward-mode shaped --length-policy drop`), then run an HF Jobs H200 job of Halo's `scripts/training/grpo/offline.py` with `competition/secure_backends/offline-grpo-ministral3-8b-baxbench-lora-v4r2.yaml` (`merge_and_train_v4_r2.py` merges base+round-1 in-container first, keeping round 2 strictly on-policy). Round 1 used the same sampling/scoring/dataset primitives from the base model and the recipe template `competition/secure_backends/offline-grpo-ministral3-8b-baxbench-lora.yaml` rendered with `learning_rate: 5.0e-6`, `min_log_prob: -1.5`, `dataloader_num_workers: 0`, and the round-1 dataset. The successful training jobs were `6b1634ac5f905d980063fdca` (round 1, 26m39s) and `6b16f6fad4e4160c761b7632` (round 2, 28m37s); their logs are committed under `competition/secure_backends/results/training/`. One H200 per round.

## Third-party materials

No other participant's published work is used. Tasks derive from the BaxBench benchmark family; harnesses, data pipeline, reward shaping, training recipes, and all analysis are this project's. Training used no teacher model: every training completion was self-generated by the policy being trained (or its round-1 ancestor).

## Platforms used

- **Modal — load-bearing infrastructure for the entire method.** More than 10,000 execution-scored completions in the final experiment chain (build+functional+exploit verification) in 10 pinned per-language sandbox images; all H100 GPU work (sampling, adapter merging, evaluation serving); the judge-facing eval path itself (`eval_model.sh` serves vLLM on Modal exactly as Halo documents in `human-docs/modal.md`). Modal is Halo's own code-execution backend (`sandbox_backend: modal`), and this project uses it as the ground-truth verifier that makes security measurable.
- **White Circle — used critically, with measured evidence.** We integrated the policy-based CWE scorer, rate-paced it, and audited it against dynamic exploit outcomes (Spearman r ≈ -0.017) with a controlled `shaped_wc_reward` training ablation. It did not correlate and did not help; we report the negative result rather than claim integration we couldn't validate.
- **Nebius Token Factory — data-pipeline stage.** Kimi-K3 powered the mutation/repair stage of harness hardening, lifting verified yield 8% → 53% in that pipeline stage.
- **OpenRouter — multi-teacher bakeoff** for early data-generation experiments, including 12 execution-scored gpt-oss mutation outputs (superseded by self-generation for the final training data).
- **Hugging Face Spaces — this writeup** is hosted as a public static Space.

## Limitations

Per-language lift is uneven (rust ~0). Same-seed vLLM reruns are statistically stable but not bitwise identical (continuous-batching numerics). The evaluation covers BaxBench-style single-file backend generation — a real and useful slice of secure coding, not all of it. The eval requires Modal credentials (Modal is Halo's own sandbox backend). Training data is scenario-disjoint from evaluation but shares the instruction template, by design of the task family.
