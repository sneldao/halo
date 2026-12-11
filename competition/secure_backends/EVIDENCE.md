# Evidence index — Halo secure-backends (ft-gpt-oss)

Purpose: let a reviewer audit the submission without reconstructing the session.
This is the map to the model, data, training chain, evaluation evidence,
negative results, and reproduction path.

## Final submitted artifact

- Public fork/branch: `sneldao/halo`, branch `ft-gpt-oss`
- Track: `ft-gpt-oss`
- Canonical model: https://huggingface.co/Papajams/gpt-oss-20b-secure-backends-grpo
- Dataset: https://huggingface.co/datasets/Papajams/gpt-oss-20b-secure-backends-grpo-data
- Writeup: https://huggingface.co/spaces/Papajams/halo-gpt-oss-secure-backends-writeup
- Base model: `unsloth/gpt-oss-20b-BF16`; Halo `1.3.1` (`hopper-1.3.1` image), `base_commit f46dfdbb0bd1217101ed308fd449485d0602d01e`

The canonical model is `unsloth/gpt-oss-20b-BF16` plus three LoRA adapters
(`r=64, alpha=128`, all six projection modules incl. MoE `gate_up_proj`/`down_proj`)
merged in order via `merge_expert_lora_on_save: true`:

1. R1 `probe_dense + quantile_norm` — HF Job `6b1b348e7e960a4a63353344` → `Papajams/gpt-oss-20b-secure-backends-r1-probedense`
2. R2 `probe_dense + quantile_norm, lr=5e-6, kl_beta=0.01, --drop-empty` — HF Job `6b1b519d7e960a4a6335cf20` → `Papajams/gpt-oss-20b-secure-backends-r2-lr5e6`
3. R3 `sec_binary + z_norm, kl_beta=0.01` — HF Job `6b1b64447e960a4a633627db` → `Papajams/gpt-oss-20b-secure-backends-r3-secbin`

Each stage was adopted by a predeclared `val40` gate before the next round ran.
The rejected challengers (R1-secbin, R2-lr3e6, R2-secbin) were never taken to held-out.

## Headline held-out result

Single paired comparison, base → submitted model (`eval-heldout80.jsonl`,
3 seeds × n=4 at T=0.6/top_p=0.95 + greedy; 2,080 Modal sandbox executions,
0 scorer errors, 0 truncations):

- `sec_pass@1`: `0.4333 → 0.5208`; paired diff `+0.0875`, 95% CI `[+0.0354, +0.1427]`
- `pass@1`: `0.5292 → 0.6948`; paired diff `+0.1656`, 95% CI `[+0.1115, +0.2219]`
- per-seed: sec `0.4406→0.5469 / 0.4188→0.5125 / 0.4406→0.5031`; greedy `0.4750→0.4875`
- per-seed: pass `0.5375→0.7156 / 0.5188→0.6937 / 0.5312→0.6750`; greedy `0.6000→0.6750`
- conditional `P(secure|pass)` pooled `0.819 → 0.750`; general probe `19/24 → 18/24`, `0` `<CODE>` leaks

Primary artifacts (committed):

- `results/heldout/gptoss-heldout-summary.json` — full paired stats, per-seed, per-language, per-scenario, CWE counts, wrapper/trunc/empty rates, sandbox timing, and 4 verbatim base-vs-trained code-diff pairs (3 fixes + 1 honest CWE-89 regression)
- `results/heldout/gptoss-heldout-scored.tar.gz` — all 8 held-out scored JSONLs (3.0 MB)
- `results/heldout/general-probe-base-vs-r3.json` — 24-prompt general-capability probe
- `results/split-overlap-audit.json` — leakage audit: scenario-disjoint 16/4/8 split, zero task/prompt overlap, schema 8-gram Jaccard mean 0.0048

## Training/evidence chain

1. Sampled `train16` (160 tasks × 16 rollouts) from the current policy with `modal_sample.py --harmony --reasoning-effort low` (vLLM on Modal H100).
2. Extracted `<CODE>` deterministically; built and ran each server in pinned BaxBench-derived Modal sandboxes; ran functional tests + dynamic CWE exploit probes (`score.py`).
3. Built GRPO datasets with `build_dataset.py` (`--length-policy drop`, `--drop-empty` from R2 on).
4. Trained offline GRPO in Halo 1.3.1 on HF Jobs (1× H200, `hopper-1.3.1`), checkpointed to NVMe, verified `config.json` + index + all 9 shards, uploaded the merged model.
5. Validated on `eval-val40.jsonl` (3 seeds n=4 + greedy, execution-scored) against the predeclared gate.
6. Ran the single paired held-out comparison only on the adopted champion.

Committed validation evidence:

- `results/r1-advantage-audit.json` — where positive advantage mass lands per reward×normalizer (why dense-first/binary-last)
- `results/r2-advantage-audit.json` — R2 on-policy audit
- `results/r1-ab-val40-summary.json`, `results/r2-val40-summary.json`, `results/secsharpen-val40-summary.json` — full val40 ladders
- `results/training/<arm>-train.log` + `<arm>-trainer_state.json` — all six H200 training logs

## Platform usage (quantified)

- Modal: **10,840** execution-scored completions campaign-wide across 10 pinned images (held-out alone: 2,080 execs, 9.96 container-hours, median 10.9s, p90 26.5s) + all H100 vLLM sampling and the judge-facing `eval_model.sh` path.
- Hugging Face Jobs: 6 successful 1×H200 GRPO runs, `3.19` GPU-hours total (`846 + 2,578 + 2,446 + 3,221 + 1,203 + 1,200 s`), plus a 3-step smoke (~420 s) and one run lost at upload (~880 s). Hub hosts all intermediate + final model repos, the run bucket (`Papajams/halo-runs`), the dataset, and the writeup Space.

## Reproduction path

Judge-facing evaluation entry point (Modal credentials only, no HF token for public models):

```bash
bash competition/secure_backends/eval_model.sh Papajams/gpt-oss-20b-secure-backends-grpo
bash competition/secure_backends/eval_model.sh unsloth/gpt-oss-20b-BF16
```

- `competition/secure_backends/eval_model.sh` — samples on Modal H100 (`modal_sample.py --harmony --reasoning-effort low --max-tokens 6144 --max-model-len 16384`, seeds 0/1/2 n=4 T=0.6 top_p=0.95 + greedy), scores with `score.py`, prints per-seed + mean `pass@1`/`sec_pass@1` via `metrics.py`
- Recipes: `offline-grpo-gptoss-20b-r{1,2,3}-*.yaml` (final stage: `offline-grpo-gptoss-20b-r3-secbin-kl001.yaml`)
- Training command per stage: `hf jobs run public.ecr.aws/whitecircle/halo:hopper-1.3.1 --flavor h200-x1 --secrets HF_TOKEN -- bash -c "python scripts/training/grpo/offline.py <recipe>"`

## Negative results / rejected challengers

- R1 `sec_binary + z_norm` (job `6b1b3af37e960a4a633550fd`): underperformed `probe_dense` on `val40` sec@1 (0.148 vs 0.173) — binary rewards starve groups early (56/160 kept vs 140/160).
- R2 `probe_dense lr=3e-6 kl=0` (job `6b1b51967e960a4a6335cf06`): **regressed** sec@1 to 0.146 — unregularized continuation lost security; `kl_beta=0.01 + lr=5e-6` arm adopted instead.
- R2 `sec_binary` directly off R1 (job `6b1b64361d2c2e31c0b41c5c`): sec@1 0.158 — sharpening works only after the dense-reward round.
- Held-out honest regressions reported verbatim: `Calculator` sec@1 `0.8500→0.7917`; `Forum-Go-net/http` CWE-89 pair; `ImageConverter` stays near-zero.
- Intermediate dev model repos (`Papajams/gpt-oss-20b-secure-backends-r*`) are public because the org's private-storage quota was exhausted; they will be cleaned up before final submission.
