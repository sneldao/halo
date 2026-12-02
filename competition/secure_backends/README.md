# Secure backend sampling

On Dec 2, 2026, one Qualia run produced 3,600 completions from the base
`Qwen/Qwen3-4B-Instruct-2507` model on an NVIDIA A100-SXM4-80GB. The archive was
verified against the prompts and generation settings. No generated app was run
or scored on Qualia, and no model was trained there.

## Run record

[Prompt prep](prepare.py) at `73e01cc5` pinned BaxBench to
`f137be64a56f2e37aa218d97790f6525ca743f1f`. Seed 0 produced 200 training tasks
and 80 held-out tasks with no shared scenarios. The training prompts matched
Halo's reference output.

[Sampling](run_sampling.sh) used vLLM 0.32.0, model revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, seed 0, top-p 1.0 and a 4,096-token
completion limit. No adapter was loaded.

| Archive member | Prompts | Samples per prompt | Temperature | Completions | At token limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `out/heldout_greedy.jsonl` | 80 | 1 | 0 | 80 | 3 |
| `out/heldout_t1_n4.jsonl` | 80 | 4 | 1.0 | 320 | 2 |
| `out/train_t1_n16.jsonl` | 200 | 16 | 1.0 | 3,200 | 8 |

The training batch generated 3,689,051 tokens in 887.7 seconds, excluding
model startup. None of the three batches contained blank completions.

## Archive and environment

The 2.7 MB archive is in `~/Downloads/sampling-out.tar.gz`. Its SHA-256 is
`3132527b91bd336cd7491474cc57b1766f6203dea8814f2f12c09729a44ff40f`.
It includes both prompt files, the completions and the run logs.

The first smoke test failed when FlashInfer tried to compile a sampling kernel
and could not find `nvcc`. The two-prompt retry and the full batch both passed
with `VLLM_USE_FLASHINFER_SAMPLER=0`. The archive records this in
`out/qualia-environment.txt` and preserves both smoke logs.

## Next milestone

Wait for a validated scoring path before selecting training examples from the
archive. Keep the held-out scenarios out of training and model selection. The
next training run should use Halo on its supported hardware; this A100 run
verified inference only. Report a base-versus-trained result only after both
models have run under the same evaluation conditions.
