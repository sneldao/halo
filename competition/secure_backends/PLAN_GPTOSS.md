# ft-gpt-oss — execution-verified secure-backends GRPO on gpt-oss-20b

Second Halo track. Port of the proven ft-mistral pipeline to
`unsloth/gpt-oss-20b-BF16` on 1× H200 (Halo `1.3.1`, base_commit
`f46dfdbb0bd1217101ed308fd449485d0602d01e`, image `hopper-1.3.1`).

## What is already done

- Harness core ported verbatim from `ft-mistral` (docker/, harness.py,
  baxbench_source.py, prepare.py, splits.json, eval-heldout80.jsonl,
  rewards.py, score.py, metrics.py, paired_stats.py, build_dataset.py,
  audit_rewards.py, modal_serve_vllm.py, modal_serve_url.py, modal_sample.py,
  sample.py, eval_vllm_modal.py, evaluate.py, eval_model.sh, general_probe.py,
  compare_validation.py, tests, split-overlap-audit.json).
- `competition/submission.yaml` + `SUBMISSION.md` updated for ft-gpt-oss
  (track, model, partner_tracks=[modal], base_commit, agents, extra; result
  fields left null — in progress).
- `offline-grpo-gptoss-20b-baxbench-lora-r1.yaml` written with keys verified
  against Halo 1.3.1 config dataclasses + shipped gptoss recipes.

## gpt-oss deltas vs the mistral arm (verified)

- `attn_implementation: eager` + `reset_sinks: false` (Hopper has no FA4;
  eager carries the live sinks). `chat_template:
  jinja-templates/gpt-oss/gpt-oss-harmony.jinja` + `force_chat_template: true`.
- `use_chunked_grpo_logprobs: true` — required for ~201k vocab.
- `moe_balancing: none`, `fp32_router: true`,
  `model_init_kwargs.output_router_logits: true`, `expert_parallel_size: 1`.
- LoRA r=64/α=128 on `[q,k,v,o]_proj + gate_up/down_proj` (attention + routed
  experts, grouped-LoRA) + `merge_expert_lora_on_save: true` so saves serve
  directly.
- Serving edits needed (not yet applied): mount the harmony chat template in
  `modal_serve_vllm.py` (image is plain `vllm==0.32.0`, no jinja-templates
  baked in), raise `--max-model-len` ≥16384, pass `reasoning_effort: low`
  (or budget ~8k max_tokens) so harmony reasoning doesn't eat the completion
  budget; eval reader takes `message.content` (final channel) — verified
  field name on first live response before trusting numbers.
- Baseten: `~/.trussrc` credential exists but `api.baseten.co` returns
  UNAUTHENTICATED → not load-bearing; `partner_tracks` stays `["modal"]`
  unless a fresh `truss login` revives it.

## 72-hour milestone ladder

| Gate | Target | Kill/pivot condition |
|---|---|---|
| M0 (+0–4h) | 30-min smoke: serve `unsloth/gpt-oss-20b-BF16` on Modal H200, sample 8 held-out prompts (n=4, T=0.6/p=0.95, reasoning_effort low), verify clean `<CODE>` extraction + build rates. | If harmony markup leaks into `content` unfixably within the smoke window → fix template/parser; if vLLM 0.32 can't serve gpt-oss-20b at all → pivot to `ft-gemma` (dense, same pipeline). |
| M1 (+4–12h) | Base-model rollout R1: 160 train tasks ×16 samples T=1.0, Modal-scored; dataset gate ≥40 groups w/ variance. | If gpt-oss functional pass@1 < ~0.15 on train split → spend one iteration on prompt/reasoning_effort tuning, then pivot `ft-gemma`. |
| M2 (+12–30h) | R1 GRPO (offline recipe r1 yaml) on HF Jobs H200; validation on fold-style held-out slice; adopt checkpoint if sec_pass@1 ↑ vs base without pass@1 collapse. | grad-norm cliff / NaN → halve LR once; two failed restarts → ship base+R1 partial or pivot. |
| M3 (+30–48h) | Optional R2 strictly on-policy resample (the move that 4×'d secure positives on mistral) if M2 shows headroom. | Skip entirely if <30h remain or R1 delta is flat. |
| M4 (+48–66h) | Held-out eval: base + trained, 3 seeds n=4 + greedy, paired bootstrap; general-capability probe; fill submission.yaml result block. | If trained ≤ base on sec_pass@1, submit base-paired honest null? No — pivot decision: submit best checkpoint vs base anyway with honest writeup, or switch headline to pass@1 only if security regresses. |
| M5 (+66–72h) | Final: submission.yaml `final_review: true`, SUBMISSION.md numbers, trajectories tarball, Space writeup update, push `ft-gpt-oss` to `sneldao/halo`. | Hard cutoff Dec 13 11:59 PM PT. |

## Rules posture

- Disjoint-split discipline carries over verbatim: 16 train / 4 val / 8
  held-out scenarios, audit JSON committed (`results/split-overlap-audit.json`).
- No external teacher tokens in final training data (self-generated policy
  rollouts only); Nebius/OpenRouter usage (if any) is pipeline-side and
  declared in `finetune.generated_with`.
- Partner tracks only count if load-bearing: Modal is (execution sandboxes +
  serving). Baseten excluded until proven live.
- Judges rerun `eval_model.sh` — it must stay single-command, Modal-credentialed,
  public-model-or-adapter.
- No numbers go in SUBMISSION.md/submission.yaml until measured; paired
  per-task bootstrap CI required for the headline.
