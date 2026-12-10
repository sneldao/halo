# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Best-use tracks: modal
- Team lead: @sneldao
- Branch of the public fork for the final submission: `ft-gpt-oss`

## What changed and why

Work in progress. We are porting an execution-verified secure-backends
post-training pipeline to gpt-oss-20b with Halo's offline GRPO: BaxBench-style
backend-generation tasks, every training and eval completion built and
functional-tested plus CWE-exploit-probed inside pinned Modal sandboxes, dense
shaped rewards with truncated completions dropped. The harness core is ported
unchanged from the project's earlier ft-mistral arm; results are being
measured.

## Result

In progress — no numbers measured yet. Planned headline: sec_pass@1 on the
80-task held-out split (8 scenarios disjoint from all training scenarios),
paired against the base model on identical tasks and seeds.

## How to reproduce

```bash
bash competition/secure_backends/eval_model.sh <model>
```

One GPU (H200, served on Modal, Halo's documented vLLM-on-Modal path).

## What it builds on

Nothing published by other participants. Tasks derive from the BaxBench
benchmark family; the harness images, scoring, rewards and training are this
project's.

## Limits

In progress.

## Acknowledgment

- Rules read and accepted by: @sneldao, 2026-12-01
