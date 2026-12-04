# Tokenless evaluation and evidence plan

This note records the current plan for making the final post-training evaluation
reproducible without private credentials. It is a plan, not yet a working judge
command.

## Constraint

`finetune.eval_command` must be one command that scores a model on the base and
trained checkpoints. It should need no private token and download only public
artifacts. Our current execution harness runs inside Modal functions, which is
excellent for isolation during development but cannot be the final judge path
because it depends on a private Modal workspace.

The metric that matters remains BaxBench execution: build success, functional
tests passed, dynamic CWEs, `pass@1` and `sec_pass@1`. A static-only proxy would
be much weaker evidence and is only a fallback.

## Options, ranked

### 1. Ask the organizers about the judge sandbox boundary (immediate)

The key unknown is what the judge environment exposes to the public Halo image.
If the judges can run commands with access to the host Docker daemon, the dynamic
harness can be made tokenless without Modal. If not, a rootfs/sandbox artifact is
needed. Before investing in the larger artifact, ask Halo whether:

- post-training `eval_command` is expected to run inside the unmodified Halo
  image with no Docker socket;
- generated-code evaluation may use the host Docker daemon when available;
- a prebuilt public runtime artifact on Hugging Face is acceptable input to the
  eval command; and
- the 30-minute reproduction budget applies literally to post-training
  generation plus multi-language execution, or only to optimization `run.command`.

### 2. Docker-socket dynamic evaluation (simplest if allowed)

Implement a small Docker API client in the eval harness and use the upstream
BaxBench containers directly. The command would fail loudly if
`/var/run/docker.sock` is absent. This preserves the exact metric and avoids
secret use, but depends on judge infrastructure outside our control.

### 3. Self-contained sandboxed runtime artifact (most robust, most work)

Build a public runtime artifact containing the language runtimes and dependency
closures needed by a defined eval subset, then execute generated backends under
Halo's bubblewrap sandbox with no external network. A practical first version
would scope the public eval to Python frameworks because the Halo image already
ships Python and the dependency closure is relatively small. JavaScript can be
added with a static Node runtime and vendored `node_modules`; Go and Rust are
much heavier because compilation toolchains and dependency caches are large.

This path is tokenless and isolated, but it changes the eval coverage unless all
frameworks are packaged. If scoped, the writeup must say so plainly and the
full multi-framework Modal/BaxBench results remain development evidence rather
than the judge command.

### 4. Static proxy fallback (only if dynamic execution is impossible)

Generate with the model locally in the Halo image and score format/static
properties: exact `<CODE>` structure, parse/compile where possible, dependency
allow-list violations, dangerous sink patterns and policy-like heuristics. This
is reproducible but does not measure the competition metric. Use only as a
last-resort judge command, with dynamic BaxBench results still reported as the
primary evidence and the limitation disclosed.

## Evidence package independent of the judge path

The final repo/writeup should include:

- public model/adapter and full public training dataset on Hugging Face;
- dataset provenance: teacher provider/model, decoding settings, prompt hashes,
  execution verdicts, repair feedback and exact source files;
- train/validation/test scenario split files and decontamination statement;
- validation reports for every candidate arm, not only the winner;
- the predefined selection rule: validation `sec_pass@1`, tie-break `pass@1`;
- one held-out test report for the selected model;
- base-model comparison under identical decoding and scoring;
- sample/score/metrics JSONL/JSON artifacts small enough to inspect;
- Modal app IDs and logs for training/sampling/scoring, with secrets redacted;
- inference/API token counts and estimated cost by provider;
- White Circle policy IDs, policy source, score distributions and ablation
  outcome;
- platform table split by Modal workspace and provider;
- compressed/redacted agent trajectories on Hugging Face.

## Current recommendation

Do not block training data generation on this problem. Continue the verified
teacher/SFT pipeline now, while asking the organizers the infrastructure
question in parallel. If Docker access is disallowed, implement the Python-first
bubblewrap artifact as the reproducible judge command and keep the complete
multi-framework execution results as additional evidence.
