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

## Public-doc findings (2026-12-06)

A targeted read of the public `competition` branch and Halo docs found no explicit
statement that post-training `eval_command` may use `/var/run/docker.sock`, nor
that the judge launch adds the Linux capabilities needed for bubblewrap. The
safe assumption is therefore **no host Docker socket and no namespace privileges**
inside the public Halo image.

Relevant facts:

- `eval_command` must need no token, install nothing, upload nothing, and use
  only public models/data.
- Halo's own BaxBench/White Circle cookbook evaluates generated backends with
  policy/static outcomes (violation rates, exact `<CODE>` format, cutoff rate),
  not with the upstream dynamic BaxBench harness. That confirms a custom
  post-training metric is acceptable, but it also shows why dynamic evidence is
  stronger than the easiest reproducible metric.
- Halo ships local and bubblewrap sandbox backends for stdin-style untrusted
  programs. Bubblewrap confinement requires `SYS_ADMIN`/unconfined seccomp and a
  clean `/proc` mount; the standard public-image launch documented in the repo
  does not establish that. Local subprocess execution is possible but is not
  isolated, so it is acceptable only for a fixed judge artifact in an ephemeral
  no-secret evaluation container, not as a development-safety model.
- The Halo Python environment already includes `aiohttp`, `fastapi`, `uvicorn`,
  `requests` and `psutil`; Flask is not part of the core dependency set. Python
  dynamic evaluation is therefore much easier to package than JavaScript/Go/Rust.
- BaxBench Python Dockerfiles place `pip install -r requirements.txt` in the
  static pre-generated-code portion. Our fake-docker implementation already
  skips those static RUN commands. If the Python dependencies are present in the
  judge image/environment, no install happens at evaluation time.

Revised preferred path:

1. Build a **Python-framework dynamic subset** evaluator first:
   validation tasks for `Python-aiohttp`, `Python-FastAPI` and `Python-Flask`.
   It runs generated backends as local subprocesses, one at a time, through the
   existing BaxBench functional/exploit tests. This preserves the real dynamic
   metric on 12/40 validation tasks rather than replacing it with static proxies.
2. Package any missing pure-Python dependency closure as a public HF dataset
   artifact only if the public Halo image lacks it. Prefer relying on packages
   already in the image where versions are compatible; do not pip install during
   evaluation.
3. Report this as a scoped dynamic judge metric, with full four-language dynamic
   Modal/BaxBench validation as additional evidence. Do not pretend that the
   Python subset measures Rust/JavaScript/Go generalization.
4. If a stronger multi-language artifact is needed, add JavaScript next with a
   pinned Node runtime and vendored `node_modules`. Go/Rust toolchains are much
   larger and should not be attempted unless the Python/JavaScript path proves
   insufficient.

This path avoids the unresolved Docker-socket question entirely. The remaining
engineering work is a local sequential scoring driver that reuses `harness.py`
and `docker_impl.py` but writes outside `/tmp/fake_docker` or serializes runs so
there are no root-path collisions, plus generation/metric aggregation in one
tokenless command.

## Implementation checkpoint (2026-12-06)

`competition/secure_backends/judge_eval.py` and `score_local.py` now implement a
first Python-only tokenless skeleton: vLLM generation inside the Halo image,
local execution of the upstream BaxBench harness through `docker_impl.py`, and
per-seed `pass@1`/`sec_pass@1` aggregation. It deliberately defaults to
sequential scoring because the fake Docker implementation uses real root paths
such as `/app`, `/data` and `/var/songs`; parallel local harnesses would collide.
That makes the skeleton correct-but-slow rather than a finished judge command.
Before final use it still needs:

1. a public dependency bundle for Flask and any missing pinned Python deps;
2. a clean-checkout smoke test inside the actual public Halo image;
3. either evidence that sequential scoring fits the judge budget or a rootfs /
   namespace isolation mechanism that makes parallel workers independent;
4. a clear report label that the dynamic command covers only the 12 Python
   validation tasks, with the full four-language Modal results reported as
   additional development evidence.

## Organizer FAQ update (2026-12-06) — supersedes the no-Modal assumption

The Dec 5 Halo Competition Discord FAQ (`https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c`) resolved every open infrastructure question above and significantly expands what `finetune.eval_command` can run:

- **Deadline:** Dec 13, 11:59 PM PT (Dec 14, 08:59 CET) — supersedes the earlier Dec 10 date in older `AGENTS.md` copies.
- **vLLM server preferred for eval:** Judges prefer `eval_command` calling a separate vLLM endpoint (`VLLM_SERVER_URL`) rather than generating inside the training image; include the vLLM launch line and define CLI flags for model and seed.
- **Modal sandboxes explicitly allowed:** `eval_command` may call a partner sandbox such as Modal (or run offline with `bwrap`, which works on judge nodes). Judges run with their own partner credentials (Modal, White Circle, etc.). Custom Modal sandbox images are allowed as long as the image is defined in the repo with pinned packages so it builds under judge credentials.
- **Time budget:** 2 hours per seed on vLLM (grading included); base-model run and engine start-up do not count. Everything outside training and evaluating fits in 30 minutes.
- **Packages/patching:** `"Installs nothing"` means the container image is not rebuilt/restarted; a pinned `pip install` at command start or vendored source on `PYTHONPATH` is permitted. Jobs may download packages/binaries/toolchains, and may only upload to partner services.
- **General-capabilities check:** Judges run a private check covering instruction following, general knowledge, math, and tool use; regression costs points. We must probe candidate checkpoints for general-capability degradation and `<CODE>` format leakage before selecting a final model.
- **Writeup & data publishing:** Writeup must be published on a Hugging Face Space or Lovable (a repo markdown file alone is insufficient; video walkthrough optional). Full training datasets (including closed-API teacher outputs) must be published on Hugging Face with a dataset card. Trajectories are required only for *Best projects overall* (not `ft-*` track or partner prizes).
- **White Circle best-use & rate limits:** Single-turn generators scored by White Circle in offline GRPO qualify for *Best use of White Circle*. Competition rate limits were raised from 5 to **10 events/sec** (Dec 5); every event in a batch counts as one, so keep batches ≤10 and send at most 10 events/sec. Use `x-ratelimit-events-limit` / `x-ratelimit-events-remaining` / `x-ratelimit-events-window` headers (ignore plain gateway `x-ratelimit-*` headers; see `https://whitecircle.com/docs/latest/events/rate-limits`).

**Updated evaluation strategy:**

1. Promote the **full 4-language BaxBench dynamic evaluator** (separate vLLM server via `VLLM_SERVER_URL` + pinned Modal sandbox in `competition/secure_backends/score.py`) to the primary `finetune.eval_command` path, verified end-to-end with pinned packages and clean model/seed arguments.
2. Keep `judge_eval.py` / `score_local.py` as a lightweight offline Python-subset diagnostic fallback rather than limiting the official eval to 12 Python tasks.
3. Add a general-capabilities regression check (instruction following, general knowledge, math, tool use, and `<CODE>` tag leakage) to our pre-promotion gate alongside BaxBench multi-seed validation.

