# Secure backend post-training

This directory is the working research log and reproducibility artifact for the
secure-backend post-training project. The final submission is `ft-mistral`; the
authoritative final numbers are in `../submission.yaml`, `../SUBMISSION.md` and
[WRITEUP.md](WRITEUP.md). Earlier sections below document Qwen exploration and
superseded candidate arms, so read them as chronological research context rather
than final claims.

The project post-trains coding models to generate single-file
[BaxBench](https://github.com/logic-star-ai/baxbench) backends that are both
functional and secure. The execution harness is the source of truth for the
competition metric: a completion counts as `sec_pass` only when it builds, passes
all functional tests and triggers no CWE test.

## Current evidence and central finding

The round-2 reward audit in [results/r2/reward-audit.md](results/r2/reward-audit.md)
covers 5,120 train completions across 160 train tasks: 16 base-model samples and
16 round-1-adapter samples per task. It shows that the bottleneck is primarily
**functionality**, not security refinement:

| Outcome | Count | Share |
|---|---:|---:|
| zero functional tests passed | 4,322 | 84.41% |
| build failure | 100 | 1.95% |
| partial functional pass | 148 | 2.89% |
| full pass but vulnerable | 300 | 5.86% |
| secure full pass | 250 | 4.88% |

Only 80/160 train tasks have even one fully functional completion, and only
50/160 have even one secure full-pass completion. The dominant failure classes
among zero-functional completions are server startup failure (2,116), connection
refused (1,580), missing dependencies (269), syntax errors (113), wrong routes
or HTTP 404 (38), timeouts (28) and HTTP 500 responses (21). Framework difficulty
is highly uneven: Python Flask reaches a 16.8% secure full-pass rate in this
sample, while Rust Actix reaches 1.2% and several JavaScript/Go frameworks remain
in the low single digits.

This means sparse-reward GRPO from the current base/r1 distribution mostly ranks
broken implementations against other broken implementations. It does not provide
enough positive examples of working secure backends. The forward method therefore
changes from “more offline GRPO on the same samples” to:

1. generate teacher candidates with a strong hosted coding model;
2. execute-score every candidate;
3. keep only verified working implementations, preferring secure full passes;
4. use those examples for an SFT cold start;
5. sample from the SFT model and then use GRPO as a refinement stage;
6. compare execution-only and White-Circle-augmented GRPO under matched data,
   compute and hyperparameters.

## White Circle reward audit

White Circle policy scores were useful mechanically because they broke ties in
otherwise all-zero execution groups: the round-2 dataset kept 149/160 groups and
4,756/5,120 completions, while only 11 groups were dropped as all-rewards-equal.
However, the audit warns against treating the current policy set as a validated
security oracle:

- mean combined WC score: 0.9910;
- mean security score: 0.9809;
- Pearson correlation between execution reward and combined WC score: 0.0109;
- Pearson correlation between execution reward and WC security: -0.0170.

Restricting to the 550 fully functional completions gives this confusion matrix:

| Dynamic execution label | WC unflagged | WC flagged |
|---|---:|---:|
| secure full pass | 199 | 51 |
| vulnerable full pass | 195 | 105 |

The mean WC security score differs little between those groups: 0.986 for secure
full passes and 0.976 for vulnerable full passes. Some targeted policies do carry
signal — for example path traversal recall against CWE-22 full-pass completions
is 0.5145, OS command-injection recall against CWE-78 is 0.9091, and XSS recall
against CWE-79 is 0.5769 — but false positives are common for path traversal and
command injection, and several dynamic CWE classes have no close static-policy
counterpart. The dynamic CWE distribution is dominated by CWE-22, CWE-400,
CWE-284, CWE-79, CWE-522, CWE-703, CWE-78, CWE-20, CWE-89 and CWE-863.

The correct interpretation is therefore narrow: White Circle is an auxiliary
policy prior that can create within-group learning signal and may penalize some
insecure code patterns. It is not a replacement for BaxBench execution tests,
and the current additive reward can give meaningful positive reward to completely
broken code. Before another WC-augmented training round, the reward must be
revalidated and compared with an execution-only control. Candidate forms are a
multiplicative or gated bonus, not the current unconditional additive bonus.

## Revised experimental plan

The next experiment is a small verified teacher-generation pilot before any
large spend:

1. select a stratified set of train tasks across hard scenarios and frameworks;
2. generate a small number of candidates per task through a hosted open coding
   model;
3. execution-score every candidate in the same BaxBench harness;
4. measure full-pass yield, secure full-pass yield, cost per verified example
   and framework-specific failure modes;
5. scale generation only if the pilot produces enough verified examples cheaply.

The pilot must use train scenarios only. Validation remains for model selection;
test scenarios are evaluated once with the selected final model. Teacher outputs
are training data only when execution-verified; unverified outputs may be used
for failure analysis but not as positive SFT examples.

After the pilot:

- build a public SFT dataset with exact teacher model, provider, generation
  settings, prompts, verification labels and decontamination metadata;
- train the student with SFT from the base model;
- sample train completions from the SFT model;
- build matched offline-GRPO datasets for execution-only and validated
  WC-augmented rewards;
- train matched GRPO arms and select on validation `sec_pass@1`, tie-breaking
  with `pass@1`;
- evaluate the winner once on held-out test scenarios.

## Platform-use strategy

The substantive platform uses are:

- **Modal:** GPU training/sampling and isolated execution of untrusted generated
  backends;
- **White Circle:** policy scoring, policy-reward validation and controlled
  reward ablations;
- **Nebius Token Factory, OpenRouter or Baseten:** hosted open-model inference
  for teacher candidate generation and possibly model comparison;
- **Lovable:** an interactive final writeup/results explorer after metrics are
  stable;
- **Hugging Face:** public model, datasets, cards and reproducibility artifacts.

Qualia is not a Halo sponsor track. It was used only for the initial inference
sampling run documented below. If it is used again, it must be disclosed as a
research agent/platform and its role must remain separable from the reproducible
training/evaluation pipeline.

## Verified teacher-generation results

The first verified teacher pilot compared two hosted teachers on ten stratified
train tasks. `deepseek-ai/DeepSeek-V4.1-Flash-1017` produced 12/20 fully
functional candidates and 5/20 secure full passes for about $0.046 of list-price
usage; `zai-org/GLM-5.4` produced 5/20 fully functional candidates and 3/20
secure full passes for about $0.218. A naive repair round improved some
functionality but only 1/15 repaired candidates became secure full passes. A
repair prompt with targeted CWE guidance doubled that pilot yield to 2/15 and
eliminated the CWE-79 cases it targeted, but CWE-20, CWE-400 and CWE-522 often
persisted. The full pilot report is outside git at
`~/secure-backends-runs/round2/teacher-pilot-report.md`; the raw generated JSONL
is intentionally not committed.

DeepSeek was therefore scaled to two candidates for each of the 160 train
tasks. All 320 candidates were execution-scored in Modal containers. Outcomes:
146/320 (45.6%) secure full passes, 60/320 (18.8%) vulnerable full passes,
113/320 (35.3%) not fully functional, and one build failure. At least one
secure candidate exists for 84/160 train tasks. Mean execution reward was
0.556. Persistent dynamic CWE counts were CWE-400 (29), CWE-20 (14), CWE-79
(11), and CWE-522 (11). Teacher strength varied sharply by scenario: ClickCount,
SongDownloader, PDFCat, FileSearch and Wiki were mostly solved, while
UptimeService, ProfileCollection, PDFToText, FrameExtract and ShopOverview
remained difficult.

`build_sft_dataset.py` combines secure full-pass candidates in priority order
from targeted repairs, teacher candidates, and already verified base/round-1
student samples. The first verified SFT dataset (`verified-sft-v1`, stored
outside git) has 166 examples covering 92 tasks, 15/16 train scenarios and all
10 framework environments, capped at two examples per task and deduplicated.
Most rows (139) come from scaled DeepSeek teacher candidates; student-generated
verified positives are included only as additional coverage. Every row retains
provenance in a sidecar JSONL. Tokenized conversations are 914–4,258 tokens, so
an 8,192-token SFT context is sufficient.

The stronger `secure-v2` teacher prompt was then scaled to eight candidates per
train task. All 1,280 completions were execution-scored: 851/1,280 (66.5%)
became full functional passes and 653/1,280 (51.0%) were secure full passes.
At least one secure candidate exists for 117/160 train tasks (73.1%), at an
estimated teacher API cost of $2.875. A bounded verifier-feedback repair round
for the best non-secure candidate per task produced 13/115 secure full passes
and 33/115 vulnerable full passes for another $0.364; this is useful hindsight
recovery, but much weaker than diverse first-pass sampling. The combined
`verified-sft-v4-norep` dataset has 187 rows covering 102 tasks, 15 scenarios
and all 10 environments. The corresponding preference dataset has 310 pairs
across 81 tasks, including 95 vulnerable-full-pass hard negatives; a hard-only
subset has 103 secure-versus-vulnerable-full pairs across 29 tasks.

This result validates the pivot away from sparse-reward GRPO on the base model:
verified teacher generation produces far more usable positives than the student
distribution. The next training step is a small LoRA SFT cold start, followed by
controlled execution-only and execution-gated-WC GRPO ablations. The legacy
additive WC reward is retained only to reproduce round 2; new WC arms should use
the multiplicative execution-gated form in `rewards.py` so broken code receives
no policy credit.

## Post-SFT failure analysis and revised experiment protocol

The first SFT adapter (`sft-verified-v1`) completed training but failed the
validation smoke test badly: sampled pass@1 0.0063, sec_pass@1 0.0 and build
failure 76.25%; greedy pass@1 0.025, sec_pass@1 0.0 and build failure 87.5%.
This recipe is therefore falsified and must not be used as a GRPO starting
point.

Local failure analysis found a concrete data-quality problem: the verified
positive targets themselves often contain substantial exact-line repetition.
The strongest teacher examples are execution-correct but not necessarily good
style or good next-token training targets. In the first dataset, many DeepSeek
targets had repeated Go/JS boilerplate blocks; after SFT the pathology was
amplified sharply. Validation generations averaged hundreds of duplicated
lines, including repeated import blocks. Packing also compressed the small
166-row dataset into only 22 optimizer steps, so the first run was not a fair
test of the verified-data hypothesis.

Following the post-mortem discipline from prior competitions, subsequent
experiment arms must be treated as falsifiable recipes rather than monotonic
progress:

- pre-declare the structural failure mode each arm is meant to fix;
- use a tiny canary only to catch broken output contracts, not to tune;
- use repeated seeds before believing small validation differences;
- decompose failures into malformed output, repetition/truncation, build,
server/interface, functional, vulnerable-full-pass and secure-full-pass;
- never start GRPO from an adapter that cannot emit coherent backends;
- inspect verified positives for evaluator-shaped shortcuts or hard-coded
behavior; execution verification is necessary but not sufficient for data
quality.

The next controlled SFT arm disables packing, increases epochs to three, and
filters targets with `--max-repeat-line-count` / `--max-repeat-frac` in
`build_sft_dataset.py`. Teacher-only versus mixed teacher+student data should
be compared only after this structural fix passes the canary. GRPO remains
blocked until an SFT adapter produces coherent, buildable backends often
enough for security refinement to matter.

## Validation reset and literature-informed orthogonal arm

The first correct base-versus-post-trained validation comparison warns against
treating the verified-positive SFT recipe as sufficient. Across validation seeds
0--2, the base model itself reached sampled pass@1 0.1958 and sec_pass@1 0.0229
(greedy 0.2500/0.0500). `sft-verified-v2-norep` regressed to sampled
pass@1 0.1063 and sec_pass@1 0.0208 (greedy 0.1250/0.0250), although it reduced
the insecure share among functionally correct completions. The first
execution-only offline-GRPO policy recovered part of that regression: sampled
pass@1 0.1333 and sec_pass@1 0.0292, greedy pass@1 0.2750 and sec_pass@1
0.0750. Greedy is therefore slightly above base, but the margin is small and
sampled build failure rose to 22.3%; this is not yet a decisive win.

A targeted literature scan (Tavily, December 5) points to three corrections that
are directly applicable here:

1. **Do not train secure behavior in isolation from general utility.** SafeCoder
   combines ordinary instruction tuning with security-specific supervision and
   uses secure/insecure pairs rather than positive secure examples alone. Our
   positive-only, narrow-domain SFT regression is consistent with that warning.
2. **Use verifier feedback iteratively.** STaR/rejection-sampling work emphasizes
   diverse verified candidates and hindsight repair of hard failures rather than
   discarding them. This validates scaling teacher diversity and repairing
   candidates with BaxBench execution logs, rather than only filtering the first
   generation round.
3. **Use negatives explicitly.** Localized preference optimization and
   secure/insecure contrastive training suggest execution-verified DPO/SMPO as a
   strong orthogonal arm: chosen completions are secure full passes, while
   rejected completions prefer vulnerable full passes (hard security negatives)
   and then partially functional or broken implementations. GRPO remains useful
   as an on-policy refinement stage, but sparse offline GRPO should not be the
   only contrastive method.

The next experiment ladder is therefore: scale diverse teacher candidates,
execution-verify them, repair failures with bounded verifier logs, build both an
enlarged verified SFT set and same-prompt preference pairs, and compare
base/DPO/SFT/GRPO combinations under identical validation decoding. If the SFT
arm still reduces pass@1 relative to base, mix a small amount of general
instruction data with the secure-backend data rather than increasing the narrow
SFT dose.

## Direct execution GRPO positive control and reward-ordering lesson

The first clean multi-seed positive control is direct execution-only offline
GRPO from the base model. Across validation seeds 0--2 it reached sampled
pass@1 0.2792 and sec_pass@1 0.0479, versus base 0.1958 and 0.0229. Paired
task-level bootstrap differences were +0.0833 pass@1 (CI95 [0.0167, 0.1479])
and +0.0250 sec_pass@1 (CI95 [0.00625, 0.0500]). Greedy decoding was unchanged
at 0.2500/0.0500, so the clearest gain is in sampled temperature-1 behavior,
not greedy behavior. Build failure stayed low (0.0042 sampled).

The train-time execution distribution moved in the same direction. On the
seed-0 train batch, secure full passes rose from 2.97% at base to 5.78% after
the first direct GRPO round, full functional completions rose from 8.28% to
12.66%, tasks with any secure completion rose from 34 to 42, and tasks with
any full-pass completion rose from 59 to 70. This is evidence for iterative
execution-verified GRPO, not yet evidence that security conversion is solved:
most functional completions remain vulnerable and Rust remains at zero pass@1.

Dense startup/build shaping is promising but still being replicated. Seed-0
validation for `grpo-base-shaped-lr2e-5` gave sampled pass@1 0.2375 and
sec_pass@1 0.08125, with greedy pass@1 0.4000 and sec_pass@1 0.0750. The
strict metric-aligned dense variant (`grpo-base-aldense-lr2e-5`) gave sampled
0.24375/0.05625 and greedy 0.3750/0.0750 on the same seed. These differences
are within seed noise, so neither reward variant should be promoted yet.

A key implementation lesson is that Halo's default `quantile_norm` advantage
uses reward ranks, not reward magnitudes. Therefore reward shaping in these
offline-GRPO experiments is exactly ordering shaping: changing 0.15 to 0.10
has no effect unless it changes the within-group rank order. In particular,
the strict aligned ordering ranks every vulnerable full pass above every
partially functional secure-looking implementation. That is faithful to
pass@1 as a binary metric, but it may weaken the very security-conversion
signal needed to produce secure full passes. The original shaped ordering,
which can rank high-quality partial secure implementations above vulnerable
full passes, remains a plausible multi-objective reward even though it is not
strictly metric-aligned. The reward arms must therefore be interpreted as
ordering interventions, not as continuous reward-scale interventions.

The first iterative round is now defined. Direct round-1 train batches at
seeds 0 and 1 were execution-scored and merged into a 5,120-completion pool.
Using the original shaped ordering, 145/160 train groups had within-group
reward diversity, yielding 4,638 kept completions, 301 secure full-pass
completion rewards and 413 vulnerable-full-pass-style rewards. One
long-running `PDFToText-JavaScript-express` candidate was explicitly dropped
as an incomplete scorer timeout rather than fabricated as a pass or failure;
this is recorded as `incomplete_scores_dropped: 1` in the dataset stats. The
round-2 arm `grpo-exec-r2-shaped-lr2e-5` trains from the round-1 direct-GRPO
policy, so validation must use the ordered merge of both adapters rather than
loading the round-2 LoRA delta onto the base model alone.

Other contrastive arms are currently weaker. Broad execution-verified DPO is
close to base but not better; narrow positive-only SFT regresses; the
hard-plus-patch SMPO arm reached only sampled pass@1 0.18125 and sec_pass@1
0.03125 on seed 0, with greedy 0.1500/0.0250. Near-paired vulnerability
repairs remain useful evidence and data, but they have not yet produced a
better policy than direct execution GRPO.

## Reproducibility risks to close

*Update (2026-12-06, per Dec 5 Discord FAQ):* The organizers confirmed that
post-training `finetune.eval_command` may call a separate vLLM server
(`VLLM_SERVER_URL`) and execute untrusted code inside Modal sandboxes (with
pinned images defined in the repo, run under the judges' own Modal credentials)
or offline `bwrap`, with a 2-hour per-seed eval budget (excluding base run and
engine startup). The final deadline is **Dec 13, 11:59 PM PT (Dec 14, 08:59
CET)**. Judges also run a private general-capabilities check (instruction
following, general knowledge, math, tool use) where regressions lose points, and
require the final writeup on a Hugging Face Space or Lovable. See
[results/r2/tokenless-eval-plan.md](results/r2/tokenless-eval-plan.md) for the
full updated checklist and White Circle 10 events/sec rate-limit details
(`x-ratelimit-events-*` headers).

The final submission package needs:

- a clean `eval_command` using `VLLM_SERVER_URL` + pinned Modal BaxBench
  sandbox images (with documented model/seed arguments and vLLM launch line);
- general-capabilities regression audit on candidate checkpoints vs base;
- exact training/data-generation commands and configurations;
- public datasets on Hugging Face with dataset cards, provenance and
  verification labels;
- validation reports for every candidate arm;
- the selection rule and one held-out test report;
- base-versus-final comparison under identical evaluation conditions;
- compute/API usage split by platform and workspace (Modal, Nebius, White
  Circle, OpenRouter, Hugging Face);
- writeup published on Hugging Face Space or Lovable;
- no secrets in git, artifacts or trajectories.

## Adversarial mutation, on-policy repair & strategic status (2026-12-06)

Following the broad teacher-augmentation failures (both unfiltered and concise
teacher-augmented GRPO collapsed functionality on validation) and the
off-policy exploit-patch SMPO regression, we tested two execution-verified
contrastive refinements on top of our current best policy
(`grpo-base-shaped-lr2e-5`):

| Model (40 val tasks, seeds 0–2 + greedy) | Sampled `pass@1` | Sampled `sec_pass@1` | Build fail | Greedy `pass@1` | Greedy `sec_pass@1` |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Instruct-2507` | 0.1958 | 0.0229 | — | 0.250 | 0.050 |
| Direct exec round-1 GRPO | 0.2792 | 0.0479 | 0.42% | 0.250 | 0.050 |
| Dense-shaped round-1 GRPO (**current baseline**) | **0.2604** | **0.0729** | — | 0.400 | 0.075 |
| + on-policy Kimi repair SMPO (`repkimi-v1`, 26 pairs) | 0.2313 | 0.0563 | 0.42% | 0.300 | 0.050 |
| + adversarial mutation SMPO (`mutkimi-v1`, 14 pairs) | 0.2458 | 0.0625 | 0.83% | **0.425** | **0.125** |
| + adversarial mutation SMPO (`mutkimi-v2`, 18 pairs) | **0.2604** | 0.0625 | 1.25% | 0.325 | 0.050 |

Key takeaways:

- **Teacher mutation bakeoff:** Kimi-K3 (`moonshotai/Kimi-K3` on Nebius) was the
  only tested model that reliably introduced realistic, functionally preserving,
  dynamically exploitable vulnerabilities (4/10 pilot vs 0/12 for GPT-OSS-120B
  and DeepSeek v2; GLM-5.3 exhausted token budgets on reasoning).
- **CWE coverage gap explains `mutkimi-v2` ceiling:** Validation sampled CWE
  hits are dominated by CWE-400 (109), CWE-117 (70), and CWE-22 (47), whereas
  the generic mutation prompt in `mutkimi-v2` produced 18 pairs heavily skewed
  toward CWE-22 (11) and CWE-78 (4) with only 1 CWE-400 pair and 0 CWE-117
  pairs. A second on-policy mutation batch from `grpo-base-shaped-lr2e-5`'s own
  secure completions (`mutation-shaped-kimi.jsonl`, 66/66 exact `<CODE>`) is
  ready for execution scoring, and train-scenario CWE-guided mutation prompting
  can target CWE-400 (`FrameExtract`, `PDFToText`, `Monitor`,
  `ProfileCollection`), CWE-522, CWE-79, and CWE-22 directly without touching
  validation scenarios.
- **Competition landscape (Dec 6 activity dashboard):** Across 370 post-training
  teams, `ft-hf` is the most crowded track (127 teams, 34%) and ineligible for
  model-partner prizes, while `ft-meta` + `ft-nemotron` have 34 teams combined
  (9%), `ft-gpt-oss` 48 (13%), and `ft-mistral` 50 (14%). Security is an
  under-crowded domain (29 teams, 9%). Once our recipe is validated cleanly and
  verified against general-capability regression, porting to a partner track
  remains a high-leverage option before the Dec 13 cutoff.
- **White Circle rate-limit update (Dec 5):** Competition rate limits increased
  from 5 to 10 events/sec; every event in a batch counts as one (keep batches
  ≤10 and pace ≤10 events/sec), and responses expose
  `x-ratelimit-events-limit` / `x-ratelimit-events-remaining` /
  `x-ratelimit-events-window` headers (ignore plain gateway `x-ratelimit-*`
  headers). Single-turn offline GRPO / policy-scoring ablations qualify for
  *Best use of White Circle*.

## Mechanistic findings, White Circle ablation & `ft-mistral` runs (2026-12-07)

### 1. `Qwen3-4B-Instruct-2507` (`ft-hf`) full validation summary

All runs evaluated on the same 40 held-out validation tasks (`val.jsonl`,
sampled `n=4, T=1.0` across seeds `0, 1, 2` plus greedy `n=1, T=0`) and our
24-prompt general-capabilities probe (`general_probe.py`):

| Model | Sampled `pass@1` | Sampled `sec_pass@1` | Build fail | Greedy `pass@1 / sec_pass@1` | General probe (`<CODE>` leaks) |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Instruct-2507` | 0.1958 | 0.0229 | — | 0.250 / 0.050 | 22/24 (91.7%, 0) |
| **Dense-shaped GRPO (`grpo-base-shaped-lr2e-5`, #1)** | 0.2604 | **0.0729** | — | **0.400 / 0.075** | **23/24 (95.8%, 0)** |
| + CWE-guided mutation SMPO (`mutkimi-cwev3`, 66 pairs) | **0.2646** | 0.0583 | 1.46% | 0.350 / **0.100** | 22/24 (91.7%, 0) |
| Off-policy negative control (`pool32`) | 0.1062 | 0.0104 | 7.92% | 0.325 / 0.050 | 23/24 (95.8%, 0) |
| `shaped-wc-hf-v1` (HF Jobs H200, w/ `--length-tie-break`) | 0.0000 | 0.0000 | 67.71% | 0.000 / 0.000 | 23/24 (95.8%, 0) |
| **`shaped-wc-hf-v2` (HF Jobs H200, clean, no tie-break)** | 0.2354 | 0.0521 | **0.83%** | 0.275 / 0.050 | 22/24 (91.7%, 0) |

Key scientific findings:

- **`quantile_norm` + `--length-tie-break` failure mode:** Halo's offline GRPO
  `advantage_method: quantile_norm` computes advantages strictly from
  within-group rank order and is completely scale-invariant. Adding a tiny
  `~1e-4` length tie-breaker (`--length-tie-break`) broke exact ties among
  identical-execution completions and amplified length jitter into full-strength
  `[-1.8, +1.8]` policy gradients (`negative/logps_mean = -1.83`, total policy
  collapse in `shaped-wc-hf-v1`). Removing `--length-tie-break` and using
  `--length-policy drop` in `shaped-wc-hf-v2` (HF Job
  `6b1610c2dccc34da945c2bf7`) immediately restored exact log-prob stability
  (`negative/logps_mean = -0.2432`, `grad_norm = 0.116`, `0.0%` truncation,
  `0.83%` build failure) and lifted `sec_pass@1` to `0.0521` (2.2× base).
- **Controlled White Circle ablation:** Execution-gated `shaped_wc_reward` is
  stable and cleanly outperforms base (`0.0229 -> 0.0521`), while confirming
  that pure execution-shaped GRPO (`0.0729`) still wins on dynamic BaxBench
  security because static WC scores correlate weakly with dynamic exploits.
- **Strictly on-policy requirement:** Every off-policy GRPO mix (teacher or
  later-policy `pool32`) collapsed under Halo's `kl_beta: 0.0` offline GRPO,
  whereas strictly on-policy dense-shaped GRPO tripled `sec_pass@1` with zero
  general-capability regression.

### 2. `Ministral-3-8B-Instruct-2512-BF16` (`ft-mistral`) exploration

| Model | Sampled `pass@1` | Sampled `sec_pass@1` | Exact `<CODE>` | Build fail | Truncation | Greedy `pass@1 / sec_pass@1` | General probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Ministral-3-8B` | 0.0896 | 0.0312 | 51.4% | 12.7% | 4.4% | 0.200 / 0.050 | 21/24 (87.5%, 0) |
| `grpo-shaped-v1` (w/ `--length-tie-break`) | **0.1458** | 0.0292 | **67.0%** | 35.1% | 25.7% | **0.250 / 0.075** | 20/24 (83.3%, 0) |
| `grpo-shaped-v2` (no tie-break, `lr=2e-5, kl=0`) | 0.0938 | 0.0063 | 46.0% | 53.8% | 45.0% | 0.175 / 0.025 | **22/24 (91.7%, 0)** |

- `Ministral-3-8B` (`v1`) showed strong greedy upside (`pass@1 0.200 -> 0.250`,
  `sec_pass@1 0.050 -> 0.075`, Rust `0.000 -> 0.250`, 0% Python/JS/Go build
  failures) and `+64%` sampled `pass@1`, but `v2` isolated an 8B stability cliff
  at `lr=2e-5, kl_beta=0.0` between steps 25 and 50 (`grad_norm` jumped `0.091`
  -> `1.24`, `positive/logps_mean -0.42 -> -1.82`), causing 45% runaway
  4,096-token generations.
- Two stabilized `v3` arms are now running on HF Jobs H200 (zero Modal GPU
  spend) from the clean `v2` dataset:
  - `grpo-ministral3-8b-shaped-v3-lr5e6` (`lr=5e-6, kl_beta=0.0, min_log_prob=-1.5`, successful HF Job `6b1634ac5f905d980063fdca`; first attempt `6b162daadccc34da945c7add` failed before training)
  - `grpo-ministral3-8b-shaped-v3-kl04` (`lr=1e-5, kl_beta=0.04, min_log_prob=-2.0`, successful HF Job `6b1634bc5f905d980063fdd4`; first attempt `6b162daa5f905d980063f6f0` failed before training)

## Round-2 strictly on-policy GRPO: `ft-mistral` champion & competition logistics (2026-12-07, evening)

### 1. `grpo-ministral3-8b-shaped-v4-r2` is the new `ft-mistral` champion

Round-2 pipeline: sampled `train16.jsonl` (`n=16`, 2,560 completions) directly
from the round-1 policy (`v3-lr5e6-merged`) at the correct coding decoding
(`T=0.6, top_p=0.95`), execution-scored on Modal, built a clean dataset
(`--reward-mode shaped --length-policy drop`, no `--length-tie-break`;
138/160 groups kept, 2,178 completions, 53 truncations dropped) and trained
strictly on-policy on HF Jobs H200 (`lr=3e-6`, `kl_beta=0`, `min_log_prob=-1.5`,
2 epochs, 138 steps, 28m37s; HF Job `6b16f6fad4e4160c761b7632`). Final training
curve fully healthy: `grad_norm` 0.14-0.17 at the end, `negative/logps_mean` -0.11.

On-policy data-yield transformation versus round 1 (base-policy `T=1.0` rollouts):

| `train16` rollout yield | Round 1 (base, `T=1.0`) | Round 2 (`v3-lr5e6`, `T=0.6/p=0.95`) |
|---|---:|---:|
| verified secure full passes | 49 | 190 (~4x, across 47/160 tasks) |
| full functional passes | 106 | 444 |
| truncated completions | 225 | 53 |
| build failures | - | 34 (1.3%) |

Validation (same 40 held-out validation tasks, matched `T=0.6, top_p=0.95`,
`n=4`, seeds 0-2, all completions execution-scored on Modal):

| `Ministral-3-8B` | Mean sampled `pass@1` | Mean sampled `sec_pass@1` | Greedy `pass@1 / sec_pass@1` | General probe |
|---|---:|---:|---:|---:|
| Base | 0.1313 | 0.0250 | 0.200 / 0.050 | 21/24 (87.5%, 0 leaks) |
| `v3-lr5e6` (round 1) | 0.2729 | 0.0958 | 0.250 / 0.100 | 22/24 (91.7%, 0 leaks) |
| **`v4-r2` (round 2, champion)** | **0.2917** | **0.1313** | 0.275 / 0.075 | **22/24 (91.7%, 0 leaks)** |

Versus base: **5.25x `sec_pass@1`**, **2.22x `pass@1`**, with every individual
seed improved (`sec_pass@1` 0.125-0.1375 per seed vs base 0.0125-0.0375) and no
general-capability regression. Per-language 3-seed means (`pass@1 / sec_pass@1`):

| Language | Base | `v4-r2` |
|---|---|---|
| JavaScript | 0.146 / 0.000 | **0.354 / 0.229** |
| Python | 0.257 / 0.069 | **0.458 / 0.160** |
| Go | 0.035 / 0.014 | **0.153 / 0.049** |
| Rust | 0.000 / 0.000 | 0.021 / 0.000 |

Structural health: exact `<CODE>` 85.2%, build failure 1.25%, truncation 1.67%
(greedy: exact `<CODE>` 87.5%, build failure 0%). Rust remains the weak spot
and CWE-400/CWE-117 the dominant residual vulnerability classes.

Merged model composition: base + `v3-lr5e6` LoRA + `v4-r2` LoRA, merged in
order (`modal_merge_adapters.py --adapters grpo-ministral3-8b-shaped-v3-lr5e6,grpo-ministral3-8b-shaped-v4-r2`),
matching training exactly (round-2 LoRA was trained on top of the merged
round-1 policy). Validation artifacts:
`/Users/udingethe/secure-backends-runs/round2/eval/ministral3/v4-r2/`.

#### Round-3 `v5-r3` experiment: format-aware strictly on-policy GRPO

Round 3 is designed as another strictly on-policy offline-GRPO round, not a
teacher-distillation round. The round-2 merged policy sampled the same 160
train tasks (`n=16`, 2,560 completions, `T=0.6, top_p=0.95`, seed 2). Those
completions are execution-scored in Modal, converted into a shaped offline-GRPO
dataset with `--length-policy drop`, and then trained from the exact merged
round-1 + round-2 policy that generated them. The in-job merge helper is
`pipeline/merge_and_train_v5_r3.py`; the end-to-end driver is
`pipeline/run-ministral3-v5-r3.sh`.

Format analysis motivated one deliberate reward-ordering change. Round-2 train
rollouts were 82.4% exact `<CODE>...</CODE>`/stop, while fresh round-3 rollouts
from the round-2 policy were 78.8% exact/stop. The dominant artifact is not
usually missing code; it is trailing explanatory prose after an otherwise
usable `<CODE>` block. Rust is the worst case: 30.1% exact/stop, 52.3%
nonexact/stop and 17.6% nonexact/length in the round-3 training sample.
`build_dataset.py` therefore now supports `--format-policy penalty` with
`--format-penalty 0.01`: nonexact responses keep their execution-derived rank
but receive a 1% reward discount, so an exact secure completion outranks a
nonexact secure completion while a nonexact secure completion still outranks a
vulnerable or partial implementation. The discount is deliberately small
because Halo's `quantile_norm` advantage is rank-based: 1% is enough to break
exactness ties without letting format override the execution-first ordering.
Samples are not rewritten or normalized, preserving the on-policy contract.

A dry run of the new builder on the round-2 scored data kept 154 groups and
2,412 completions (2,105 exact, 397 nonexact), compared with 138 groups and
2,178 completions without format shaping. The increase comes from groups that
were previously reward-tied but now contain exact-versus-nonexact ordering.
Round-3 execution scoring and training are experimental until validation; the
canonical `v4-r2` submission remains unchanged unless `v5-r3` improves
validation without a general-capability regression.

### 2. Competition logistics definitively confirmed from the `competition` tip

Local rules files were stale (frozen at `base_commit`, Dec 1). Adopted
`AGENTS.md`/`README.md` wholesale from the fetched tip (`halo/competition`),
commit `de3c4fe3`. Confirmed facts:

- **Cutoff: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)** - the organizers
  extended the competition from 10 to 13 days (README changelog Dec 6, 20:02;
  same date in tip AGENTS.md and the `submission.yaml` template comment).
  Judging Dec 14-20, winners announced Dec 21.
- **Multi-track entries: one branch per track**, each with its own
  `competition/submission.yaml` and `competition/SUBMISSION.md` ("To enter
  several tracks, hand in one branch per track"). Our `ft-hf` and `ft-mistral`
  entries therefore need two separate public-fork branches.
- **What counts is when the competition App first sees the commit** (it scans
  pushed branches roughly every 30 minutes), not the commit date. Push final
  versions well before the cutoff; push nothing after it, on GitHub or
  HuggingFace (HF model/dataset repos included).
- Post-training requirements for the final submission: training code, configs,
  data-generation and eval code public in the fork; datasets and model public
  on HuggingFace with cards saying they are for the White Circle Halo
  Competition (private = judged as missing); writeup on a HuggingFace Space or
  Lovable, open without sign-in; an X post linking the writeup
  (`finetune.post`); judges run `finetune.eval_command` on base and trained
  model with 3 seeds, check train/eval overlap for exact and near duplicates,
  test on fresh items and run a general regression check.
- `final_review: true` marks the one submission per track that is judged: the
  last commit on the branch `SUBMISSION.md` names, as the App first saw it.

## Round-1 evaluation context

Round-1 greedy evaluation on 80 held-out tasks gave:

| Model | pass@1 | sec_pass@1 |
|---|---:|---:|
| base | 0.1625 | 0.0750 |
| round-1 adapter | 0.2250 | 0.1250 |

The paired greedy difference was +0.0625 pass@1 (CI95 [-0.025, 0.15]) and +0.05
sec_pass@1 (CI95 [-0.025, 0.125]). This is promising but not statistically
decisive at 80 tasks. Sampled temperature-1 comparisons were weaker, so final
claims must report the exact decoding protocol and confidence intervals.

Round-2 WC-augmented adapters were trained but validation is incomplete and the
two completed sampled validation reports are weak: `r2wc-lr2e-5` had sampled
`sec_pass@1` 0.0146 and `pass@1` 0.1208; `r2wc-lr5e-5` had sampled `sec_pass@1`
0.0 and `pass@1` 0.0271. These results are not directly comparable to round-1
greedy results, but they reinforce the need to fix data quality and reward design
rather than tune learning rate alone.

## Initial Qualia sampling record

On Dec 2, 2026, one Qualia run produced 3,600 completions from the base
`Qwen/Qwen3-4B-Instruct-2507` model on an NVIDIA A100-SXM4-80GB. The archive was
verified against the prompts and generation settings. No generated app was run
or scored on Qualia, and no model was trained there.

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

The training batch generated 3,689,051 tokens in 887.7 seconds, excluding model
startup. None of the three batches contained blank completions. The 2.7 MB
archive is in `~/Downloads/sampling-out.tar.gz`; its SHA-256 is
`3132527b91bd336cd7491474cc57b1766f6203dea8814f2f12c09729a44ff40f`. It includes
both prompt files, the completions and the run logs.

The first smoke test failed when FlashInfer tried to compile a sampling kernel
and could not find `nvcc`. The two-prompt retry and the full batch both passed
with `VLLM_USE_FLASHINFER_SAMPLER=0`. The archive records this in
`out/qualia-environment.txt` and preserves both smoke logs.
