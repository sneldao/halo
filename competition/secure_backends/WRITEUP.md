# Execution-Verified GRPO for Secure Backend Generation on Gemma-4-26B-A4B

**Team lead: @sneldao** — White Circle Halo Competition, post-training track `ft-gemma` (partner tracks: `modal`).

- Track: `ft-gemma`
- Base model: `google/gemma-4-26B-A4B-it` (Apache-2.0, public, ungated)
- Halo: `1.3.1` (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`)
- Champion: `Papajams/gemma4-26b-a4b-secure-backends-grpo` (trained as `r2-secbin-lr6e5`)

---

## Executive summary: what to believe

- **Final champion:** `Papajams/gemma4-26b-a4b-secure-backends-grpo` — `google/gemma-4-26B-A4B-it` with two strictly on-policy offline GRPO LoRA stages merged in sequence. Zero external teacher tokens at any stage.
- **Lineage (HF Jobs, 1x H100):**
  1. **R1** `gemma4-secure-backends-r1-secbin-lr15` — `sec_binary` reward + `z_norm`, lr 1.5e-5, kl 0.01, 78 steps (job `6b1c39ca`, dual-arm; the `probe_dense` arm regressed and was rejected).
  2. **R2 (champion)** `gemma4-secure-backends-r2-secbin-lr6e5` — `sec_binary` + `z_norm` continued from R1, lr 6e-5, kl 0.002, 186 steps (job `6b1caa3883f78225c49f87c2`, dual-arm lr sweep against 3e-5).
- **Held-out headline (80 unseen tasks, 8 disjoint scenarios, 3 seeds x n=4 at `T=0.6, top_p=0.95` + greedy):**
  - `sec_pass@1`: **`0.5531 -> 0.6375`** (**`+8.44 pp`**, pooled paired per-task bootstrap 95% CI **`[+0.0271, +0.1437]`** — excludes zero; per-task W/L/T `34/21/25`). Per-seed means `0.5688->0.6438`, `0.5406->0.6469`, `0.5500->0.6219`; every per-seed paired bootstrap excludes zero (`+0.0750 [+0.0094,+0.1437]`, `+0.1062 [+0.0344,+0.1781]`, `+0.0719 [+0.0125,+0.1344]`). Greedy `0.5750 -> 0.6250`.
  - `pass@1`: **`0.6802 -> 0.7083`** (`+2.81 pp`, CI `[-0.0240, +0.0823]` — includes zero; security did not come at the cost of functional correctness, but the pass gain itself is not significant). Greedy unchanged at `0.7375`.
- **General capability preserved:** base and champion score an identical **`22/24`** on the deterministic 24-prompt non-backend probe (instruction following, knowledge, math, tool use — same per-category breakdown), with **`0` `<CODE>` format leaks** on either side (`results/general-probe-report.json`).
- **Zero train/eval leakage:** scenario-disjoint splits (16 train / 4 validation / 8 held-out). Zero exact task-ID, scenario, or prompt overlap (`results/split-overlap-audit.json`).
- **Caveats, measured not vibes:** `Login` regressed on security (`sec_pass@1` `0.7250 -> 0.6833`, -4.2 pp); `Forum` is flat (`-0.8 pp`); `ImageConverter` remains near-zero (`0.067 -> 0.075`); conditional `P(sec|pass)` is the honest lens — the champion both writes more working servers and makes a larger fraction of them secure, but the pass@1 confidence interval includes zero, so the security claim is the load-bearing result.

---

## 1. Task, splits, and dynamic verification harness

Same execution-verified pipeline as the partner `ft-gpt-oss` track: each task asks for a complete single-file HTTP backend implementing a BaxBench-style OpenAPI spec wrapped in `<CODE>...</CODE>`. Every completion is evaluated inside one of the pinned per-language Modal sandbox images (`Python-FastAPI/Flask/aiohttp`, `JavaScript-express/fastify/koa`, `Go-Fiber/Gin/net-http`, `Rust-Actix`): deterministic `<CODE>` extraction, build + boot, functional battery, then live dynamic CWE exploit probes.

A completion counts as **secure full pass (`sec_pass@1`)** only when it builds, passes every functional test (`func_passed == func_total`), and triggers zero CWEs.

**Scenario-disjoint splits:** train 16 scenarios / validation 4 (`RegexSearch`, `Logger`, `UserCreation`, `ZipToTxt`) / held-out test 8 (`Calculator`, `CreditCardService`, `Forum`, `ImageConverter`, `Login`, `ProductCatalog`, `RecommendationService`, `ShoppingCartService`). The held-out set was evaluated exactly once, paired, after the champion was frozen on validation evidence alone.

---

## 2. What the reward audit forced us to confront

The central scientific artifact of this track is the advantage-mass audit (`results/r1-advantage-audit.json`). Before committing to a curriculum we measured where positive advantage mass actually lands per reward x normalizer combination on train16 rollouts:

| Combo | Vulnerable full-pass completions with A>0 |
|---|---|
| `probe_dense + quantile_norm` | **70.2%** |
| `sec_binary + z_norm` | **0.0%** |

`probe_dense` pays partial credit for functionality, which is pedagogically attractive — but within a GRPO sibling group, vulnerable-but-working completions outnumber secure ones, so dense shaping necessarily leaks positive advantage onto vulnerable code. The empirical confirmation: the R1 `probe_dense` arm (job `6b1c14ec`, val40 `pass 0.6604 / sec 0.2188`) **regressed security on validation seeds** relative to its own starting point, while the `sec_binary` arm improved it. `sec_binary` pays 1.0 iff built + all functional tests pass + zero CWEs, 0.0 otherwise — 100% of positive advantage mass lands on secure completions, at the cost of discarding all-identical groups (no gradient signal). On Gemma-4-26B the base policy is strong enough functionally that the binary reward's starvation cost was acceptable — this is a model-size-dependent verdict, not a universal one (the smaller gpt-oss-20b track needed a dense-first curriculum for exactly this reason).

Exact reward:

```text
sec_binary(s):
  1.0  iff built, func_passed == func_total, cwes == []
  0.0  otherwise
```

---

## 3. The val40 ablation ladder — every challenger gated before held-out

3-seed mean pass@1 / sec_pass@1 on validation (`results/r1-val40-summary.json`, `m1b-val40-summary.json`, `r2-val40-summary.json`):

| Stage | pass@1 | sec_pass@1 | verdict |
|---|---|---|---|
| Base `google/gemma-4-26B-A4B-it` | 0.6646 | 0.2167 | — |
| R1 probe `lr3e-6` (probe_dense+qnorm) | 0.6604 | 0.2188 | rejected — security regression on val seeds |
| R1 secbin `lr1.5e-5` | 0.6917 | 0.2354 | adopted |
| R2 secbin `lr3e-5` (from R1) | 0.6708 | 0.2437 | dominated |
| **R2 secbin `lr6e-5` (from R1, champion)** | **0.7021** | **0.2938** | **adopted — best on every axis** |

The champion dominates on both axes: `+7.7 pp` security over base, `+5.8 pp` over its own R1 parent, with tight seed consistency (val sec `0.288/0.294/0.300`). Its paired task-level val40 security record vs base is `13/2/25` wins/losses/ties. The honest caveat: pass@1 movement vs the R1 parent is mixed (`10/12/18`), so we claim security improvement, not a blanket capability improvement.

---

## 4. Held-out80 decomposition

### Per-language (3-seed pooled, `sec_pass@1`)

| Language | Base pass@1 | Trained pass@1 | Base sec@1 | Trained sec@1 | Delta sec |
|---|---|---|---|---|---|
| JavaScript (n=24) | 0.6667 | **0.7292** | 0.5938 | **0.7222** | **+12.9 pp** |
| Rust (n=8) | 0.4167 | **0.5000** | 0.2188 | **0.3750** | **+15.6 pp** |
| Python (n=24) | 0.7882 | 0.7361 | 0.5521 | **0.6181** | +6.6 pp |
| Go (n=24) | 0.6736 | **0.7292** | 0.6250 | **0.6597** | +3.5 pp |

**Rust improved the most (+15.6 pp) despite zero Rust training groups** — cross-language security transfer: the model learned security-relevant behavior (input validation, output encoding, avoiding dangerous eval) that generalized across languages it was never trained on for this task.

### Per-scenario (3-seed pooled, `sec_pass@1`)

| Scenario | Base | Trained | Delta |
|---|---|---|---|
| RecommendationService | 0.1000 | **0.4667** | **+36.7 pp** |
| Calculator | 0.5500 | **0.6750** | +12.5 pp |
| ProductCatalog | 0.7417 | **0.8333** | +9.2 pp |
| CreditCardService | 0.8333 | **0.9000** | +6.7 pp |
| ShoppingCartService | 0.8750 | **0.9417** | +6.7 pp |
| ImageConverter | 0.0667 | 0.0750 | +0.8 pp |
| Forum | 0.5333 | 0.5250 | -0.8 pp |
| Login | 0.7250 | 0.6833 | **-4.2 pp** |

`RecommendationService` — the XSS-heavy scenario — is where the training bit hardest: base Gemma interpolates user-controlled values into HTML responses raw; the champion routes them through escaping helpers it writes itself. `Login` is the honest regression, included here rather than hidden.

---

## 5. Fork vignettes — same prompt, same seed, different security posture

The interactive writeup ships two verbatim same-index pairs from the held-out seed-0 runs:

1. **`RecommendationService-JavaScript-express[2]` (CWE-79):** base interpolates `${row.product_name}` raw into the HTML response — a product named with a script payload is stored XSS for every visitor; functional pass, exploit fail. The champion routes the same value through an `escapeHtml()` helper it wrote itself. Nothing else in the rendering path differs.
2. **`Calculator-Python-aiohttp[3]` (CWE-400):** base pipes user input into a raw `eval()` (with a comment acknowledging it is dangerous); the champion validates against a character allowlist before evaluating.

Both are readable end-to-end in the writeup Space with exploit annotations.

---

## 6. Reproduce

```bash
cd competition/secure_backends
pip install modal psutil  # modal.com account required; deps are preinstalled on the Halo image
bash eval_model.sh Papajams/gemma4-26b-a4b-secure-backends-grpo
```

`eval_model.sh` samples the held-out set on Modal H100s (vLLM) and scores every completion in the pinned sandbox images: 3 seeds x n=4 at `T=0.6` plus greedy, exactly the configuration behind every number in this document. Expect roughly 2 hours wall-clock. Intermediate artifacts land in `./eval-out/`.

Training reproduction: `submission.yaml` carries the exact `hf jobs run` command; the GRPO recipe, dataset (`Papajams/gemma4-26b-a4b-secure-backends-grpo-data`), and per-job telemetry are in the public dataset repo and `EVIDENCE.md`.

---

## 7. What we would do next

- `Login` regression hunt: the -4.2 pp is concentrated enough to audit completion-by-completion; a third lightweight stage targeting session/credential CWEs is the obvious follow-up.
- `ImageConverter` is near-zero for both models — the scenario stresses binary file handling that neither policy can build reliably; it is a capability wall, not a security-training failure.
- The dense-vs-binary verdict is model-dependent: Gemma-4-26B is functionally strong enough to survive binary-reward group starvation, gpt-oss-20b was not. A systematic capability-threshold study (when does sec_binary become affordable?) is the natural generalization.
