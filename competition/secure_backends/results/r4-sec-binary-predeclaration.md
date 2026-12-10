# Predeclaration: Stage-2 Security-Only GRPO (`sec-binary` + `z_norm`)

Written before training, 2026-12-10 UTC.

## Mechanism motivation

Cross-validating `train18` (`shaped_reward` + `quantile_norm`, jobs `6b1a49e3521aa6716e068bcd` and `6b1a49e827757469b971f292`) revealed why **all four** post-Round-2 runs (`r3pure`, `r3exactfilter`, `r3rustrepair`, and `train18`) improved or preserved `pass@1` (`0.2917 -> 0.3125` in `train18`) while consistently regressing `sec_pass@1` (`0.1313 -> 0.1042`, Go `0.049 -> 0.007`):

Auditing the exact `quantile_norm` advantages on the `train18` Fold A dataset (`144` groups, `1,978` completions):
- **90.3% of vulnerable full-pass completions (`260/288`) received POSITIVE advantage** (mean `+0.593`, vs `+0.731` for secure).
- Vulnerable-only groups (`51`, zero secure completions) outnumbered groups with any secure completion (`48`).
- Total positive gradient mass pushed onto **vulnerable** code (`+170.9`) **exceeded** total positive gradient mass pushed onto **secure** code (`+160.8`) — and in JavaScript (`+84.8` vs `+43.1`) and Go (`+46.4` vs `+35.8`), the model received more positive gradient for vulnerable implementations than secure ones.

Why it happened: `shaped_reward` gives vulnerable full passes `0.55` vs `0.05-0.10` for broken servers. Under rank-only `quantile_norm`, once functional pass rates rise in Round 2, vulnerable servers sit above the group median and receive near-maximal positive policy gradient.

## Experiment design

Reuse the **exact same already-scored `train20` rollouts** (`3,200` completions from the Round-2 champion; zero new sampling, zero new rescoring) and change only the diagnosed mechanism:
- Reward mode: `--reward-mode sec-binary` (`1.0` if built + all functional tests pass + zero CWEs; `0.0` otherwise). Vulnerable and broken completions are tied at `0.0` so the policy cannot reward-hack by breaking compilation, and vulnerable-only groups have zero variance and are dropped.
- Advantage method: `advantage_method: z_norm` (exact zero-sum group advantages: `100%` of positive advantage goes to verified secure completions; `0.0%` of vulnerable completions receive positive advantage; mean vulnerable advantage `-0.44`).
- Same format/length hygiene (`--length-policy drop --format-policy drop`), same Round-2 starting checkpoint (`/tmp/v4-r2-merged`), same LoRA (`r=64, alpha=128`), `loss_type: dapo`, `lr: 3.0e-6`, `kl_beta: 0.0`, `min_log_prob: -1.5`, 2 epochs (~45–52 steps).

Cross-validated folds (identical split boundaries to `train18`):
- Fold A (`48` groups, `722` completions) → validates on `UserCreation + ZipToTxt` (20 tasks).
- Fold B (`55` groups, `826` completions) → validates on `Logger + RegexSearch` (20 tasks).

## Stage-1 adoption gate (before any all-20 final training)

Pooled 40-task CV relative to Round 2 (`pass@1 = 0.2917`, `sec_pass@1 = 0.1313`, exact `0.8521`, trunc `0.0167`):
- Pooled `sec_pass@1` materially above `0.1313` (target `>= 0.155`, and Fold A `sec_pass@1 > 0.2625` without collapsing Go);
- No material `pass@1` regression (`>= 0.280`);
- Exact wrapper share `>= 0.80`, length truncation `<= 0.05`, build failure `<= 0.03`;
- General capability probe `>= 22/24` with `0` `<CODE>` leaks.

If the Stage-1 gate fails, stop model training permanently and retain Round 2 as the final champion. If it passes, train one `all-20` `sec-binary + z_norm` model and run the single held-out paired comparison.
