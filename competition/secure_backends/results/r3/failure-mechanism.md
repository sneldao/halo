# Round-3 failure-concentration and mechanism analysis

Written after the completed controls, before train20 adoption decisions.

## Completed validation matrix

Validation protocol: 40 validation tasks, n=4, seeds 0-2, T=0.6/top_p=0.95;
the format numbers are the corresponding sampled wrapper/truncation shares.

| candidate | pass@1 | sec_pass@1 | exact wrappers | length finish | decision |
|---|---:|---:|---:|---:|---|
| round-2 champion | 0.2917 | 0.13125 | 0.8521 | 0.0167 | champion |
| weak format penalty | 0.2229 | 0.0875 | 0.7688 | 0.1417 | reject |
| strict format-bottom | about 0.169 seed0 | about 0.044 seed0 | 0.669 seed0 | 0.263 seed0 | reject |
| r3pure | 0.2792 | 0.1000 | about 0.754 | about 0.046 | reject |
| r3exactfilter | 0.2833 | 0.0979 | about 0.848 | about 0.031 | reject |
| r3rustrepair | 0.2667 | 0.1083 | about 0.787 | about 0.052 | reject |

## Where the regression is concentrated

The clearest control comparison is per language:

| candidate | Go pass / sec | JS pass / sec | Python pass / sec | Rust pass / sec |
|---|---:|---:|---:|---:|
| r3pure | 0.167 / 0.021 | 0.292 / 0.153 | 0.465 / 0.160 | 0.021 / 0 |
| r3exactfilter | 0.132 / 0 | 0.403 / 0.194 | 0.403 / 0.132 | 0.021 / 0 |
| r3rustrepair | 0.118 / 0 | 0.368 / 0.215 | 0.403 / 0.146 | 0 / 0 |

The round-3 variants are not uniformly worse. Python and especially JavaScript
often look healthy or improved. The aggregate regression is dominated by:

1. **Go collapse**: r3exactfilter has zero sampled secure Go passes; r3pure has
   only 2.1%; rustrepair has zero. Since Go is 30% of validation tasks, this
   erases gains elsewhere.
2. **Rust remains a hard capability floor**: all round-3 variants stay at or
   near zero. Compiler-repair augmentation improved training-pool reward
   diversity but did not transfer to one-shot Rust generation.
3. **Format degradation is real but not sufficient to explain the regression**:
   r3exactfilter restored exact wrappers to approximately the round-2 level
   (0.848 vs 0.852), yet aggregate security still fell to 0.098. Format was
   therefore a visible correlated failure mode, not the main causal bottleneck.

## Mechanism interpretation

1. **Sequence-level offline GRPO credit assignment is blunt.** A completion is
   one sequence even though it contains independent decisions: wrapper choice,
   imports, server setup, endpoint logic, validation, error handling, and
   exploit resistance. Reward-shaping or bottom-ranking a mostly correct file
   because it has trailing prose penalizes the correct code prefix as well.
   The strict-bottom collapse makes this visible.

2. **Filtering is safer than adversarial shaping, but filtering does not create
   missing capability.** Dropping malformed rows preserves format better than
   penalizing them, yet it cannot supply secure Go/Rust behavior that the
   policy does not already produce with adequate diversity.

3. **Reward sparsity differs by language.** Python and JavaScript produce
   enough buildable/functionally correct samples for GRPO to amplify useful
   differences. Rust often has too few compile successes; Go may compile or run
   but lacks enough secure-positive contrast. More iterations on the same
   16-scenario distribution amplify what is already measurable and may neglect
   or damage sparse lanes.

4. **Greedy and sampled behavior diverge.** Some rejected candidates looked
   acceptable greedily while regressing under the actual sampled validation
   distribution. The adoption gate correctly uses sampled generations because
   competition evaluation samples are stochastic, not greedy-only.

5. **Iterative offline GRPO on the same distribution is not a free lunch.**
   Round 2 improved substantially over round 1, but every round-3 control
   regressed. This does not prove iterative RL is exhausted in general; it does
   show that repeating the same 16-scenario offline loop without changing the
   data distribution or mechanism is not justified.

## Implication for the remaining upside lane

The strongest remaining mechanism-motivated lever is **data scale and scenario
coverage**, not yet another reward-shape variant. Validation scenarios are not
competition test scenarios; after method selection, standard practice is to
use them for final training while keeping the held-out test split untouched.
The train20 lane tests exactly that hypothesis with cross-validation before
any final adoption decision.

Non-goals for the remaining time:

- no more sequence-level format penalty/bottom variants;
- no compiler-repair adoption without a clean one-shot validation win;
- no round-4 iterative loop on the same 16 scenarios;
- no static-policy reward substitution merely because competitors use it.
