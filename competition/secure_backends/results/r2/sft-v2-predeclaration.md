# SFT v2 pre-declaration

Run: `sft-verified-v2-norep`, launched before inspecting any canary or validation outputs.

Recipe: 129 execution-verified secure positive rows covering 70 train tasks, filtered with `--max-repeat-line-count 6 --max-repeat-frac 0.2`; LoRA SFT; packing disabled; 3 epochs; LR 5e-5.

Structural predictions:

1. Mean nontrivial duplicate-line count in greedy canary generations will be materially lower than `sft-verified-v1` greedy validation (about 460 raw duplicate lines/completion).
2. Greedy canary build failure will be below 50%; if not, this SFT formulation is killed rather than tuned.
3. At least one greedy canary backend will fully pass its functional tests.
4. Validation/sec_pass claims will not be made from a single canary draw; full validation requires separate scoring.

This arm tests only whether repetition filtering plus unpacked SFT fixes the output-contract failure. It does not yet test teacher-only versus mixed provenance or GRPO.
