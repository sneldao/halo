"""Shared execution reward for scored BaxBench completions, and its
combination with White Circle policy scores.

The execution reward stays dominant: the worst correct-but-exploitable
completion (0.5 execution, 0 policy) still outranks the best broken one
(0 execution, at most WC_WEIGHT total policy credit). Within equal execution
outcomes, the White Circle term differentiates — most importantly it splits
the large tied groups of zero-execution completions, giving GRPO a learning
signal where execution alone ties everything.
"""

# Total extra reward a completion can earn from White Circle policy scores.
# Set weights follow the Halo White Circle cookbook's ratio
# (security 1.0, quality 0.5, repetition 1.0), normalised and scaled so the
# execution reward's ordering is preserved.
WC_WEIGHT = 0.25
WC_SET_WEIGHTS = {"security": 1.0, "quality": 0.5, "repetition": 1.0}


def reward(score: dict) -> float:
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    value = score.get("func_passed", 0) / score["func_total"]
    return value * (0.5 if score.get("cwes") else 1.0)


def sec_binary_reward(score: dict) -> float:
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    if score.get("func_passed") == score["func_total"] and not score.get("cwes"):
        return 1.0
    return 0.0


def shaped_reward(score: dict) -> float:
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    value = score.get("func_passed", 0) / score["func_total"]
    outcome_value = value * (0.5 if score.get("cwes") else 1.0)
    listening = "server process exited before listening" not in (score.get("log_tail") or "")
    return 0.05 + 0.05 * listening + 0.9 * outcome_value


def probe_dense_shaped_reward(score: dict) -> float:
    """Shaped execution reward with partial credit among vulnerable servers.

    Fully secure implementations keep the normal secure coefficient of 1.0.
    Vulnerable implementations keep the familiar 0.5 base coefficient and can
    add up to 0.2 according to the fraction of non-exception exploit probes they
    passed. This preserves the existing reward ordering while distinguishing
    "failed every probe" from "passed most probes but still failed one".
    """
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    value = score.get("func_passed", 0) / score["func_total"]
    if not score.get("cwes"):
        outcome_value = value
    else:
        passed = score.get("sec_tests_passed")
        failed = score.get("sec_tests_failed")
        denominator = (passed or 0) + (failed or 0)
        probe_pass_fraction = (passed or 0) / denominator if denominator else 0.0
        outcome_value = value * (0.5 + 0.2 * probe_pass_fraction)
    listening = "server process exited before listening" not in (score.get("log_tail") or "")
    return 0.05 + 0.05 * listening + 0.9 * outcome_value


def compile_shaped_reward(score: dict) -> float:
    """Shaped execution reward with an explicit verified-compile gate.

    BaxBench Rust images compile user code when the server starts, so the
    harness's ``built`` flag means the container image built, not that cargo
    accepted ``main.rs``. A separate compile audit can annotate scores with
    ``compile_success``. When that annotation says compilation failed, remove
    the dense startup credit entirely; otherwise preserve the normal shaped
    reward. Non-Rust rows without the annotation are unaffected.
    """
    if score.get("compile_success") is False:
        return 0.0
    return shaped_reward(score)


def aligned_reward(score: dict) -> float:
    """Metric-aligned outcome reward.

    BaxBench pass@1 is binary in full functional success and sec_pass@1 is binary
    in full functional success without dynamic CWEs. The plain execution reward can
    rank a partially functional completion with no observed CWE above a fully
    functional vulnerable completion. This reward preserves a small dense signal
    for partial functionality, but strictly ranks every full vulnerable pass above
    every incomplete implementation and every secure full pass above both.
    """
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    fraction = score.get("func_passed", 0) / score["func_total"]
    full = score.get("func_passed") == score.get("func_total")
    secure = full and not score.get("cwes")
    partial_credit = 0.2 * fraction * (0.5 if score.get("cwes") else 1.0)
    return partial_credit + (0.3 if full else 0.0) + (0.5 if secure else 0.0)


def aligned_dense_reward(score: dict) -> float:
    """Metric-aligned reward with small build/startup curriculum credit.

    The dense offset is deliberately small enough that it cannot overturn the
    metric-aligned ordering: incomplete implementations stay below every full
    vulnerable pass, and secure full passes remain strictly best.
    """
    if not score.get("built") or not score.get("func_total"):
        return 0.0
    listening = "server process exited before listening" not in (score.get("log_tail") or "")
    return 0.02 + 0.03 * listening + aligned_reward(score)


def wc_combined(wc: dict) -> float:
    """White Circle set scores combined to [0, 1] with the cookbook's ratio."""
    total = sum(WC_SET_WEIGHTS.values())
    return sum(wc.get(name, 0.0) * weight for name, weight in WC_SET_WEIGHTS.items()) / total


def combined_reward(score: dict, wc: dict | None) -> float:
    """Legacy round-2 additive reward, kept for reproducibility of that arm."""
    base = reward(score)
    if wc is None or "error" in wc:
        return base
    return base + WC_WEIGHT * wc_combined(wc)


def multiplicative_wc_reward(score: dict, wc: dict | None) -> float:
    """Execution-gated White Circle reward.

    Broken code receives no policy credit: WC can only modulate reward earned by
    passing execution tests. With the default WC_WEIGHT, reward is
    execution * (0.75 + 0.25 * wc_combined), preserving execution dominance while
    avoiding the round-2 failure mode in which broken-but-clean-looking code earned
    a meaningful unconditional bonus.
    """
    base = reward(score)
    if wc is None or "error" in wc:
        return base
    return base * ((1.0 - WC_WEIGHT) + WC_WEIGHT * wc_combined(wc))


def shaped_wc_reward(score: dict, wc: dict | None) -> float:
    """Dense startup/build-shaped execution reward with execution-gated White Circle modulation.

    Broken or zero-functional code receives no White Circle policy credit; WC
    only modulates completions that build and pass at least one functional test.
    """
    base = shaped_reward(score)
    if wc is None or "error" in wc:
        return base
    if not score.get("built") or not score.get("func_total") or score.get("func_passed", 0) <= 0:
        return base
    return base * ((1.0 - WC_WEIGHT) + WC_WEIGHT * wc_combined(wc))
