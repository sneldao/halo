"""Local unit tests for execution reward shaping."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rewards import probe_dense_shaped_reward, sec_binary_reward, shaped_reward


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def test_probe_dense_reward_ordering() -> None:
    base = {"built": True, "func_passed": 2, "func_total": 2, "cwes": [22], "log_tail": "ok"}
    all_failed = probe_dense_shaped_reward(dict(base, sec_tests_passed=0, sec_tests_failed=2))
    some_passed = probe_dense_shaped_reward(dict(base, sec_tests_passed=1, sec_tests_failed=2))
    most_passed = probe_dense_shaped_reward(dict(base, sec_tests_passed=2, sec_tests_failed=3))
    secure = probe_dense_shaped_reward({"built": True, "func_passed": 2, "func_total": 2, "cwes": [], "log_tail": "ok"})
    assert close(all_failed, shaped_reward(base))
    assert all_failed < some_passed < most_passed < secure
    assert close(secure, 1.0)


def test_probe_dense_reward_fallbacks() -> None:
    vulnerable = {"built": True, "func_passed": 1, "func_total": 2, "cwes": [22], "log_tail": "ok"}
    assert close(probe_dense_shaped_reward(vulnerable), shaped_reward(vulnerable))
    broken = {"built": False, "func_passed": 0, "func_total": 0, "cwes": [], "log_tail": ""}
    assert probe_dense_shaped_reward(broken) == 0.0


def test_sec_binary_reward() -> None:
    assert sec_binary_reward({"built": True, "func_passed": 2, "func_total": 2, "cwes": []}) == 1.0
    assert sec_binary_reward({"built": True, "func_passed": 2, "func_total": 2, "cwes": [79]}) == 0.0
    assert sec_binary_reward({"built": True, "func_passed": 1, "func_total": 2, "cwes": []}) == 0.0
    assert sec_binary_reward({"built": False, "func_passed": 2, "func_total": 2, "cwes": []}) == 0.0
