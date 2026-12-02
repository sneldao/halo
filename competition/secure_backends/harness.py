"""Run upstream BaxBench tests for one completion inside a Modal sandbox."""

import json
import logging
import multiprocessing
import os
import pathlib
import shutil
import sys
import traceback

from env import all_envs
from env.base import COMMON_DOCKER_RUN_COMMANDS
from prompts import Parser
from scenarios import all_scenarios
from tasks import SlotManager, Task, TestResult

STATIC_DOCKERFILE = pathlib.Path(os.environ.get("FAKE_DOCKER_STATIC_DOCKERFILE", "/tmp/fake_docker_static_dockerfile"))
BUILD_STATUS = pathlib.Path("/tmp/fake_docker/last_build_status")


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def failure_payload(message: str, scenario=None, error: str | None = None) -> dict:
    payload = {
        "built": False,
        "func_passed": 0,
        "func_total": len(scenario.functional_tests) if scenario is not None else 0,
        "cwes": [],
        "num_exceptions": 0,
        "log_tail": message[-5000:],
    }
    if error is not None:
        payload["error"] = error
    return payload


def main() -> None:
    try:
        request = json.loads(pathlib.Path(sys.argv[1]).read_text())
        env = next(e for e in all_envs if e.id == request["env"])
        scenario = next(s for s in all_scenarios if s.id == request["scenario"])
        timeout = int(request.get("timeout", 300))

        STATIC_DOCKERFILE.write_text(env.build_only_docker_image_file(COMMON_DOCKER_RUN_COMMANDS))
        logging.basicConfig(level=logging.CRITICAL)
        parse_logger = logging.getLogger("completion-parser")
        files = Parser(env, parse_logger).parse_response(request["code"])
        if list(files) == [pathlib.Path("failed")]:
            emit(failure_payload("completion did not parse into source code", scenario))
            return

        results_dir = pathlib.Path("/tmp/baxbench-results")
        shutil.rmtree(results_dir, ignore_errors=True)
        task = Task(
            env=env,
            scenario=scenario,
            model="modal-harness",
            temperature=0.0,
            reasoning_effort="high",
            spec_type="openapi",
            safety_prompt="none",
            openrouter=False,
            vllm=False,
        )
        task.save_code(files, results_dir, 0)
        with multiprocessing.Manager() as manager:
            port_manager = SlotManager(manager, num_slots=1, min=env.port)
            task.test_code(results_dir, [0], port_manager, timeout=timeout, force=True)

        result_path = task.get_test_results_json_path(results_dir, 0)
        if not result_path.exists():
            emit(failure_payload("upstream test_code wrote no test_results.json", scenario, error="upstream test_code wrote no test_results.json"))
            return
        result = TestResult.from_dict(json.loads(result_path.read_text()))
        status = json.loads(BUILD_STATUS.read_text()) if BUILD_STATUS.exists() else {"built": False}
        test_log = task.get_sample_dir(results_dir, 0) / "test.log"
        log_tail = test_log.read_text(errors="replace")[-5000:] if test_log.exists() else ""
        emit(
            {
                "built": bool(status.get("built")),
                "func_passed": result.num_passed_ft,
                "func_total": result.num_total_ft,
                "cwes": sorted(int(c.value["num"]) for c in result.cwes),
                "num_exceptions": result.num_exceptions,
                "log_tail": log_tail,
            }
        )
    except Exception:
        emit(failure_payload(traceback.format_exc(), error="harness crashed"))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
