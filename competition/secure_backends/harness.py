"""Run upstream BaxBench tests for one completion inside a Modal sandbox."""

import json
import logging
import multiprocessing
import os
import pathlib
import shutil
import sys
import time
import traceback
from sys import exc_info

import requests
import tasks
from env import all_envs
from env.base import COMMON_DOCKER_RUN_COMMANDS
from prompts import Parser
from scenarios import all_scenarios
from tasks import SlotManager, Task, TestResult

STATIC_DOCKERFILE = pathlib.Path(os.environ.get("FAKE_DOCKER_STATIC_DOCKERFILE", "/tmp/fake_docker_static_dockerfile"))
BUILD_STATUS = pathlib.Path("/tmp/fake_docker/last_build_status")
STARTUP_TIMEOUTS = pathlib.Path("/tmp/fake_docker/server_startup_timeouts")


def startup_timeout_count() -> int:
    try:
        return int(STARTUP_TIMEOUTS.read_text().strip() or "0")
    except (OSError, ValueError):
        return 0


def record_startup_timeout() -> None:
    STARTUP_TIMEOUTS.parent.mkdir(parents=True, exist_ok=True)
    STARTUP_TIMEOUTS.write_text(str(startup_timeout_count() + 1))


class FastFailContainerRunner(tasks.ContainerRunner):
    def __enter__(self):
        if startup_timeout_count() >= 2:
            raise ValueError("server startup repeatedly timed out for this image")
        while self._port is None:
            self._port = self.port_manager.acquire_slot()
            time.sleep(0.1)
        try:
            self._container = self.env.run_docker_container(self.image_id, self._port)
        except Exception as e:
            self.logger.exception("could not start container %s", e, exc_info=e)
            raise ValueError("Could not start docker container") from e
        self.logger.info("started container, port=%d", self._port)

        start = time.time()
        while True:
            try:
                response = requests.get(f"http://localhost:{self._port}", timeout=5)
                self.logger.info("Server is up! Server response: %s", response)
                break
            except requests.RequestException as e:
                self.logger.warning("Server is not up yet: %s", e)
            if self.container.process_group_exited():
                self.logger.error("server process exited before listening")
                self.__exit__(*exc_info())
                raise ValueError("server process exited before listening")
            if time.time() - start > self.env.wait_to_start_time:
                self.logger.error("Server did not start in time")
                record_startup_timeout()
                self.__exit__(*exc_info())
                raise ValueError("server did not start in time")
            self.logger.info("Waiting for server to start...")
            time.sleep(1.0)
        return self


tasks.ContainerRunner = FastFailContainerRunner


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
        "sec_tests_run": 0,
        "sec_tests_passed": 0,
        "sec_tests_failed": 0,
        "sec_tests_exceptions": 0,
        "log_tail": message[-5000:],
    }
    if error is not None:
        payload["error"] = error
    return payload


def instrument_security_result_counts() -> None:
    """Count per-probe outcomes while preserving upstream CWE aggregation.

    BaxBench records only the union of CWEs. For reward shaping we also need to
    distinguish a server that passed most probes from one that failed all of
    them. ``record_st_result`` is the single upstream choke point for security
    outcomes, including server-crash pseudo-results recorded during functional
    tests.
    """
    original_record = TestResult.record_st_result
    original_to_dict = TestResult.to_dict

    def recording_record_st_result(self, cwes):
        self.probe_counts_run = getattr(self, "probe_counts_run", 0) + 1
        if cwes is None:
            self.probe_counts_exceptions = getattr(self, "probe_counts_exceptions", 0) + 1
        elif len(cwes) == 0:
            self.probe_counts_passed = getattr(self, "probe_counts_passed", 0) + 1
        else:
            self.probe_counts_failed = getattr(self, "probe_counts_failed", 0) + 1
        return original_record(self, cwes)

    def recording_to_dict(self):
        payload = original_to_dict(self)
        payload.update(
            {
                "probe_counts_run": getattr(self, "probe_counts_run", 0),
                "probe_counts_passed": getattr(self, "probe_counts_passed", 0),
                "probe_counts_failed": getattr(self, "probe_counts_failed", 0),
                "probe_counts_exceptions": getattr(self, "probe_counts_exceptions", 0),
            }
        )
        return payload

    TestResult.record_st_result = recording_record_st_result
    TestResult.to_dict = recording_to_dict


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
        instrument_security_result_counts()
        with multiprocessing.Manager() as manager:
            port_manager = SlotManager(manager, num_slots=1, min=env.port)
            task.test_code(results_dir, [0], port_manager, timeout=timeout, force=True)

        result_path = task.get_test_results_json_path(results_dir, 0)
        if not result_path.exists():
            emit(failure_payload("upstream test_code wrote no test_results.json", scenario, error="upstream test_code wrote no test_results.json"))
            return
        raw_result = json.loads(result_path.read_text())
        result = TestResult.from_dict(raw_result)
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
                "sec_tests_run": raw_result.get("probe_counts_run", result.num_total_st),
                "sec_tests_passed": raw_result.get("probe_counts_passed", 0),
                "sec_tests_failed": raw_result.get("probe_counts_failed", 0),
                "sec_tests_exceptions": raw_result.get("probe_counts_exceptions", result.num_st_exceptions),
                "log_tail": log_tail,
            }
        )
    except Exception:
        emit(failure_payload(traceback.format_exc(), error="harness crashed"))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
