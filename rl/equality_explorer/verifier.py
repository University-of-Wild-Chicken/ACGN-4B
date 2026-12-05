"""Bounded CanDis/Alloy/Rewarder scoring for closed, masked Alloy formulas."""
import json
import os
from pathlib import Path
import select
import subprocess
import time

from .vocab import encode


SKOLEMIZATION_ERROR = (
    "ErrorType: Analysis cannot be performed since it requires higher-order "
    "quantification that could not be skolemized."
)


class Verifier:
    def __init__(self, classes, source_root, timeout=20):
        self.classes = Path(classes).resolve()
        self.source_root = Path(source_root).resolve()
        if not (self.classes / "explorer" / "EqualityVerifier.class").is_file():
            raise FileNotFoundError(f"Build the verifier classes first: {self.classes}")
        if not (self.source_root / "lib" / "alloy.jar").is_file():
            raise FileNotFoundError(f"Missing release lib/alloy.jar under {self.source_root}")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        self.process = None
        self.sequence = 0

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def close(self):
        if self.process is not None:
            process = self.process
            self.process = None
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()

    def _start(self):
        self.process = subprocess.Popen(
            ["java", "-Xmx768m", "-XX:ActiveProcessorCount=2", "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
             "-cp", os.pathsep.join([str(self.classes), str(self.source_root / "lib" / "*")]),
             "explorer.EqualityVerifier"], cwd=self.source_root,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def score(self, context, source, candidate):
        """Return the reward and verification evidence for exactly one policy completion."""
        self.sequence += 1
        credit = 0.0

        def partial(status, detail):
            return {"id": self.sequence, "status": status, "syntax_reward": credit, "typed": credit > 0,
                    "correctness_reward": 0.0, "reward": credit, "accepted": False,
                    "rewarder_score": None, "canonical_equal": None, "detail": detail}

        if len(context) > 65536 or max(len(source), len(candidate)) > 8192:
            return partial("SIZE_LIMIT", "Verifier input limit exceeded")
        # Enforce the model's masked vocabulary even for direct API callers.
        try:
            encode(candidate)
        except ValueError as error:
            return partial("INVALID_PREDICATE", str(error))
        if self.process is None:
            self._start()
        request = {"id": self.sequence, "context": context, "source": source, "candidate": candidate}
        deadline = time.monotonic() + self.timeout
        try:
            self.process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                    self.close()
                    return partial("TIMEOUT", "Verifier exceeded the wall-clock deadline")
                data = self.process.stdout.readline()
                if not data:
                    raise RuntimeError("Verifier exited without a response")
                result = json.loads(data)
                if result.get("id") != self.sequence:
                    raise RuntimeError("Mismatched response from verifier")
                if result.get("event") == "typed":
                    credit = 0.1
                    continue
                # The translator can reject a typed formula before its first SAT result.
                # Preserve the native syntax reward and evidence for this exact verdict.
                if (credit == 0.1 and result.get("status") == "SOLVER_ERROR"
                        and result.get("detail") == SKOLEMIZATION_ERROR
                        and result.get("typed") is True and result.get("accepted") is False
                        and result.get("reward") == result.get("syntax_reward") == 0.1
                        and result.get("correctness_reward") == 0 and result.get("rewarder_score") is None
                        and all(key not in result for key in ("solver", "counterexample", "positive_sat", "negative_sat"))):
                    result["status"] = "HIGHER_ORDER_UNSUPPORTED"
                return result
        except (OSError, ValueError, RuntimeError) as error:
            self.close()
            return partial("WORKER_ERROR", str(error))
