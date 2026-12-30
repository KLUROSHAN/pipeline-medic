"""PipelineVerifier: reruns the pipeline and checks that the original error is gone."""
from __future__ import annotations

import re
import time

from .log_processor import LogProcessor
from .models import Evidence, FixPlan, PipelineRun


def _normalise(line: str) -> str:
    """Make a log line comparable between runs (paths and numbers differ each time)."""
    line = re.sub(r"/home/runner/work/[^/\s]+/[^/\s]+/|[A-Za-z]:\\a\\[^\\\s]+\\[^\\\s]+\\", "", line)
    line = re.sub(r"0x[0-9a-fA-F]+|\d+(\.\d+)?s\b|\b\d{2,}\b", "N", line)
    return re.sub(r"\s+", " ", line).strip().lower()


class PipelineVerifier:
    def __init__(self, client, log_processor: LogProcessor | None = None, sleep=time.sleep):
        self.client = client
        self.log_processor = log_processor or LogProcessor()
        self.sleep = sleep
        self.last_result = ""

    def rerun_pipeline(self, plan: FixPlan, run: PipelineRun, timeout: int) -> PipelineRun | None:
        """Wait for the pipeline run that tests the fix, and return it."""
        if plan.kind == "rerun":
            def find():
                current = self.client.get_run(run.run_id)
                return current if current.attempt > run.attempt else None
        else:
            def find():
                runs = self.client.list_runs(head_sha=plan.commit_sha, limit=10)
                same = [r for r in runs if not run.workflow or r.workflow == run.workflow]
                return (same or runs or [None])[0]
        return self.client.wait_for_run(find, timeout=timeout, sleep=self.sleep)

    def verify(self, plan: FixPlan, run: PipelineRun, evidence: Evidence, timeout: int = 600) -> dict:
        """Result keys: status (passed, failed, pending), error_gone, detail, run_url."""
        new_run = self.rerun_pipeline(plan, run, timeout)
        if new_run is None:
            self.last_result = "pending"
            return {"status": "pending", "error_gone": None, "run_url": "",
                    "detail": "GitHub has not started the new pipeline run yet."}
        if new_run.status != "completed":
            self.last_result = "pending"
            return {"status": "pending", "error_gone": None, "run_url": new_run.url,
                    "detail": "The new pipeline run is still in progress."}
        if new_run.conclusion == "success":
            self.last_result = "passed"
            return {"status": "passed", "error_gone": True, "run_url": new_run.url,
                    "detail": "The pipeline passed and the original error is gone."}

        self.last_result = "failed"
        failed = self.client.load_failure(new_run.run_id)
        new_evidence = self.log_processor.extract_evidence(failed)
        old_keys = {_normalise(line) for line in evidence.metadata.get("key_lines", [])}
        new_text = {_normalise(line) for line in new_evidence.error_lines}
        still_there = sorted(key for key in old_keys if key and key in new_text)
        if still_there:
            detail = "The original error is still there. The fix did not work."
        else:
            detail = ("The original error is gone, but the pipeline now fails for a different "
                      "reason: " + "; ".join(new_evidence.metadata.get("key_lines", [])[:2]))
        return {"status": "failed", "error_gone": not still_there, "run_url": new_run.url,
                "detail": detail}
