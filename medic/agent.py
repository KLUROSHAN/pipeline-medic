"""TriageAgent: the controller. It runs the steps in order and keeps the developer in charge."""
from __future__ import annotations

import json
import time
from dataclasses import asdict

from .analyzer import RootCauseAnalyzer
from .classifier import FailureClassifier
from .config import Settings
from .github_client import GitHubClient, GitHubError
from .knowledge_base import KnowledgeBase
from .llm import LLMService
from .log_processor import LogProcessor, find_related_files
from .models import (Evidence, FailureCategory, PipelineRun, diagnosis_from_json,
                     fixplan_from_json, to_json)
from .remediation import REQUIREMENTS, RemediationManager
from .store import IncidentStore, now
from .verifier import PipelineVerifier

MAX_FILE_BYTES = 12_000


class TriageAgent:
    def __init__(self, settings: Settings, client=None, llm=None, knowledge_base=None, store=None):
        self.settings = settings
        self.repo_name = settings.github_repo
        self.client = client or GitHubClient(settings.github_token, settings.github_repo)
        self.llm = llm or LLMService(settings)
        self.knowledge_base = knowledge_base or KnowledgeBase(
            settings.knowledge_file, settings.data_dir / "chroma"
        )
        self.store = store or IncidentStore(settings.data_dir / "incidents.db")
        self.log_processor = LogProcessor()
        self.classifier = FailureClassifier(self.llm)
        self.analyzer = RootCauseAnalyzer(self.llm, self.knowledge_base)
        self.remediation = RemediationManager(self.client, settings)
        self.verifier = PipelineVerifier(self.client, self.log_processor)
        self.current_run: PipelineRun | None = None

    # ---- step 1 to 5: collect, clean, sort, find the cause, suggest a fix ----
    def _collect_files(self, run: PipelineRun, evidence: Evidence, category: FailureCategory) -> dict[str, str]:
        """Read the repository files the fix may need (at the failing commit)."""
        try:
            repo_files = self.client.list_files(run.head_sha)
        except GitHubError:
            return {}
        wanted = find_related_files(evidence.text(), repo_files)
        for path in list(wanted):
            # A failing test names the test file, but the bug is usually in the code
            # it tests: for tests/test_pricing.py also read pricing.py.
            name = path.rsplit("/", 1)[-1]
            if name.startswith("test_"):
                source = name[len("test_"):]
                wanted += [p for p in repo_files
                           if p.rsplit("/", 1)[-1] == source and p not in wanted][:1]
        if category == FailureCategory.DEPENDENCY:
            wanted += [p for p in repo_files if REQUIREMENTS.search(p) and p not in wanted][:2]
        files = {}
        for path in wanted[:4]:
            try:
                text, _ = self.client.get_file(path, run.head_sha)
            except GitHubError:
                continue
            if len(text.encode("utf-8")) <= MAX_FILE_BYTES:
                files[path] = text
        return files

    def failed_runs(self, limit: int = 20) -> list[PipelineRun]:
        """Failed runs a developer may want triaged.

        Runs on the agent's own fix branches are left out: they are the reruns that
        test a fix, and "Check the rerun" already reports on them.
        """
        prefix = self.settings.fix_branch_prefix
        return [run for run in self.client.list_failed_runs(limit) if not run.branch.startswith(prefix)]

    def handle_failure(self, run_id: int, progress=lambda message: None) -> int:
        """Triage one failed run. Returns the incident number."""
        started = time.monotonic()
        progress("Collecting logs and files")
        run = self.client.load_failure(run_id)
        self.current_run = run

        progress("Cleaning the logs")
        evidence = self.log_processor.extract_evidence(run)

        progress("Sorting the failure")
        category, strength = self.classifier.classify(evidence)
        evidence.config_files = self._collect_files(run, evidence, category)

        progress("Finding the cause (this can take a minute on a laptop)")
        diagnosis = self.analyzer.diagnose(evidence, category, strength)

        progress("Preparing a fix")
        plan = self.remediation.create_fix(diagnosis, evidence, evidence.config_files)

        run_data = asdict(run)
        run_data["logs"] = ""  # the full log is not stored, only the evidence
        return self.store.create(
            repo=run.repo, run_id=run.run_id, branch=run.branch, workflow=run.workflow,
            run_url=run.url,
            status="needs_manual_fix" if plan.kind == "manual" else "waiting_for_approval",
            category=category.value,
            confidence=diagnosis.confidence, risk=plan.risk_level,
            failed_at=run.updated_at, diagnosed_at=now(),
            run_json=json.dumps(run_data), evidence_json=to_json(evidence),
            diagnosis_json=to_json(diagnosis), fixplan_json=to_json(plan),
            triage_seconds=round(time.monotonic() - started, 1),
        )

    def notify_developer(self, incident_id: int) -> str:
        """The message shown to the developer (the web page shows the same facts)."""
        incident, run, _, diagnosis, plan = self.load(incident_id)
        lines = [
            f"Run {run.run_id} on {run.branch} failed.",
            f"Failure type: {diagnosis.category.value}",
            f"Cause: {diagnosis.root_cause}",
            f"Proof: {diagnosis.evidence_line or 'not quoted'}",
            f"Confidence: {diagnosis.confidence:.0f}%",
            f"Fix: {plan.summary}",
            f"Risk: {plan.risk_level}",
            f"Status: {incident['status'].replace('_', ' ')}",
        ]
        return "\n".join(lines)

    def load(self, incident_id: int):
        incident = self.store.get(incident_id)
        if incident is None:
            raise KeyError(f"There is no incident {incident_id}.")
        run = PipelineRun(**json.loads(incident["run_json"]))
        evidence = Evidence(**json.loads(incident["evidence_json"]))
        diagnosis = diagnosis_from_json(incident["diagnosis_json"])
        plan = fixplan_from_json(incident["fixplan_json"])
        return incident, run, evidence, diagnosis, plan

    # ---- step 6 and 7: approval, then apply ------------------------------
    def approve(self, incident_id: int) -> dict:
        incident, run, _, diagnosis, plan = self.load(incident_id)
        if incident["status"] != "waiting_for_approval":
            raise ValueError("This incident is not waiting for approval.")
        if plan.kind == "manual":
            raise ValueError("There is nothing to apply. Follow the manual steps.")
        decided = now()
        plan = self.remediation.apply_fix(plan, run, diagnosis)
        self.store.update(incident_id, status="applied", decided_at=decided, applied_at=now(),
                          fixplan_json=to_json(plan))
        return self.store.get(incident_id)

    def reject(self, incident_id: int) -> dict:
        incident = self.store.get(incident_id)
        if incident is None or incident["status"] != "waiting_for_approval":
            raise ValueError("This incident is not waiting for approval.")
        self.store.update(incident_id, status="rejected", decided_at=now())
        return self.store.get(incident_id)

    # ---- step 8: rerun and verify ----------------------------------------
    def verify(self, incident_id: int, timeout: int | None = None) -> dict:
        incident, run, evidence, diagnosis, plan = self.load(incident_id)
        if incident["status"] != "applied":
            raise ValueError("Only an applied fix can be verified.")
        timeout = self.settings.verify_timeout if timeout is None else timeout
        result = self.verifier.verify(plan, run, evidence, timeout)
        if result["status"] == "passed":
            saved = self.knowledge_base.save_fix({
                "category": diagnosis.category.value,
                "error_signature": evidence.signature(),
                "root_cause": diagnosis.root_cause,
                "fix_summary": plan.summary,
                "edits": [asdict(edit) for edit in plan.edits],
                "repo": run.repo,
            })
            result["saved_to_knowledge_base"] = saved
            self.store.update(incident_id, status="verified", verified_at=now(),
                              verify_detail=result["detail"])
        elif result["status"] == "failed":
            self.store.update(incident_id, status="fix_failed", verify_detail=result["detail"])
        return result
