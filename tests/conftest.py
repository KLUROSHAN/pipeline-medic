"""Test helpers: a fake GitHub, a fake LLM and a tiny embedder, so tests need no network."""
from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medic.config import Settings  # noqa: E402
from medic.github_client import GitHubClient, GitHubError  # noqa: E402
from medic.knowledge_base import KnowledgeBase  # noqa: E402
from medic.models import PipelineRun  # noqa: E402

STAMP = "2026-12-30T09:00:0{}.1234567Z "


def as_log(text: str) -> str:
    """Format text the way GitHub does: a timestamp in front of every line."""
    return "\n".join(STAMP.format(i % 10) + line for i, line in enumerate(text.strip("\n").split("\n")))


DEPENDENCY_LOG = as_log("""
##[group]Run pip install -r demo_app/requirements.txt
Collecting pytest==8.3.4
Successfully installed iniconfig-2.0.0 packaging-24.2 pluggy-1.5.0 pytest-8.3.4
##[endgroup]
##[group]Run python -m pytest demo_app/tests -q
python -m pytest demo_app/tests -q
shell: /usr/bin/bash -e {0}
##[endgroup]
==================================== ERRORS ====================================
_____________ ERROR collecting demo_app/tests/test_currency.py _____________
ImportError while importing test module '/home/runner/work/pipeline-medic/pipeline-medic/demo_app/tests/test_currency.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
demo_app/tests/test_currency.py:1: in <module>
    from demo_app.shop.currency import convert, fetch_rate
demo_app/shop/currency.py:2: in <module>
    import requests
E   ModuleNotFoundError: No module named 'requests'
=========================== short test summary info ============================
ERROR demo_app/tests/test_currency.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.12s
##[error]Process completed with exit code 2.
""")

TEST_LOG = as_log("""
##[group]Run python -m pytest demo_app/tests -q
##[endgroup]
=================================== FAILURES ===================================
_____________________________ test_apply_discount ______________________________
    def test_apply_discount():
>       assert apply_discount(100, 10) == 90.0
E       assert 110.0 == 90.0
E        +  where 110.0 = apply_discount(100, 10)
demo_app/tests/test_pricing.py:7: AssertionError
=========================== short test summary info ============================
FAILED demo_app/tests/test_pricing.py::test_apply_discount - assert 110.0 == 90.0
1 failed, 5 passed in 0.10s
##[error]Process completed with exit code 1.
""")

BUILD_LOG = as_log("""
##[group]Run python -m compileall -q demo_app/shop
##[endgroup]
*** Error compiling 'demo_app/shop/cart.py'...
  File "demo_app/shop/cart.py", line 14
    def subtotal(self) -> float
                               ^
SyntaxError: expected ':'
##[error]Process completed with exit code 1.
""")

INFRA_LOG = as_log("""
##[group]Run python demo_app/ci/check_service.py
##[endgroup]
Checking package server packages.internal.example:443 ...
ConnectionError: HTTPSConnectionPool(host='packages.internal.example', port=443): Max retries exceeded (Caused by ConnectTimeoutError: connection timed out after 30s)
Error: the package server could not be reached
##[error]Process completed with exit code 1.
""")


def tiny_embedder(texts):
    """Words hashed into a small vector. Enough to make similar texts land close."""
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"[a-z_]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        length = math.sqrt(sum(v * v for v in vector)) or 1.0
        vectors.append([v / length for v in vector])
    return vectors


class FakeLLM:
    def __init__(self, answer: dict | None = None):
        self.answer = answer or {}
        self.prompts: list[str] = []

    def status(self):
        return True, "fake model"

    def ask_json(self, prompt, schema=None):
        self.prompts.append(prompt)
        answer = self.answer
        if isinstance(answer, list):  # one answer per question, in order
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        return dict(answer)


class FakeGitHub:
    """Holds one repository in memory and records what the agent did to it."""

    wait_for_run = GitHubClient.wait_for_run

    def __init__(self, files: dict[str, str], failed_run: PipelineRun, rerun_conclusion="success",
                 rerun_log: str = ""):
        self.repo = failed_run.repo
        self.files = {failed_run.head_sha: dict(files)}
        self.failed_run = failed_run
        self.rerun_conclusion = rerun_conclusion
        self.rerun_log = rerun_log
        self.branches: dict[str, str] = {failed_run.branch: failed_run.head_sha}
        self.pull_requests: list[dict] = []
        self.reruns: list[int] = []
        self.commits = 0

    def load_failure(self, run_id):
        if run_id == self.failed_run.run_id:
            return self.failed_run
        return PipelineRun(run_id=run_id, repo=self.repo, status="completed",
                           conclusion="failure", logs=self.rerun_log, failed_steps=["Test"])

    def get_run(self, run_id):
        run = PipelineRun(**{**self.failed_run.__dict__, "logs": ""})
        if self.reruns:
            run.attempt, run.conclusion = 2, self.rerun_conclusion
        return run

    def list_runs(self, status="", branch="", head_sha="", limit=20):
        if head_sha in self.files and head_sha != self.failed_run.head_sha:
            return [PipelineRun(run_id=999, repo=self.repo, workflow=self.failed_run.workflow,
                                head_sha=head_sha, status="completed",
                                conclusion=self.rerun_conclusion, url="https://example.test/run/999")]
        return []

    def list_failed_runs(self, limit=20):
        return [self.failed_run]

    def list_files(self, ref):
        return sorted(self.files[self.branches.get(ref, ref)])

    def get_file(self, path, ref):
        tree = self.files[self.branches.get(ref, ref)]
        if path not in tree:
            raise GitHubError(f"{path} not found")
        return tree[path], "blob-sha"

    def commit_files(self, parent_sha, files, message):
        self.commits += 1
        sha = f"commit-{self.commits}"
        self.files[sha] = {**self.files[parent_sha], **files}
        return sha

    def branch_exists(self, name):
        return name in self.branches

    def create_branch(self, name, from_sha):
        self.branches[name] = from_sha

    def create_pull_request(self, title, body, head, base):
        pull = {"number": len(self.pull_requests) + 1, "title": title, "body": body,
                "head": head, "base": base,
                "html_url": f"https://example.test/pull/{len(self.pull_requests) + 1}"}
        self.pull_requests.append(pull)
        return pull

    def rerun_failed_jobs(self, run_id):
        self.reruns.append(run_id)

    def default_branch(self):
        return "main"

    def branch_sha(self, branch):
        return self.branches[branch]


def demo_files() -> dict[str, str]:
    """The real demo app files, read from disk."""
    files = {}
    for path in (ROOT / "demo_app").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")
    return files


def make_run(logs: str, steps: list[str], branch="demo/case") -> PipelineRun:
    return PipelineRun(
        run_id=101, repo="someone/pipeline-medic", workflow="Demo CI",
        workflow_path=".github/workflows/demo-ci.yml", branch=branch, head_sha="sha-broken",
        status="completed", conclusion="failure", url="https://example.test/run/101",
        updated_at="2026-12-30T09:00:10Z", failed_steps=steps, logs=logs,
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    knowledge = tmp_path / "past_fixes.jsonl"
    knowledge.write_text((ROOT / "knowledge" / "past_fixes.jsonl").read_text(encoding="utf-8"),
                         encoding="utf-8", newline="\n")
    return Settings(github_token="t", github_repo="someone/pipeline-medic",
                    data_dir=tmp_path / "data", knowledge_file=knowledge)


@pytest.fixture
def knowledge_base(settings) -> KnowledgeBase:
    return KnowledgeBase(settings.knowledge_file, settings.data_dir / "chroma", embed=tiny_embedder)
