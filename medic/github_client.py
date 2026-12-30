"""A small wrapper around the GitHub REST API (only what the agent needs)."""
from __future__ import annotations

import base64
import time

import requests

from .models import PipelineRun

API = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(self, token: str, repo: str, session: requests.Session | None = None):
        self.repo = repo
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "pipeline-medic",
            }
        )
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    # ---- low level -------------------------------------------------------
    def _request(self, method: str, path: str, **kwargs):
        url = path if path.startswith("http") else f"{API}/repos/{self.repo}{path}"
        response = self.session.request(method, url, timeout=30, **kwargs)
        if response.status_code >= 400:
            try:
                message = response.json().get("message", "")
            except ValueError:
                message = response.text[:200]
            raise GitHubError(f"GitHub {method} {path} failed ({response.status_code}): {message}")
        return response

    def _json(self, method: str, path: str, **kwargs):
        return self._request(method, path, **kwargs).json()

    # ---- pipeline runs ---------------------------------------------------
    @staticmethod
    def _to_run(repo: str, data: dict) -> PipelineRun:
        return PipelineRun(
            run_id=data["id"],
            repo=repo,
            workflow=data.get("name") or "",
            workflow_path=data.get("path") or "",
            branch=data.get("head_branch") or "",
            head_sha=data.get("head_sha") or "",
            status=data.get("status") or "",
            conclusion=data.get("conclusion") or "",
            attempt=data.get("run_attempt") or 1,
            url=data.get("html_url") or "",
            title=data.get("display_title") or "",
            updated_at=data.get("updated_at") or "",
        )

    def list_runs(self, status: str = "", branch: str = "", head_sha: str = "", limit: int = 20):
        params = {"per_page": limit}
        if status:
            params["status"] = status
        if branch:
            params["branch"] = branch
        if head_sha:
            params["head_sha"] = head_sha
        data = self._json("GET", "/actions/runs", params=params)
        return [self._to_run(self.repo, item) for item in data.get("workflow_runs", [])]

    def list_failed_runs(self, limit: int = 20):
        return self.list_runs(status="failure", limit=limit)

    def get_run(self, run_id: int) -> PipelineRun:
        return self._to_run(self.repo, self._json("GET", f"/actions/runs/{run_id}"))

    def get_failed_jobs(self, run_id: int) -> list[dict]:
        data = self._json("GET", f"/actions/runs/{run_id}/jobs", params={"filter": "latest"})
        return [job for job in data.get("jobs", []) if job.get("conclusion") == "failure"]

    def get_job_log(self, job_id: int) -> str:
        response = self._request("GET", f"/actions/jobs/{job_id}/logs")
        response.encoding = "utf-8"
        return response.text

    def load_failure(self, run_id: int) -> PipelineRun:
        """Fetch a failed run together with its logs and failed step names."""
        run = self.get_run(run_id)
        logs, steps = [], []
        for job in self.get_failed_jobs(run_id):
            for step in job.get("steps", []):
                if step.get("conclusion") == "failure":
                    steps.append(step.get("name", ""))
            try:
                logs.append(self.get_job_log(job["id"]))
            except GitHubError as error:
                logs.append(f"(could not download the log of job {job.get('name')}: {error})")
        run.failed_steps = steps
        run.logs = "\n".join(logs)
        return run

    def rerun_failed_jobs(self, run_id: int) -> None:
        self._request("POST", f"/actions/runs/{run_id}/rerun-failed-jobs")

    def wait_for_run(self, find_run, timeout: int = 600, poll: int = 10, sleep=time.sleep):
        """Call find_run() until it returns a completed run, or time runs out."""
        deadline = time.monotonic() + timeout
        while True:
            run = find_run()
            if run and run.status == "completed":
                return run
            if time.monotonic() >= deadline:
                return run
            sleep(poll)

    # ---- repository files ------------------------------------------------
    def list_files(self, ref: str) -> list[str]:
        data = self._json("GET", f"/git/trees/{ref}", params={"recursive": "1"})
        return [item["path"] for item in data.get("tree", []) if item.get("type") == "blob"]

    def get_file(self, path: str, ref: str) -> tuple[str, str]:
        """Return (text, blob sha). Raises GitHubError if the file is missing."""
        data = self._json("GET", f"/contents/{path}", params={"ref": ref})
        text = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
        return text, data["sha"]

    def put_file(self, path: str, text: str, message: str, branch: str, sha: str = "") -> str:
        """Create or update one file on a branch. Returns the new commit sha."""
        body = {
            "message": message,
            "branch": branch,
            "content": base64.b64encode(text.encode("utf-8")).decode("ascii"),
        }
        if sha:
            body["sha"] = sha
        return self._json("PUT", f"/contents/{path}", json=body)["commit"]["sha"]

    def commit_files(self, parent_sha: str, files: dict[str, str], message: str) -> str:
        """Make one commit that changes several files. Returns its sha.

        The commit is not on any branch until create_branch() points a branch at it,
        so the pipeline is started once, not once per file.
        """
        base_tree = self._json("GET", f"/git/commits/{parent_sha}")["tree"]["sha"]
        entries = [
            {"path": path, "mode": "100644", "type": "blob", "content": text}
            for path, text in files.items()
        ]
        tree = self._json("POST", "/git/trees", json={"base_tree": base_tree, "tree": entries})
        commit = self._json(
            "POST", "/git/commits",
            json={"message": message, "tree": tree["sha"], "parents": [parent_sha]},
        )
        return commit["sha"]

    # ---- branches and pull requests --------------------------------------
    def default_branch(self) -> str:
        return self._json("GET", "")["default_branch"]

    def branch_sha(self, branch: str) -> str:
        return self._json("GET", f"/git/ref/heads/{branch}")["object"]["sha"]

    def create_branch(self, name: str, from_sha: str) -> None:
        self._json("POST", "/git/refs", json={"ref": f"refs/heads/{name}", "sha": from_sha})

    def branch_exists(self, name: str) -> bool:
        try:
            self.branch_sha(name)
            return True
        except GitHubError:
            return False

    def create_pull_request(self, title: str, body: str, head: str, base: str) -> dict:
        return self._json(
            "POST", "/pulls", json={"title": title, "body": body, "head": head, "base": base}
        )
