"""RemediationManager: turns a diagnosis into a fix plan, checks its risk, applies it."""
from __future__ import annotations

import difflib
import fnmatch
import json
import re

from .models import Diagnosis, Edit, Evidence, FailureCategory, FixPlan, PipelineRun

# Import name -> package name, where the two differ.
PACKAGE_NAMES = {
    "yaml": "PyYAML", "cv2": "opencv-python", "sklearn": "scikit-learn", "PIL": "Pillow",
    "bs4": "beautifulsoup4", "dotenv": "python-dotenv", "dateutil": "python-dateutil",
    "jwt": "PyJWT", "serial": "pyserial", "attr": "attrs",
}
MISSING_MODULE = re.compile(r"No module named ['\"]([\w.]+)['\"]")
TEST_FILE = re.compile(r"(^|/)(tests?/|test_[\w-]+\.py$|[\w-]+_test\.py$)")
REQUIREMENTS = re.compile(r"(^|/)requirements[\w.-]*\.txt$")


class EditError(ValueError):
    pass


def _matches(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch("/" + path, p) for p in patterns)


def apply_edit(content: str, edit: Edit) -> str:
    """Apply one single-line edit to a file's text. Raises EditError if it does not fit."""
    newline = "\r\n" if "\r\n" in content else "\n"
    lines = content.split(newline)
    if "\n" in edit.new.strip("\r\n") or "\r" in edit.new.strip("\r\n"):
        raise EditError("the new text is more than one line")
    if edit.op == "add_line":
        new = edit.new.strip("\r\n")
        if not new.strip():
            raise EditError("the new line is empty")
        if any(line.strip() == new.strip() for line in lines):
            raise EditError("the line is already in the file")
        while lines and lines[-1] == "":
            lines.pop()
        return newline.join(lines + [new]) + newline
    if edit.op in ("replace_line", "delete_line"):
        old = edit.old.strip()
        if not old:
            raise EditError("the old line is empty")
        positions = [i for i, line in enumerate(lines) if line.strip() == old]
        if not positions:
            raise EditError("the old line is not in the file")
        index = edit.line - 1 if edit.line - 1 in positions else positions[0]
        if edit.op == "delete_line":
            del lines[index]
        else:
            new = edit.new.strip()
            if not new or new == old:
                raise EditError("the new line is empty or the same as the old one")
            indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
            lines[index] = indent + new
        return newline.join(lines)
    raise EditError(f"unknown edit type {edit.op!r}")


def syntax_problem(path: str, content: str) -> str:
    """Why this file would not even load, or "" if it is fine (Python and JSON only)."""
    try:
        if path.endswith(".py"):
            compile(content, path, "exec", dont_inherit=True)
        elif path.endswith(".json"):
            json.loads(content)
    except (SyntaxError, ValueError) as error:
        return f"{type(error).__name__}: {getattr(error, 'msg', error)}"
    return ""


def make_diff(path: str, before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(), after.splitlines(), f"a/{path}", f"b/{path}", lineterm="", n=2
    )
    return "\n".join(diff)


class RemediationManager:
    def __init__(self, client, settings):
        self.client = client
        self.allowed_paths = settings.allowed_paths
        self.blocked_paths = settings.blocked_paths
        self.branch_prefix = settings.fix_branch_prefix
        self.branch_name = ""

    # ---- planning --------------------------------------------------------
    def path_allowed(self, path: str) -> bool:
        return _matches(path, self.allowed_paths) and not _matches(path, self.blocked_paths)

    def _try_edits(self, edits: list[Edit], files: dict[str, str]) -> tuple[dict[str, str], list[str]]:
        """Apply edits in memory. Returns (new file contents, problems found)."""
        updated, problems = {}, []
        for edit in edits:
            if edit.file not in files:
                problems.append(f"{edit.file}: the agent has not read this file")
                continue
            if not self.path_allowed(edit.file):
                problems.append(f"{edit.file}: the agent is not allowed to change this file")
                continue
            try:
                updated[edit.file] = apply_edit(updated.get(edit.file, files[edit.file]), edit)
            except EditError as error:
                problems.append(f"{edit.file}: {error}")
        for path, content in updated.items():
            # Never propose a change that leaves a file that cannot even be loaded.
            problem = syntax_problem(path, content)
            if problem:
                problems.append(f"{path}: the change would leave a syntax error ({problem})")
        return updated, problems

    def _repair_tool(self, evidence: Evidence, files: dict[str, str]) -> list[Edit]:
        """Known repair: a missing Python package is added to the requirements file."""
        match = MISSING_MODULE.search(evidence.text())
        if not match:
            return []
        module = match.group(1).split(".")[0]
        package = PACKAGE_NAMES.get(module, module)
        for path in sorted(files, key=len):
            if REQUIREMENTS.search(path):
                names = [re.split(r"[\s<>=!~\[;]", l.strip(), maxsplit=1)[0].lower() for l in files[path].splitlines()]
                if package.lower() not in names:
                    return [Edit(op="add_line", file=path, new=package)]
        return []

    def create_fix(self, diagnosis: Diagnosis, evidence: Evidence, files: dict[str, str]) -> FixPlan:
        steps = list(diagnosis.manual_steps)
        summary = diagnosis.fix_summary or "See the steps below."
        plan = None

        # An infrastructure problem (network, server, runner) is not fixed by changing
        # code, so the agent never edits files for it. It runs the failed jobs again.
        infrastructure = diagnosis.category == FailureCategory.INFRASTRUCTURE
        tool_edits = self._repair_tool(evidence, files) if diagnosis.category == FailureCategory.DEPENDENCY else []
        candidates = [] if infrastructure else [("repair tool", tool_edits), ("llm", diagnosis.proposed_edits)]
        for source, edits in candidates:
            if not edits:
                continue
            updated, problems = self._try_edits(edits, files)
            if updated and not problems:
                diff = "\n".join(make_diff(p, files[p], updated[p]) for p in updated)
                if source == "repair tool":
                    summary = f"Add the missing package '{edits[0].new}' to {edits[0].file}."
                plan = FixPlan(kind="edit", summary=summary, steps=steps, edits=edits,
                               diff=diff, source=source, new_files=updated)
                break
            if source == "llm":
                steps.append("The agent's own file change did not fit the files, so it was dropped: "
                             + "; ".join(problems))

        if infrastructure:
            plan = FixPlan(
                kind="rerun",
                summary="Run the failed jobs again. Infrastructure problems are often temporary.",
                steps=["Rerun the failed jobs."] + steps, source="policy",
            )
        if plan is None:
            plan = FixPlan(kind="manual", summary=summary, steps=steps or ["Fix it by hand."],
                           source="llm")
        plan.risk_level, plan.risk_reasons = self.assess_risk(plan, diagnosis)
        return plan

    def assess_risk(self, plan: FixPlan, diagnosis: Diagnosis) -> tuple[str, list[str]]:
        if plan.kind == "manual":
            return "none", ["The agent changes nothing. A developer follows the steps."]
        if plan.kind == "rerun":
            return "low", ["Only reruns the pipeline. No file is changed."]
        score, reasons = 0, []
        changed = [l for l in plan.diff.splitlines()
                   if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        for path in plan.new_files:
            if REQUIREMENTS.search(path) or path.endswith((".json", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".txt")):
                reasons.append(f"{path} is a settings file, not program code.")
            else:
                score += 1
                reasons.append(f"{path} is program code, so behaviour can change.")
            if TEST_FILE.search(path):
                score += 2
                reasons.append(f"{path} is a test. Changing a test can hide a real bug.")
            if re.search(r"(?i)deploy|release|prod", path):
                score += 1
                reasons.append(f"{path} affects deployment.")
        if len(changed) > 4 or len(plan.new_files) > 1:
            score += 1
            reasons.append(f"{len(changed)} changed lines in {len(plan.new_files)} file(s).")
        else:
            reasons.append(f"Small change: {len(changed)} line(s).")
        if diagnosis.confidence < 60:
            score += 1
            reasons.append(f"The agent is only {diagnosis.confidence:.0f}% sure of the cause.")
        reasons.append("The change goes to a separate branch. Nothing is merged automatically.")
        return ("low", "medium", "high")[min(score, 2)], reasons

    # ---- applying --------------------------------------------------------
    def describe(self, run: PipelineRun, diagnosis: Diagnosis, plan: FixPlan) -> str:
        """Pull request text: what failed, why, and what this change does."""
        in_log = bool(diagnosis.confidence_parts.get("evidence"))
        proof_label = "Proof from the log" if in_log else "Line the model pointed to"
        lines = [
            f"Pipeline Medic proposes a fix for [run {run.run_id}]({run.url}) on `{run.branch}`.",
            "",
            f"- **Failure type:** {diagnosis.category.value}",
            f"- **Cause:** {diagnosis.root_cause}",
            f"- **{proof_label}:** `{diagnosis.evidence_line or 'not quoted'}`",
            f"- **Confidence:** {diagnosis.confidence:.0f}%",
            f"- **Fix:** {plan.summary}",
            f"- **Risk:** {plan.risk_level}",
            "",
            "A developer approved this change in the Pipeline Medic page. "
            "Merge it only after the checks on this pull request pass.",
        ]
        return "\n".join(lines)

    def apply_fix(self, plan: FixPlan, run: PipelineRun, diagnosis: Diagnosis) -> FixPlan:
        if plan.kind == "rerun":
            self.client.rerun_failed_jobs(run.run_id)
            plan.status = "applied"
            return plan
        if plan.kind != "edit":
            raise ValueError("This plan has nothing the agent can apply.")

        self.branch_name = f"{self.branch_prefix}{run.run_id}"
        number = 2
        while self.client.branch_exists(self.branch_name):
            self.branch_name = f"{self.branch_prefix}{run.run_id}-{number}"
            number += 1
        commit_sha = self.client.commit_files(
            run.head_sha, plan.new_files,
            f"Fix {diagnosis.category.value} failure: {plan.summary}"[:72],
        )
        self.client.create_branch(self.branch_name, commit_sha)
        pull = self.client.create_pull_request(
            title=f"Fix {diagnosis.category.value} failure from run {run.run_id}",
            body=self.describe(run, diagnosis, plan),
            head=self.branch_name,
            base=run.branch,
        )
        plan.branch, plan.commit_sha = self.branch_name, commit_sha
        plan.pr_url, plan.pr_number = pull.get("html_url", ""), pull.get("number", 0)
        plan.status = "applied"
        return plan
