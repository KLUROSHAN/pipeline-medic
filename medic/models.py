"""Data classes shared by all modules (they match the project's class diagram)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum


class FailureCategory(str, Enum):
    BUILD = "build"
    TEST = "test"
    DEPENDENCY = "dependency"
    INFRASTRUCTURE = "infrastructure"
    DEPLOYMENT = "deployment"

    @classmethod
    def parse(cls, value: str | None) -> "FailureCategory | None":
        if not value:
            return None
        value = str(value).strip().lower()
        for item in cls:
            if item.value == value or item.name.lower() == value:
                return item
        return None


@dataclass
class PipelineRun:
    """One run of a GitHub Actions workflow."""

    run_id: int
    repo: str
    workflow: str = ""
    workflow_path: str = ""
    branch: str = ""
    head_sha: str = ""
    status: str = ""
    conclusion: str = ""
    attempt: int = 1
    url: str = ""
    title: str = ""
    updated_at: str = ""
    failed_steps: list[str] = field(default_factory=list)
    logs: str = ""

    def get_logs(self) -> str:
        return self.logs


@dataclass
class Evidence:
    """The small part of a long log that explains the failure."""

    error_lines: list[str] = field(default_factory=list)
    config_files: dict[str, str] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def text(self) -> str:
        return "\n".join(self.error_lines)

    def signature(self) -> str:
        """The most important error lines, used to compare failures."""
        return "\n".join(self.metadata.get("key_lines") or self.error_lines[-5:])


@dataclass
class Edit:
    """One single-line change to a file. op: add_line, replace_line or delete_line."""

    op: str
    file: str
    old: str = ""
    new: str = ""
    line: int = 0  # line number of `old`, when known (0 = find it by its text)


@dataclass
class Diagnosis:
    category: FailureCategory
    root_cause: str
    confidence: float = 0.0
    evidence_line: str = ""
    fix_summary: str = ""
    manual_steps: list[str] = field(default_factory=list)
    proposed_edits: list[Edit] = field(default_factory=list)
    similar_fixes: list[dict] = field(default_factory=list)
    confidence_parts: dict = field(default_factory=dict)
    llm_category: str = ""


@dataclass
class FixPlan:
    """What the agent wants to do about a failure. kind: edit, rerun or manual."""

    kind: str
    summary: str
    steps: list[str] = field(default_factory=list)
    edits: list[Edit] = field(default_factory=list)
    diff: str = ""
    risk_level: str = "low"
    risk_reasons: list[str] = field(default_factory=list)
    status: str = "proposed"
    source: str = ""
    branch: str = ""
    commit_sha: str = ""
    pr_url: str = ""
    pr_number: int = 0
    new_files: dict[str, str] = field(default_factory=dict)


def to_json(obj) -> str:
    return json.dumps(asdict(obj), default=lambda o: o.value if isinstance(o, Enum) else str(o))


def diagnosis_from_json(text: str) -> Diagnosis:
    data = json.loads(text)
    data["category"] = FailureCategory.parse(data["category"])
    data["proposed_edits"] = [Edit(**e) for e in data.get("proposed_edits", [])]
    return Diagnosis(**data)


def fixplan_from_json(text: str) -> FixPlan:
    data = json.loads(text)
    data["edits"] = [Edit(**e) for e in data.get("edits", [])]
    return FixPlan(**data)
