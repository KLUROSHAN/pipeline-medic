"""LogProcessor: turns a long, noisy pipeline log into a short piece of evidence."""
from __future__ import annotations

import re

from .models import Evidence, PipelineRun

TIMESTAMP = re.compile(r"^\ufeff?\d{4}-\d{2}-\d{2}T[\d:.]+Z ?")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Secrets must never reach the LLM or the screen.
SECRET_PATTERNS = [
    re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"(?i)\b(password|passwd|secret|token|api[_-]?key)\b(\s*[:=]\s*)(\S+)"),
]

# (pattern, weight). A higher weight means the line is more likely the real error.
KEYWORDS = [
    (re.compile(r"##\[error\]"), 5),
    (re.compile(r"Traceback \(most recent call last\)"), 5),
    (re.compile(r"\b\w+(Error|Exception)\b"), 5),
    (re.compile(r"^E\s{2,}"), 5),
    (re.compile(r"(?i)\b(error|fatal|panic)\b[:\s]"), 4),
    (re.compile(r"(?i)\bFAILED\b|\bfailed\b|\bfailure\b"), 3),
    (re.compile(r"(?i)no module named|not found|cannot find|could not|unable to"), 4),
    (re.compile(r"(?i)timed out|timeout|connection refused|unreachable|no space left"), 4),
    (re.compile(r"(?i)denied|unauthorized|forbidden|missing required"), 3),
    (re.compile(r"(?i)exit code [1-9]"), 2),
]

NOISE = re.compile(
    r"(?i)^(##\[(group|endgroup|debug)\]|\[command\]|shell: |env:|  [A-Za-z_]+: |"
    r"Requirement already satisfied|Collecting |Downloading |Using cached |Installing collected|"
    r"Successfully installed|remote: |Receiving objects|Resolving deltas|hint: |"
    r"Post job cleanup|Cleaning up orphan|Complete job|Evaluate and decode)"
)

WEAK_LINE = re.compile(r"##\[error\]Process completed with exit code")


class LogProcessor:
    def __init__(self, context: int = 3, max_lines: int = 60):
        self.keywords = KEYWORDS
        self.context = context
        self.max_lines = max_lines

    @staticmethod
    def redact(text: str) -> str:
        for pattern in SECRET_PATTERNS[:3]:
            text = pattern.sub("[REDACTED]", text)
        text = SECRET_PATTERNS[3].sub(lambda m: f"{m.group(1)} [REDACTED]", text)
        text = SECRET_PATTERNS[4].sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
        return text

    def clean_logs(self, raw: str) -> list[str]:
        """Remove timestamps, colour codes and secrets. Keeps every line."""
        lines = []
        for line in raw.replace("\r\n", "\n").split("\n"):
            line = ANSI.sub("", TIMESTAMP.sub("", line)).rstrip()
            lines.append(self.redact(line))
        return lines

    def _score(self, line: str) -> int:
        if not line.strip() or NOISE.match(line):
            return 0
        return sum(weight for pattern, weight in self.keywords if pattern.search(line))

    def extract_evidence(self, run: PipelineRun) -> Evidence:
        lines = self.clean_logs(run.get_logs())
        scores = [self._score(line) for line in lines]
        hits = [index for index, score in enumerate(scores) if score >= 3]

        keep: set[int] = set()
        for index in hits:
            start, end = max(0, index - self.context), min(len(lines), index + self.context + 1)
            keep.update(i for i in range(start, end) if lines[i].strip())

        ordered = sorted(keep)
        if len(ordered) > self.max_lines:
            # Too much: keep the strongest lines, and prefer the end of the log,
            # because the real error is usually close to where the job stopped.
            ranked = sorted(ordered, key=lambda i: (scores[i], i), reverse=True)
            ordered = sorted(ranked[: self.max_lines])

        strong = [i for i in hits if not WEAK_LINE.search(lines[i])]
        strong.sort(key=lambda i: (scores[i], i), reverse=True)
        key_lines = [lines[i].strip() for i in sorted(strong[:5])]

        return Evidence(
            error_lines=[lines[i] for i in ordered],
            metadata={
                "run_id": run.run_id,
                "workflow": run.workflow,
                "workflow_path": run.workflow_path,
                "branch": run.branch,
                "head_sha": run.head_sha,
                "failed_steps": list(run.failed_steps),
                "total_log_lines": len(lines),
                "kept_lines": len(ordered),
                "key_lines": key_lines,
            },
        )


def find_related_files(evidence_text: str, repo_files: list[str], limit: int = 3) -> list[str]:
    """Repository files that are named in the error lines, most specific first."""
    found = []
    for path in repo_files:
        name = path.rsplit("/", 1)[-1]
        if path in evidence_text:
            found.append((0, -len(path), path))
        elif len(name) > 6 and re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", evidence_text):
            found.append((1, -len(path), path))
    found.sort()
    return [path for _, _, path in found[:limit]]
