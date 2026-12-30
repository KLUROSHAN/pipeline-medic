"""RootCauseAnalyzer: finds the cause with the LLM and similar past failures (RAG)."""
from __future__ import annotations

import difflib
import re

from .models import Diagnosis, Edit, Evidence, FailureCategory

TEST_FILE = re.compile(r"(^|/)(tests?/|test_[\w-]+\.py$|[\w-]+_test\.py$)")
MISSING_MODULE = re.compile(r"No module named ['\"]")
LINE_PREFIX = re.compile(r"^\s*\d+\s*[:|]\s?")

# How much each signal counts in the confidence score. These are starting values;
# tools/evaluate.py measures the calibration error so they can be tuned with data.
WEIGHTS = {"llm": 0.35, "classifier": 0.25, "similarity": 0.20, "evidence": 0.20}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": [item.value for item in FailureCategory]},
        "root_cause": {"type": "string"},
        "evidence_line": {"type": "string"},
        "fix_summary": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add_line", "replace_line", "delete_line"]},
                    "file": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["op", "file"],
            },
        },
        "manual_steps": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": ["category", "root_cause", "evidence_line", "fix_summary", "edits",
                 "manual_steps", "confidence"],
}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class RootCauseAnalyzer:
    def __init__(self, llm, knowledge_base, max_file_lines: int = 120):
        self.llm = llm
        self.knowledge_base = knowledge_base
        self.max_file_lines = max_file_lines

    def build_prompt(self, evidence: Evidence, category: FailureCategory, similar: list[dict]) -> str:
        parts = [
            "You are a CI/CD expert. A GitHub Actions pipeline failed.",
            "Find the root cause and the smallest safe fix.",
            "",
            f"Failure type (from our classifier): {category.value}",
            f"Failed step: {', '.join(evidence.metadata.get('failed_steps', [])) or 'unknown'}",
            "",
            "Error lines from the log:",
            "<<<",
            "\n".join(evidence.error_lines[-45:]),
            ">>>",
        ]
        if similar:
            parts += ["", "Similar failures that were fixed before:"]
            for number, fix in enumerate(similar, 1):
                parts.append(
                    f"{number}. Error: {fix.get('error_signature', '')[:200]} | "
                    f"Cause: {fix.get('root_cause', '')} | Fix: {fix.get('fix_summary', '')}"
                )
        if evidence.config_files:
            parts += ["", "Files from the repository:"]
            for path, content in evidence.config_files.items():
                lines = content.splitlines()[: self.max_file_lines]
                parts += [f"--- {path} ---", "\n".join(lines), "--- end ---"]
        parts += [
            "",
            "Reply in JSON with these keys:",
            '- "category": build, test, dependency, infrastructure or deployment',
            '- "root_cause": one or two plain sentences',
            '- "evidence_line": copy the one log line that proves the cause, exactly',
            '- "fix_summary": one sentence',
            '- "edits": single-line changes to the files shown above. Each one is '
            '{"op": "add_line" or "replace_line" or "delete_line", "file": path, '
            '"old": the exact existing line, "new": the new line}. '
            "Use [] if the fix is not a file change or you are not sure. "
            "Fix the code under test; do not change a test just to make it pass.",
            '- "manual_steps": one to four short steps a developer can follow by hand',
            '- "confidence": a number from 0 to 100, how sure you are of the cause',
        ]
        return "\n".join(parts)

    def diagnose(self, evidence: Evidence, category: FailureCategory, strength: float = 0.5) -> Diagnosis:
        similar = self.knowledge_base.search(evidence.signature(), category, k=3)
        answer = self.llm.ask_json(self.build_prompt(evidence, category, similar), ANSWER_SCHEMA)

        # Small models do not always keep to the requested shape, so read it carefully.
        raw_edits = answer.get("edits")
        edits = []
        for item in raw_edits if isinstance(raw_edits, list) else []:
            if isinstance(item, dict) and item.get("op") and item.get("file"):
                edits.append(
                    Edit(
                        op=str(item["op"]).strip(),
                        file=str(item["file"]).strip().removeprefix("./"),
                        old=str(item.get("old") or ""),
                        new=str(item.get("new") or ""),
                    )
                )
        raw_steps = answer.get("manual_steps") or []
        if isinstance(raw_steps, str):
            raw_steps = [raw_steps]
        steps = [str(s).strip() for s in raw_steps if str(s).strip()]
        evidence_line = str(answer.get("evidence_line") or "").strip()
        llm_category = FailureCategory.parse(answer.get("category"))
        llm_confidence = self._read_confidence(answer.get("confidence"))
        root_cause = str(answer.get("root_cause") or "").strip()
        fix_summary = str(answer.get("fix_summary") or "").strip()
        focused = self.propose_edit(evidence, category, root_cause, fix_summary, steps)
        if focused is not None:
            edits = [focused]

        agreement = 1.0 if llm_category == category else 0.3
        parts = {
            "llm": round(llm_confidence, 2),
            "classifier": round(0.5 * strength + 0.5 * agreement, 2),
            "similarity": similar[0]["similarity"] if similar else 0.0,
            "evidence": 1.0 if self._in_log(evidence_line, evidence) else 0.0,
        }
        return Diagnosis(
            category=category,
            root_cause=root_cause or "The model gave no cause.",
            confidence=self.calc_confidence(parts),
            evidence_line=evidence_line,
            fix_summary=fix_summary,
            manual_steps=steps[:4],
            proposed_edits=edits[:5],
            similar_fixes=similar,
            confidence_parts=parts,
            llm_category=llm_category.value if llm_category else "",
        )

    # ---- the one-line change ------------------------------------------------
    def propose_edit(self, evidence: Evidence, category: FailureCategory, root_cause: str,
                     fix_summary: str, steps: list[str]) -> Edit | None:
        """Ask the model one narrow question: which line changes, and to what?

        A small model answers this far more reliably than "write a patch": it only
        has to point at a numbered line and write the corrected line. The answer is
        then checked against the real file before it is used.
        """
        if category == FailureCategory.INFRASTRUCTURE or not evidence.config_files:
            return None
        if category == FailureCategory.DEPENDENCY and MISSING_MODULE.search(evidence.text()):
            return None  # the repair tool handles a missing package without the model
        files = {p: c for p, c in evidence.config_files.items() if not TEST_FILE.search(p)}
        files = files or dict(evidence.config_files)

        parts = [
            "A CI/CD pipeline failed.",
            f"Cause: {root_cause}",
            f"Planned fix: {fix_summary}",
        ]
        parts += [f"- {step}" for step in steps]
        parts += ["", "Key error lines:", evidence.signature(), "",
                  "These are the files, with line numbers:"]
        for path, content in files.items():
            numbered = [f"{n}: {line}" for n, line in enumerate(content.splitlines(), 1)]
            parts += [f"--- {path} ---", "\n".join(numbered[: self.max_file_lines]), "--- end ---"]
        parts += [
            "",
            "Choose the ONE existing line that must change to fix the failure, and write the",
            "full corrected line. Change as little as possible. If one changed line cannot",
            'fix it, answer with "line_number": 0.',
            'Reply in JSON: {"file": path, "line_number": number, "new_line": "corrected line"}',
        ]
        schema = {
            "type": "object",
            "properties": {
                "file": {"type": "string", "enum": list(files)},
                "line_number": {"type": "integer"},
                "new_line": {"type": "string"},
            },
            "required": ["file", "line_number", "new_line"],
        }
        try:
            answer = self.llm.ask_json("\n".join(parts), schema)
            number = int(answer.get("line_number") or 0)
        except Exception:
            return None  # the diagnosis is still useful without an automatic fix
        if number < 1:
            return None
        # The model sometimes returns the corrected line together with its neighbours.
        # Each line is checked on its own; lines that are already in the file are not
        # changes, and the remaining line that best matches a real line is the fix.
        existing = {line.strip() for content in files.values() for line in content.splitlines()}
        candidates = []
        for piece in str(answer.get("new_line") or "").splitlines():
            piece = LINE_PREFIX.sub("", piece).strip()
            if piece and piece not in existing:
                found = self._locate(files, str(answer.get("file") or ""), number, piece)
                if found is not None:
                    likeness = difflib.SequenceMatcher(None, found.old, found.new).ratio()
                    candidates.append((likeness, found))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    @staticmethod
    def _locate(files: dict[str, str], path: str, number: int, new_line: str) -> Edit | None:
        """Check the model's answer against the real files and build the edit.

        A corrected line looks a lot like the line it replaces. If the line the model
        pointed at does not, the model probably miscounted, so the closest line is used
        instead. If nothing is close, there is no safe one-line fix.
        """
        def likeness(line: str) -> float:
            return difflib.SequenceMatcher(None, line.strip(), new_line).ratio()

        lines = files.get(path, "").splitlines()
        if 1 <= number <= len(lines):
            pointed = lines[number - 1]
            if pointed.strip() == new_line:
                return None  # the model changed nothing
            if pointed.strip() and likeness(pointed) >= 0.6:
                return Edit("replace_line", path, old=pointed.strip(), new=new_line, line=number)

        best = (0.0, "", 0, "")
        for other_path, content in files.items():
            for index, line in enumerate(content.splitlines(), 1):
                if line.strip() and line.strip() != new_line and likeness(line) > best[0]:
                    best = (likeness(line), other_path, index, line.strip())
        if best[0] >= 0.75:
            return Edit("replace_line", best[1], old=best[3], new=new_line, line=best[2])
        return None

    @staticmethod
    def _read_confidence(value) -> float:
        """Accept 90, "90", "90%" or 0.9 and return a number between 0 and 1."""
        try:
            number = float(str(value).strip().rstrip("%"))
        except (TypeError, ValueError):
            return 0.5
        if 0 <= number <= 1:
            return number
        return max(0.0, min(100.0, number)) / 100

    @staticmethod
    def _in_log(line: str, evidence: Evidence) -> bool:
        """True if the line the model quoted as proof really is in the log."""
        quoted = _squash(line)
        return len(quoted) >= 8 and quoted in _squash(evidence.text())

    @staticmethod
    def calc_confidence(parts: dict) -> float:
        """Weighted mix of four signals, as a percentage between 5 and 99."""
        score = sum(WEIGHTS[name] * float(parts.get(name, 0.0)) for name in WEIGHTS)
        return round(max(5.0, min(99.0, score * 100)), 1)
