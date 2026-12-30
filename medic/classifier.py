"""FailureClassifier: sorts a failure into one of the five types."""
from __future__ import annotations

import re

from .models import Evidence, FailureCategory

C = FailureCategory

# (pattern, weight) per type. Weights were chosen by hand and are a starting point;
# evaluate.py measures how well they work on labelled failures.
RULES: dict[FailureCategory, list[tuple[str, int]]] = {
    C.DEPENDENCY: [
        (r"ModuleNotFoundError|No module named", 8),
        (r"ImportError: cannot import name", 5),
        (r"Could not find a version that satisfies|No matching distribution", 8),
        (r"ResolutionImpossible|conflicting dependencies|version conflict", 7),
        (r"npm ERR! (404|code ERESOLVE|code ETARGET)|Cannot find module", 7),
        (r"Could not resolve dependencies|package .* (is )?not (found|installed)", 6),
        (r"requirements.*\.txt|package(-lock)?\.json|pom\.xml", 1),
    ],
    C.BUILD: [
        (r"SyntaxError|IndentationError|TabError", 8),
        (r"(?i)compil(e|ation) (error|failed)|error: could not compile", 7),
        (r"error TS\d+|cannot find symbol|undefined reference to", 7),
        (r"BUILD FAILED|make: \*\*\*|gcc: error|error: expected", 6),
        (r"(?i)\bcompileall\b|\*\*\* Error compiling", 5),
    ],
    C.TEST: [
        (r"AssertionError|^E\s+assert ", 7),
        (r"(?m)^FAILED \S+::|=+ .*\d+ failed", 6),
        (r"(?i)\d+ (tests? )?failed|Tests run:.*Failures: [1-9]|expected .* but (got|was)", 5),
        (r"(?i)short test summary", 2),
    ],
    C.INFRASTRUCTURE: [
        (r"(?i)timed? ?out|ETIMEDOUT|deadline exceeded", 6),
        (r"(?i)connection (refused|reset)|ECONNRESET|ECONNREFUSED|network is unreachable", 7),
        (r"(?i)could not resolve host|temporary failure in name resolution|getaddrinfo", 7),
        (r"(?i)no space left on device|out of memory|oom-?killed|\bKilled\b", 7),
        (r"(?i)runner .* (lost|shutdown)|lost communication with the server", 8),
        (r"(?i)\b50[234]\b.*(error|gateway|unavailable)|service unavailable|rate limit", 5),
        (r"Max retries exceeded|ConnectionError|ConnectTimeout", 6),
    ],
    C.DEPLOYMENT: [
        (r"(?i)DeployError|deploy(ment)? (failed|error)", 8),
        (r"(?i)\b(kubectl|helm|terraform|ansible)\b.*(error|failed)", 6),
        (r"(?i)rollout .* (failed|timed out)|health ?check failed|readiness probe", 7),
        (r"(?i)denied: requested access|permission denied \(publickey\)|invalid credentials", 5),
        (r"(?i)missing required (setting|variable|secret)|invalid (deploy|release) config", 5),
    ],
}

STEP_HINTS = {
    C.DEPLOYMENT: r"(?i)deploy|release|publish|rollout",
    C.TEST: r"(?i)\btests?\b|pytest|unit|integration",
    C.BUILD: r"(?i)build|compile|lint",
    C.DEPENDENCY: r"(?i)install|dependenc|restore",
    C.INFRASTRUCTURE: r"(?i)set ?up|checkout|service|infrastructure|runner",
}


class FailureClassifier:
    def __init__(self, llm=None):
        self.model_name = "rules+llm" if llm else "rules"
        self.llm = llm

    def scores(self, evidence: Evidence) -> dict[FailureCategory, int]:
        text = evidence.text()
        result = {}
        for category, rules in RULES.items():
            result[category] = sum(
                weight for pattern, weight in rules if re.search(pattern, text, re.MULTILINE)
            )
        for step in evidence.metadata.get("failed_steps", []):
            for category, pattern in STEP_HINTS.items():
                if re.search(pattern, step):
                    result[category] += 2
        return result

    def classify(self, evidence: Evidence) -> tuple[FailureCategory, float]:
        """Return (type, strength). Strength is between 0 and 1."""
        scores = self.scores(evidence)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        (best, top), (_, second) = ranked[0], ranked[1]
        strength = 0.0 if top == 0 else round(min(1.0, (top - second) / top + top / 40), 2)

        if (top < 4 or strength < 0.3) and self.llm is not None:
            voted = self._ask_llm(evidence)
            if voted is not None:
                return voted, 0.5 if voted != best else max(strength, 0.6)
        if top == 0:
            return C.BUILD, 0.0
        return best, strength

    def _ask_llm(self, evidence: Evidence) -> FailureCategory | None:
        names = ", ".join(item.value for item in C)
        prompt = (
            "A CI/CD pipeline failed. Choose the one failure type that fits best.\n"
            f"Types: {names}.\n"
            f"Failed step: {', '.join(evidence.metadata.get('failed_steps', [])) or 'unknown'}\n"
            f"Error lines:\n{evidence.signature()}\n\n"
            'Answer in JSON like {"category": "test"}.'
        )
        schema = {
            "type": "object",
            "properties": {"category": {"type": "string", "enum": [i.value for i in C]}},
            "required": ["category"],
        }
        try:
            answer = self.llm.ask_json(prompt, schema)
        except Exception:
            return None
        return C.parse(answer.get("category"))
