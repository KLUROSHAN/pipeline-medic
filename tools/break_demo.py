"""Break the demo app on purpose, so the agent has a real failed pipeline to work on.

    python tools/break_demo.py dependency
    python tools/break_demo.py all

Each run makes a new branch named demo/<type>-<time> on GitHub with one bad change.
GitHub Actions then runs the pipeline on that branch, and it fails. The main branch
is never touched.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medic.config import Settings  # noqa: E402
from medic.github_client import GitHubClient  # noqa: E402


def _replace(old: str, new: str):
    def change(text: str) -> str:
        if old not in text:
            raise SystemExit(f"Could not find {old!r}. Is the demo app already changed on main?")
        return text.replace(old, new, 1)
    return change


# type -> (file to change, how to change it, what the change is)
SCENARIOS = {
    "build": (
        "demo_app/shop/cart.py",
        _replace("def subtotal(self) -> float:", "def subtotal(self) -> float"),
        "remove a colon, so the code no longer compiles",
    ),
    "test": (
        "demo_app/shop/pricing.py",
        _replace("price * (1 - percent / 100)", "price * (1 + percent / 100)"),
        "make the discount add money instead of taking it off",
    ),
    "dependency": (
        "demo_app/requirements.txt",
        _replace("requests==2.32.3\n", ""),
        "remove the requests package from requirements.txt",
    ),
    "infrastructure": (
        "demo_app/ci/service.json",
        _replace('"simulate_outage_on_first_attempt": false', '"simulate_outage_on_first_attempt": true'),
        "simulate a package server that is down on the first attempt",
    ),
    "deployment": (
        "demo_app/deploy/config.json",
        _replace('"environment": "staging"', '"environment": "stagging"'),
        "misspell the environment name in the deploy settings",
    ),
}


def break_demo(client: GitHubClient, kind: str) -> str:
    path, change, description = SCENARIOS[kind]
    main = client.default_branch()
    main_sha = client.branch_sha(main)
    text, _ = client.get_file(path, main_sha)
    commit = client.commit_files(main_sha, {path: change(text)}, f"Demo: {description}")
    branch = f"demo/{kind}-{time.strftime('%m%d-%H%M%S')}"
    client.create_branch(branch, commit)
    return branch


def main() -> int:
    kinds = sys.argv[1:]
    if kinds == ["all"]:
        kinds = list(SCENARIOS)
    if not kinds or any(kind not in SCENARIOS for kind in kinds):
        print(__doc__)
        print("Types:", ", ".join(SCENARIOS), "or all")
        return 1
    settings = Settings.load()
    problems = settings.problems()
    if problems:
        print("\n".join(problems))
        return 1
    client = GitHubClient(settings.github_token, settings.github_repo)
    for kind in kinds:
        branch = break_demo(client, kind)
        print(f"{kind}: created branch {branch} ({SCENARIOS[kind][2]})")
    print("The pipeline fails in about a minute. Then open the Pipeline Medic page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
