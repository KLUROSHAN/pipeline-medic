"""Command line use, for when you do not want the web page.

    python -m medic.cli check              is everything set up?
    python -m medic.cli failures           list failed pipeline runs
    python -m medic.cli triage RUN_ID      diagnose one failed run
    python -m medic.cli approve INCIDENT   apply the proposed fix
    python -m medic.cli reject INCIDENT
    python -m medic.cli verify INCIDENT    wait for the rerun and check the fix
"""
from __future__ import annotations

import argparse
import sys

from .agent import TriageAgent
from .config import Settings
from .llm import LLMService


def check(settings: Settings) -> int:
    problems = settings.problems()
    ready, message = LLMService(settings).status()
    if not ready:
        problems.append(message)
    for problem in problems:
        print(f"[missing] {problem}")
    if not problems:
        print(f"[ok] Repository: {settings.github_repo}")
        print(f"[ok] {message}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        # A Windows terminal cannot print every character a model may write.
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="medic", description="Pipeline Medic")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("failures")
    for name in ("triage", "approve", "reject", "verify"):
        commands.add_parser(name).add_argument("number", type=int)
    args = parser.parse_args(argv)

    settings = Settings.load()
    if args.command == "check":
        return check(settings)
    problems = settings.problems()
    if problems:
        print("\n".join(problems))
        return 1

    agent = TriageAgent(settings)
    if args.command == "failures":
        for run in agent.client.list_failed_runs():
            print(f"{run.run_id}  {run.branch:<32}  {run.workflow}  {run.updated_at}")
    elif args.command == "triage":
        incident = agent.handle_failure(args.number, progress=lambda m: print(f"... {m}"))
        print(f"\nIncident {incident}\n{agent.notify_developer(incident)}")
        _, _, _, _, plan = agent.load(incident)
        if plan.diff:
            print(f"\n{plan.diff}")
        for step in plan.steps:
            print(f"- {step}")
    elif args.command == "approve":
        incident = agent.approve(args.number)
        _, _, _, _, plan = agent.load(args.number)
        print(f"Applied. {plan.pr_url or 'The failed jobs are running again.'}")
        print(f"Status: {incident['status']}. Next: python -m medic.cli verify {args.number}")
    elif args.command == "reject":
        agent.reject(args.number)
        print("Rejected. Nothing was changed.")
    elif args.command == "verify":
        print("Waiting for the pipeline to finish ...")
        result = agent.verify(args.number)
        print(f"{result['status'].upper()}: {result['detail']}")
        if result.get("run_url"):
            print(result["run_url"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
