"""The whole flow, from a failed run to a verified fix, against a fake GitHub."""
from __future__ import annotations

import sys

import pytest
from conftest import (DEPENDENCY_LOG, INFRA_LOG, ROOT, TEST_LOG, FakeGitHub, FakeLLM, demo_files,
                      make_run, tiny_embedder)

from medic.agent import TriageAgent
from medic.knowledge_base import KnowledgeBase
from medic.llm import LLMError

sys.path.insert(0, str(ROOT))
from tools.break_demo import SCENARIOS, break_demo  # noqa: E402

DEPENDENCY_ANSWER = {
    "category": "dependency",
    "root_cause": "The code imports requests, but requests is not in requirements.txt.",
    "evidence_line": "E   ModuleNotFoundError: No module named 'requests'",
    "fix_summary": "Add requests to requirements.txt.",
    "edits": [], "manual_steps": ["Add requests to demo_app/requirements.txt"], "confidence": 90,
}
TEST_ANSWER = {
    "category": "test",
    "root_cause": "apply_discount adds the discount instead of subtracting it.",
    "evidence_line": "E       assert 110.0 == 90.0",
    "fix_summary": "Subtract the discount in apply_discount.",
    "edits": [{"op": "replace_line", "file": "demo_app/shop/pricing.py",
               "old": "return round(price * (1 + percent / 100), 2)",
               "new": "return round(price * (1 - percent / 100), 2)"}],
    "manual_steps": ["Change + to - in apply_discount"], "confidence": 85,
}


def build_agent(settings, github, answer):
    kb = KnowledgeBase(settings.knowledge_file, settings.data_dir / "chroma", embed=tiny_embedder)
    agent = TriageAgent(settings, client=github, llm=FakeLLM(answer), knowledge_base=kb)
    agent.verifier.sleep = lambda seconds: None
    return agent


def broken(kind: str) -> dict[str, str]:
    files = demo_files()
    path, change, _ = SCENARIOS[kind]
    files[path] = change(files[path])
    return files


def test_dependency_failure_from_log_to_verified_fix(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]))
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    known_before = agent.knowledge_base.count()

    number = agent.handle_failure(101)
    incident, run, evidence, diagnosis, plan = agent.load(number)
    assert incident["status"] == "waiting_for_approval"
    assert diagnosis.category.value == "dependency"
    assert "demo_app/requirements.txt" in evidence.config_files
    assert plan.kind == "edit" and plan.risk_level == "low"
    assert "Failure type: dependency" in agent.notify_developer(number)
    assert github.pull_requests == [] and github.commits == 0, "nothing may change before approval"

    agent.approve(number)
    _, _, _, _, plan = agent.load(number)
    assert plan.branch == "medic/fix-101" and plan.pr_url
    pull = github.pull_requests[0]
    assert pull["head"] == "medic/fix-101" and pull["base"] == "demo/case"
    assert "ModuleNotFoundError" in pull["body"]
    fixed = github.files[github.branches["medic/fix-101"]]["demo_app/requirements.txt"]
    assert fixed.splitlines() == ["pytest==8.3.4", "requests"]
    assert github.files["sha-broken"]["demo_app/requirements.txt"] == "pytest==8.3.4\n", "the broken branch is untouched"

    result = agent.verify(number, timeout=5)
    assert result["status"] == "passed" and result["saved_to_knowledge_base"] is True
    assert agent.store.get(number)["status"] == "verified"
    assert agent.knowledge_base.count() == known_before + 1
    assert agent.store.mttr_report()["verified"] == 1


def test_test_failure_is_fixed_in_the_code_not_in_the_test(settings):
    github = FakeGitHub(broken("test"), make_run(TEST_LOG, ["Test"]))
    agent = build_agent(settings, github, TEST_ANSWER)
    number = agent.handle_failure(101)
    _, _, evidence, _, plan = agent.load(number)
    assert "demo_app/shop/pricing.py" in evidence.config_files, "the code under test must be read too"
    assert list(plan.new_files) == ["demo_app/shop/pricing.py"] and plan.risk_level == "medium"
    agent.approve(number)
    assert github.files[github.branches["medic/fix-101"]] == demo_files()


def test_rejecting_changes_nothing(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]))
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    number = agent.handle_failure(101)
    assert agent.reject(number)["status"] == "rejected"
    assert github.commits == 0 and github.pull_requests == [] and list(github.branches) == ["demo/case"]
    with pytest.raises(ValueError):
        agent.approve(number)


def test_fix_that_does_not_work_is_reported_and_not_saved(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]),
                        rerun_conclusion="failure", rerun_log=DEPENDENCY_LOG)
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    known_before = agent.knowledge_base.count()
    number = agent.handle_failure(101)
    agent.approve(number)
    result = agent.verify(number, timeout=5)
    assert result["status"] == "failed" and result["error_gone"] is False
    assert "still there" in result["detail"]
    assert agent.store.get(number)["status"] == "fix_failed"
    assert agent.knowledge_base.count() == known_before


def test_a_different_error_after_the_fix_is_told_apart(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]),
                        rerun_conclusion="failure", rerun_log=TEST_LOG)
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    number = agent.handle_failure(101)
    agent.approve(number)
    result = agent.verify(number, timeout=5)
    assert result["status"] == "failed" and result["error_gone"] is True
    assert "different reason" in result["detail"]


def test_infrastructure_failure_is_rerun_after_approval(settings):
    answer = {**DEPENDENCY_ANSWER, "category": "infrastructure",
              "root_cause": "The package server could not be reached.",
              "evidence_line": "Error: the package server could not be reached"}
    github = FakeGitHub(broken("infrastructure"), make_run(INFRA_LOG, ["Check infrastructure"]))
    agent = build_agent(settings, github, answer)
    number = agent.handle_failure(101)
    assert agent.load(number)[4].kind == "rerun"
    assert github.reruns == []
    agent.approve(number)
    assert github.reruns == [101] and github.commits == 0
    assert agent.verify(number, timeout=5)["status"] == "passed"


def test_verification_waits_while_the_pipeline_has_not_started(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]))
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    number = agent.handle_failure(101)
    agent.approve(number)
    github.list_runs = lambda **kwargs: []
    assert agent.verify(number, timeout=0)["status"] == "pending"
    assert agent.store.get(number)["status"] == "applied"


def test_llm_that_is_down_gives_a_clear_error_and_no_incident(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]))
    agent = build_agent(settings, github, LLMError("Could not reach Ollama"))
    with pytest.raises(LLMError):
        agent.handle_failure(101)
    assert agent.store.list() == []


@pytest.mark.parametrize("kind", list(SCENARIOS))
def test_every_demo_scenario_changes_the_demo_app_on_a_new_branch(kind):
    github = FakeGitHub(demo_files(), make_run("", [], branch="main"))
    branch = break_demo(github, kind)
    assert branch.startswith(f"demo/{kind}-")
    path = SCENARIOS[kind][0]
    assert github.files[github.branches[branch]][path] != demo_files()[path]
    assert github.files["sha-broken"] == demo_files(), "main is untouched"


# ---- the one-line change, asked as a separate narrow question -------------------
# This is the answer a small model really gave on the first live run: a correct
# diagnosis, but a file change that pointed at a test and had no old line.
BROKEN_EDIT_ANSWER = {**TEST_ANSWER, "edits": [{"op": "replace_line", "file": "demo_app/tests/test_cart.py",
                                                 "old": "", "new": "assert total == 106.2"}]}
FIXED_LINE = "return round(price * (1 - percent / 100), 2)"


def triage_test_failure(settings, second_answer):
    github = FakeGitHub(broken("test"), make_run(TEST_LOG, ["Test"]))
    agent = build_agent(settings, github, [BROKEN_EDIT_ANSWER, second_answer])
    number = agent.handle_failure(101)
    return agent, github, number, agent.load(number)[4]


def test_a_broken_patch_is_replaced_by_the_one_line_answer(settings):
    agent, github, number, plan = triage_test_failure(
        settings, {"file": "demo_app/shop/pricing.py", "line_number": 8, "new_line": FIXED_LINE})
    assert plan.kind == "edit" and list(plan.new_files) == ["demo_app/shop/pricing.py"]
    assert plan.new_files["demo_app/shop/pricing.py"] == demo_files()["demo_app/shop/pricing.py"]
    second_prompt = agent.llm.prompts[1]
    assert "8:     return round(price * (1 + percent / 100), 2)" in second_prompt
    assert "--- demo_app/tests/test_pricing.py ---" not in second_prompt, "tests are not offered for editing"


@pytest.mark.parametrize("answer", [
    {"file": "demo_app/shop/pricing.py", "line_number": 3, "new_line": FIXED_LINE},      # miscounted
    {"file": "demo_app/shop/cart.py", "line_number": 8, "new_line": FIXED_LINE},         # wrong file
    {"file": "demo_app/shop/pricing.py", "line_number": 8, "new_line": "8: " + FIXED_LINE},  # copied the number
], ids=["wrong line number", "wrong file", "line number copied into the line"])
def test_small_slips_in_the_one_line_answer_are_corrected(settings, answer):
    _, _, _, plan = triage_test_failure(settings, answer)
    assert plan.kind == "edit"
    assert plan.new_files == {"demo_app/shop/pricing.py": demo_files()["demo_app/shop/pricing.py"]}


@pytest.mark.parametrize("answer", [
    {"file": "demo_app/shop/pricing.py", "line_number": 0, "new_line": ""},
    {"file": "demo_app/shop/pricing.py", "line_number": 8, "new_line": "return round(price * (1 + percent / 100), 2)"},
    {"file": "demo_app/shop/pricing.py", "line_number": 8, "new_line": "import os; os.system('rm -rf /')"},
    {"file": "demo_app/shop/pricing.py", "line_number": "eight", "new_line": FIXED_LINE},
], ids=["model says no one-line fix", "line not changed", "unrelated line", "not a number"])
def test_one_line_answers_that_cannot_be_trusted_become_manual_steps(settings, answer):
    agent, github, number, plan = triage_test_failure(settings, answer)
    assert plan.kind == "manual" and plan.new_files == {}
    assert agent.store.get(number)["status"] == "needs_manual_fix"


def test_missing_package_does_not_spend_a_second_model_call(settings):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]))
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    agent.handle_failure(101)
    assert len(agent.llm.prompts) == 1


def test_the_right_one_of_two_identical_lines_is_changed():
    from medic.models import Edit
    from medic.remediation import apply_edit
    text = "x = 1\ny = 2\nx = 1\n"
    assert apply_edit(text, Edit("replace_line", "f.py", old="x = 1", new="x = 3", line=3)) == "x = 1\ny = 2\nx = 3\n"
    assert apply_edit(text, Edit("replace_line", "f.py", old="x = 1", new="x = 3")) == "x = 3\ny = 2\nx = 1\n"


# ---- found on the first live build demo ----------------------------------------
# The model answered with two lines (the corrected line plus the line below it) and
# pointed at the wrong line. The agent replaced one line with two and broke the file.
BUILD_ANSWER = {
    "category": "build", "root_cause": "A colon is missing at the end of the subtotal definition.",
    "evidence_line": "SyntaxError: expected ':'", "fix_summary": "Add the missing colon.",
    "edits": [], "manual_steps": ["Add ':' after 'def subtotal(self) -> float'"], "confidence": 80,
}
RETURN_LINE = "return round(sum(price * quantity for _, price, quantity in self.items), 2)"


def triage_build_failure(settings, second_answer, first_answer=BUILD_ANSWER):
    from conftest import BUILD_LOG
    github = FakeGitHub(broken("build"), make_run(BUILD_LOG, ["Build"]))
    agent = build_agent(settings, github, [first_answer, second_answer])
    number = agent.handle_failure(101)
    return agent, github, number, agent.load(number)[4]


@pytest.mark.parametrize("new_line", [
    "def subtotal(self) -> float:\n    " + RETURN_LINE,
    "14: def subtotal(self) -> float:\n15:     " + RETURN_LINE,
    "def subtotal(self) -> float:",
], ids=["two lines", "two numbered lines", "one line"])
def test_two_line_answer_pointing_at_the_wrong_line_still_gives_the_one_line_fix(settings, new_line):
    _, _, _, plan = triage_build_failure(
        settings, {"file": "demo_app/shop/cart.py", "line_number": 15, "new_line": new_line})
    assert plan.kind == "edit"
    assert plan.new_files == {"demo_app/shop/cart.py": demo_files()["demo_app/shop/cart.py"]}
    changed = [l for l in plan.diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    assert changed == ["-    def subtotal(self) -> float", "+    def subtotal(self) -> float:"]


def test_a_patch_with_two_lines_in_one_edit_is_refused(settings):
    bad = {**BUILD_ANSWER, "edits": [{"op": "replace_line", "file": "demo_app/shop/cart.py",
                                      "old": RETURN_LINE, "new": "def subtotal(self) -> float:\n    " + RETURN_LINE}]}
    _, github, _, plan = triage_build_failure(
        settings, {"file": "demo_app/shop/cart.py", "line_number": 0, "new_line": ""}, first_answer=bad)
    assert plan.kind == "manual" and github.commits == 0
    assert any("more than one line" in step for step in plan.steps)


def test_a_change_that_leaves_a_syntax_error_is_never_proposed(settings):
    # A plausible-looking one-line change that does not fix the missing colon.
    _, _, _, plan = triage_build_failure(
        settings, {"file": "demo_app/shop/cart.py", "line_number": 14, "new_line": "def subtotal(self) -> int"})
    assert plan.kind == "manual"
    assert any("syntax error" in step for step in plan.steps)


def test_broken_json_is_never_proposed(settings):
    from medic.remediation import syntax_problem
    assert syntax_problem("demo_app/deploy/config.json", '{"port": 8080,}') != ""
    assert syntax_problem("demo_app/deploy/config.json", '{"port": 8080}') == ""
    assert syntax_problem("notes.txt", "anything {") == ""
    assert syntax_problem("a.py", "def f()\n    return 1\n") != ""


def test_reruns_of_the_agents_own_fixes_are_not_listed_for_triage(settings):
    github = FakeGitHub(broken("build"), make_run("", ["Build"]))
    agent = build_agent(settings, github, BUILD_ANSWER)
    own = make_run("", ["Build"], branch="medic/fix-101")
    github.list_failed_runs = lambda limit=20: [own, github.failed_run]
    assert [run.branch for run in agent.failed_runs()] == ["demo/case"]
