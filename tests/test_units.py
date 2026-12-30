"""Tests for the single modules."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import DEPENDENCY_LOG, INFRA_LOG, ROOT, TEST_LOG, FakeLLM, demo_files, make_run

from medic.analyzer import RootCauseAnalyzer
from medic.classifier import FailureClassifier
from medic.llm import LLMError, parse_json
from medic.log_processor import LogProcessor, find_related_files
from medic.metrics import classification_report, expected_calibration_error
from medic.models import Diagnosis, Edit, Evidence, FailureCategory
from medic.remediation import EditError, RemediationManager, apply_edit
from medic.store import IncidentStore

C = FailureCategory


# ---- LogProcessor --------------------------------------------------------
def test_evidence_keeps_the_error_and_drops_the_noise():
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    text = evidence.text()
    assert "ModuleNotFoundError: No module named 'requests'" in text
    assert "Successfully installed" not in text
    assert "2026-12-30T" not in text
    assert any("ModuleNotFoundError" in line for line in evidence.metadata["key_lines"])
    assert evidence.metadata["kept_lines"] < evidence.metadata["total_log_lines"]


def test_secrets_are_removed_before_anything_else_sees_the_log():
    raw = "token=abc123secretvalue\nAuthorization: Bearer abcdefghijklmnopqrstuvwxyz\nghp_" + "a" * 36
    cleaned = "\n".join(LogProcessor().clean_logs(raw))
    assert "abc123secretvalue" not in cleaned
    assert "abcdefghijklmnopqrstuvwxyz" not in cleaned
    assert "ghp_" not in cleaned
    assert cleaned.count("[REDACTED]") == 3


def test_windows_line_endings_do_not_break_the_log():
    evidence = LogProcessor().extract_evidence(make_run(TEST_LOG.replace("\n", "\r\n"), ["Test"]))
    assert all(not line.endswith("\r") for line in evidence.error_lines)


def test_related_files_are_found_from_the_error_lines():
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    found = find_related_files(evidence.text(), sorted(demo_files()))
    assert "demo_app/shop/currency.py" in found
    assert "demo_app/tests/test_currency.py" in found


# ---- FailureClassifier ---------------------------------------------------
def labelled_cases():
    path = ROOT / "evaluation" / "labelled_failures.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("case", labelled_cases(), ids=lambda c: f"{c['category']}-{c['failed_steps'][0]}")
def test_classifier_on_labelled_samples(case):
    run = make_run(case["log"], case["failed_steps"])
    category, strength = FailureClassifier().classify(LogProcessor().extract_evidence(run))
    assert category.value == case["category"]
    assert 0 < strength <= 1


def test_missing_package_during_tests_is_a_dependency_failure_not_a_test_failure():
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    assert FailureClassifier().classify(evidence)[0] == C.DEPENDENCY


def test_unclear_failure_is_decided_by_the_llm():
    evidence = Evidence(error_lines=["something odd happened"], metadata={"failed_steps": []})
    llm = FakeLLM({"category": "deployment"})
    assert FailureClassifier(llm).classify(evidence)[0] == C.DEPLOYMENT
    assert len(llm.prompts) == 1


def test_clear_failure_does_not_spend_an_llm_call():
    llm = FakeLLM({"category": "build"})
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    FailureClassifier(llm).classify(evidence)
    assert llm.prompts == []


# ---- LLM answers ---------------------------------------------------------
def test_json_is_read_even_with_text_around_it():
    assert parse_json('Sure! {"category": "test"} Hope it helps.') == {"category": "test"}
    with pytest.raises(LLMError):
        parse_json("no json here")


# ---- RootCauseAnalyzer ---------------------------------------------------
def test_diagnosis_uses_past_fixes_of_the_same_type(knowledge_base):
    llm = FakeLLM({
        "category": "dependency", "root_cause": "The requests package is not installed.",
        "evidence_line": "E   ModuleNotFoundError: No module named 'requests'",
        "fix_summary": "Add requests.", "edits": [], "manual_steps": ["Add requests"], "confidence": 90,
    })
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    diagnosis = RootCauseAnalyzer(llm, knowledge_base).diagnose(evidence, C.DEPENDENCY, 0.9)
    assert diagnosis.similar_fixes and all(f["category"] == "dependency" for f in diagnosis.similar_fixes)
    assert "Similar failures that were fixed before" in llm.prompts[0]
    assert diagnosis.confidence_parts["evidence"] == 1.0
    assert 60 <= diagnosis.confidence <= 99


def test_confidence_drops_when_the_proof_is_made_up_and_the_model_disagrees(knowledge_base):
    answer = {"category": "test", "root_cause": "x", "evidence_line": "this line is not in the log",
              "fix_summary": "y", "edits": [], "manual_steps": [], "confidence": 90}
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    weak = RootCauseAnalyzer(FakeLLM(answer), knowledge_base).diagnose(evidence, C.DEPENDENCY, 0.9)
    answer.update(category="dependency", evidence_line="ModuleNotFoundError: No module named 'requests'")
    strong = RootCauseAnalyzer(FakeLLM(answer), knowledge_base).diagnose(evidence, C.DEPENDENCY, 0.9)
    assert weak.confidence_parts["evidence"] == 0.0
    assert weak.confidence < strong.confidence - 20


# ---- edits ---------------------------------------------------------------
def test_replace_line_keeps_the_indentation():
    code = "def f():\n    return 1 + 1\n"
    assert apply_edit(code, Edit("replace_line", "f.py", "return 1 + 1", "return 2")) == "def f():\n    return 2\n"


def test_add_and_delete_line():
    assert apply_edit("a\nb\n", Edit("add_line", "r.txt", new="c")) == "a\nb\nc\n"
    assert apply_edit("a\nb\n", Edit("delete_line", "r.txt", old="a")) == "b\n"
    assert apply_edit("a\r\nb\r\n", Edit("add_line", "r.txt", new="c")) == "a\r\nb\r\nc\r\n"


def test_edits_that_do_not_fit_are_refused():
    with pytest.raises(EditError):
        apply_edit("a\n", Edit("replace_line", "r.txt", "missing", "x"))
    with pytest.raises(EditError):
        apply_edit("a\n", Edit("add_line", "r.txt", new="a"))
    with pytest.raises(EditError):
        apply_edit("a\n", Edit("rewrite_everything", "r.txt"))


# ---- RemediationManager --------------------------------------------------
def manager(settings):
    return RemediationManager(client=None, settings=settings)


def diagnosis(category, edits=(), confidence=85.0):
    return Diagnosis(category=category, root_cause="cause", confidence=confidence,
                     fix_summary="fix it", manual_steps=["do it by hand"], proposed_edits=list(edits))


def test_missing_package_is_fixed_by_the_repair_tool(settings):
    files = demo_files()
    files["demo_app/requirements.txt"] = "pytest==8.3.4\n"
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    plan = manager(settings).create_fix(diagnosis(C.DEPENDENCY), evidence, files)
    assert plan.kind == "edit" and plan.source == "repair tool"
    assert plan.new_files == {"demo_app/requirements.txt": "pytest==8.3.4\nrequests\n"}
    assert "+requests" in plan.diff
    assert plan.risk_level == "low"


def test_infrastructure_failure_is_rerun_and_never_edited(settings):
    edit = Edit("replace_line", "demo_app/ci/service.json",
                '"simulate_outage_on_first_attempt": true', '"simulate_outage_on_first_attempt": false')
    files = {"demo_app/ci/service.json": '{\n  "simulate_outage_on_first_attempt": true\n}\n'}
    evidence = LogProcessor().extract_evidence(make_run(INFRA_LOG, ["Check infrastructure"]))
    plan = manager(settings).create_fix(diagnosis(C.INFRASTRUCTURE, [edit]), evidence, files)
    assert plan.kind == "rerun" and plan.new_files == {} and plan.risk_level == "low"


def test_llm_edit_to_program_code_is_medium_risk(settings):
    files = demo_files()
    files["demo_app/shop/pricing.py"] = files["demo_app/shop/pricing.py"].replace("1 - percent", "1 + percent")
    edit = Edit("replace_line", "demo_app/shop/pricing.py",
                "return round(price * (1 + percent / 100), 2)", "return round(price * (1 - percent / 100), 2)")
    evidence = LogProcessor().extract_evidence(make_run(TEST_LOG, ["Test"]))
    plan = manager(settings).create_fix(diagnosis(C.TEST, [edit]), evidence, files)
    assert plan.kind == "edit" and plan.source == "llm" and plan.risk_level == "medium"
    assert plan.new_files["demo_app/shop/pricing.py"] == demo_files()["demo_app/shop/pricing.py"]


def test_changing_a_test_is_high_risk(settings):
    edit = Edit("replace_line", "demo_app/tests/test_pricing.py",
                "assert apply_discount(100, 10) == 90.0", "assert apply_discount(100, 10) == 110.0")
    evidence = LogProcessor().extract_evidence(make_run(TEST_LOG, ["Test"]))
    plan = manager(settings).create_fix(diagnosis(C.TEST, [edit]), evidence, demo_files())
    assert plan.risk_level == "high"
    assert any("test" in reason.lower() for reason in plan.risk_reasons)


@pytest.mark.parametrize("path", [".github/workflows/demo-ci.yml", ".env", "src/app.py", "config/secrets.json"])
def test_files_outside_the_allowed_list_are_never_changed(settings, path):
    edit = Edit("add_line", path, new="anything")
    evidence = LogProcessor().extract_evidence(make_run(TEST_LOG, ["Test"]))
    plan = manager(settings).create_fix(diagnosis(C.TEST, [edit]), evidence, {path: "x\n"})
    assert plan.kind == "manual" and plan.risk_level == "none"
    assert any("not allowed" in step for step in plan.steps)


def test_edit_to_a_file_the_agent_never_read_becomes_manual_steps(settings):
    edit = Edit("add_line", "demo_app/unknown.txt", new="x")
    evidence = LogProcessor().extract_evidence(make_run(TEST_LOG, ["Test"]))
    assert manager(settings).create_fix(diagnosis(C.TEST, [edit]), evidence, {}).kind == "manual"


# ---- KnowledgeBase -------------------------------------------------------
def test_search_is_limited_to_the_failure_type(knowledge_base):
    query = "ModuleNotFoundError: No module named 'flask'"
    best = knowledge_base.search(query, C.DEPENDENCY, k=1)[0]
    assert best["id"] == "seed-001" and best["similarity"] > 0.3
    assert all(f["category"] == "build" for f in knowledge_base.search(query, C.BUILD, k=3))


def test_saved_fix_is_found_again_and_not_stored_twice(knowledge_base, settings):
    record = {"category": "deployment", "error_signature": "HelmError: chart version mismatch in release",
              "root_cause": "The chart version is wrong.", "fix_summary": "Set the right chart version."}
    before = knowledge_base.count()
    assert knowledge_base.save_fix(record) is True
    assert knowledge_base.save_fix(record) is False
    assert knowledge_base.count() == before + 1
    assert knowledge_base.search("HelmError: chart version mismatch", C.DEPLOYMENT, k=1)[0]["source"] == "verified"
    last = json.loads(Path(settings.knowledge_file).read_text(encoding="utf-8").splitlines()[-1])
    assert last["fix_summary"] == "Set the right chart version."


def test_a_second_laptop_builds_its_index_from_the_shared_file(knowledge_base, settings, tmp_path):
    from conftest import tiny_embedder
    from medic.knowledge_base import KnowledgeBase
    other = KnowledgeBase(settings.knowledge_file, tmp_path / "other-laptop", embed=tiny_embedder)
    assert other.count() == knowledge_base.count() == 15


# ---- metrics and store ---------------------------------------------------
def test_classification_report():
    report = classification_report(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert report["accuracy"] == 0.75
    assert report["labels"]["a"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3), "count": 2}
    assert report["labels"]["b"]["precision"] == pytest.approx(2 / 3)


def test_calibration_error():
    assert expected_calibration_error([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
                                      [True] * 9 + [False]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9, 0.9], [False, False]) == pytest.approx(0.9)


def test_mttr_counts_only_verified_fixes(tmp_path):
    store = IncidentStore(tmp_path / "db" / "incidents.db")
    a = store.create(repo="r", run_id=1, category="test", status="verified", triage_seconds=30,
                     failed_at="2026-12-30T09:00:00Z", verified_at="2026-12-30T09:05:00Z")
    store.create(repo="r", run_id=2, category="test", status="fix_failed", triage_seconds=50,
                 failed_at="2026-12-30T09:00:00Z")
    store.create(repo="r", run_id=3, category="build", status="rejected", failed_at="2026-12-30T09:00:00Z")
    report = store.mttr_report()
    assert report["mttr_seconds"] == 300 and report["avg_triage_seconds"] == 40
    assert report["fix_success_rate"] == 0.5
    assert report["by_category"] == {"test": {"total": 2, "verified": 1}, "build": {"total": 1, "verified": 0}}
    assert store.find_by_run("r", 1)["id"] == a
    with pytest.raises(KeyError):
        store.update(a, not_a_column=1)


def test_untidy_model_answers_are_still_read(knowledge_base):
    answer = {"category": "Dependency", "root_cause": "missing package", "evidence_line": "",
              "fix_summary": "add it", "edits": {"op": "add_line"}, "manual_steps": "add the package",
              "confidence": "80%"}
    evidence = LogProcessor().extract_evidence(make_run(DEPENDENCY_LOG, ["Test"]))
    diagnosis = RootCauseAnalyzer(FakeLLM(answer), knowledge_base).diagnose(evidence, C.DEPENDENCY, 0.9)
    assert diagnosis.proposed_edits == [] and diagnosis.manual_steps == ["add the package"]
    assert diagnosis.confidence_parts["llm"] == 0.8 and diagnosis.llm_category == "dependency"
    assert RootCauseAnalyzer._read_confidence(0.9) == 0.9
    assert RootCauseAnalyzer._read_confidence("unsure") == 0.5


def test_installed_tokenizers_version_works_with_the_search_model():
    # chromadb's built-in embedding model needs these two functions.
    # tokenizers 1.0 removed them, so requirements.txt keeps tokenizers below 1.
    from tokenizers import Tokenizer
    assert hasattr(Tokenizer, "enable_truncation") and hasattr(Tokenizer, "enable_padding")
