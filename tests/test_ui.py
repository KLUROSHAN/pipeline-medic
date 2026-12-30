"""The web page is run for real (without a browser) against a fake GitHub and a fake LLM."""
from __future__ import annotations

import pytest
from conftest import DEPENDENCY_LOG, ROOT, FakeGitHub, make_run
from streamlit.testing.v1 import AppTest
from test_flow import DEPENDENCY_ANSWER, broken, build_agent

import medic.agent
import medic.config


@pytest.fixture
def page(settings, monkeypatch):
    github = FakeGitHub(broken("dependency"), make_run(DEPENDENCY_LOG, ["Test"]))
    agent = build_agent(settings, github, DEPENDENCY_ANSWER)
    monkeypatch.setattr(medic.config.Settings, "load", classmethod(lambda cls: settings))
    monkeypatch.setattr(medic.agent, "TriageAgent", lambda _settings: agent)
    app = AppTest.from_file(str(ROOT / "app" / "ui.py"), default_timeout=30)
    app.run()
    try:
        yield app, agent, github
    finally:
        import streamlit as st
        st.cache_resource.clear()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def all_text(app) -> str:
    parts = [m.value for m in app.markdown] + [str(m.value) for m in app.metric]
    parts += [c.value for c in app.code] + [e.value for e in app.error]
    parts += [e.value for e in app.info] + [e.value for e in app.success]
    return "\n".join(str(p) for p in parts)


def test_page_shows_the_failed_run_and_walks_through_approval(page):
    app, agent, github = page
    assert not app.exception
    assert "run 101" in all_text(app)

    button(app, "Triage").click().run()
    assert not app.exception
    text = all_text(app)
    assert "Dependency" in text and "Waiting for your approval" in text
    assert "+requests" in text
    assert github.pull_requests == []

    button(app, "Approve and apply").click().run()
    assert not app.exception
    assert len(github.pull_requests) == 1
    assert "Pull request opened" in all_text(app)

    button(app, "Check the rerun").click().run()
    assert not app.exception
    assert "Fixed and verified" in all_text(app)
    assert agent.store.list()[0]["status"] == "verified"


def test_page_explains_what_is_missing_when_setup_is_not_finished(settings, monkeypatch):
    settings.github_token = ""
    settings.github_repo = ""
    monkeypatch.setattr(medic.config.Settings, "load", classmethod(lambda cls: settings))
    app = AppTest.from_file(str(ROOT / "app" / "ui.py"), default_timeout=30).run()
    assert not app.exception
    assert "GITHUB_TOKEN" in app.error[0].value and "GITHUB_REPO" in app.error[0].value
