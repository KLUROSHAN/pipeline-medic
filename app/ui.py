"""The Pipeline Medic web page: see failures, read the diagnosis, approve or reject the fix."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medic.agent import TriageAgent  # noqa: E402
from medic.config import Settings  # noqa: E402
from tools.break_demo import SCENARIOS, break_demo  # noqa: E402

st.set_page_config(page_title="Pipeline Medic", layout="wide")

STATUS_WORDS = {
    "waiting_for_approval": "Waiting for your approval",
    "needs_manual_fix": "Needs a manual fix",
    "applied": "Fix applied, waiting for the rerun",
    "verified": "Fixed and verified",
    "fix_failed": "The fix did not work",
    "rejected": "Rejected, nothing changed",
}


@st.cache_resource(show_spinner="Starting the agent ...")
def get_agent() -> TriageAgent:
    return TriageAgent(Settings.load())


def minutes(seconds) -> str:
    if seconds is None:
        return "no data yet"
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


settings = Settings.load()
st.title("Pipeline Medic")
st.caption("Finds out why a GitHub Actions pipeline failed, and fixes it after you approve.")

problems = settings.problems()
if problems:
    st.error("Setup is not finished:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.info("Open the file named .env in the project folder, fill it in, then reload this page.")
    st.stop()

try:
    agent = get_agent()
except Exception as error:  # shown to the user instead of a stack trace
    st.error(f"The agent could not start: {error}")
    st.stop()

with st.sidebar:
    st.subheader("Setup")
    st.write(f"Repository: `{settings.github_repo}`")
    llm_ready, llm_message = agent.llm.status()
    (st.success if llm_ready else st.error)(llm_message)
    st.write(f"Past fixes in the knowledge base: {agent.knowledge_base.count()}")
    if st.button("Reload"):
        st.session_state.pop("failed_runs", None)
        st.rerun()

tab_runs, tab_incident, tab_report, tab_knowledge = st.tabs(
    ["Failed runs", "Diagnosis and approval", "MTTR report", "Knowledge base"]
)

# ---------------------------------------------------------------- failed runs
with tab_runs:
    if "failed_runs" not in st.session_state:
        try:
            st.session_state.failed_runs = agent.failed_runs()
        except Exception as error:
            st.error(f"Could not read the runs from GitHub: {error}")
            st.session_state.failed_runs = []
    runs = st.session_state.failed_runs
    if not runs:
        st.info("No failed pipeline runs. Use the demo box below to create one.")
    for run in runs:
        incident = agent.store.find_by_run(run.repo, run.run_id)
        left, middle, right = st.columns([5, 3, 2])
        left.markdown(f"**{run.title or run.workflow}**  \n`{run.branch}` · [run {run.run_id}]({run.url})")
        middle.write(run.updated_at.replace("T", " ").replace("Z", " UTC"))
        again = bool(incident) and incident["status"] in ("needs_manual_fix", "rejected", "fix_failed")
        if incident:
            right.write(f"Incident {incident['id']}: {STATUS_WORDS.get(incident['status'], incident['status'])}")
        if (not incident or again) and right.button(
            "Triage again" if again else "Triage", key=f"triage-{run.run_id}", disabled=not llm_ready
        ):
            with st.status("Triaging the failure ...", expanded=True) as box:
                try:
                    number = agent.handle_failure(run.run_id, progress=box.write)
                except Exception as error:
                    box.update(label=f"Triage failed: {error}", state="error")
                    st.stop()
                box.update(label="Done. Open the 'Diagnosis and approval' tab.", state="complete")
            st.session_state.selected = number
            st.rerun()

    with st.expander("Demo: break the demo app on purpose"):
        st.write("Creates a new branch with one bad change. The pipeline on that branch "
                 "fails in about a minute. The main branch is not touched.")
        kind = st.selectbox("Failure type", list(SCENARIOS), format_func=lambda k: f"{k}: {SCENARIOS[k][2]}")
        if st.button("Create this failure"):
            try:
                branch = break_demo(agent.client, kind)
                st.success(f"Created branch {branch}. Wait a minute, then press Reload.")
            except (Exception, SystemExit) as error:
                st.error(f"Could not create the failure: {error}")

# ------------------------------------------------------ diagnosis and approval
with tab_incident:
    incidents = agent.store.list()
    if not incidents:
        st.info("Nothing triaged yet. Press Triage on a failed run.")
    else:
        ids = [i["id"] for i in incidents]
        chosen = st.session_state.get("selected", ids[0])
        number = st.selectbox(
            "Incident", ids, index=ids.index(chosen) if chosen in ids else 0,
            format_func=lambda n: next(
                f"{i['id']}: {i['category']} failure on {i['branch']}" for i in incidents if i["id"] == n
            ),
        )
        st.session_state.selected = number
        incident, run, evidence, diagnosis, plan = agent.load(number)
        status = incident["status"]

        st.markdown(f"Status: **{STATUS_WORDS.get(status, status)}** · "
                    f"[run {run.run_id}]({run.url}) on `{run.branch}`")
        a, b, c = st.columns(3)
        a.metric("Failure type", diagnosis.category.value.capitalize())
        b.metric("Confidence", f"{diagnosis.confidence:.0f}%")
        c.metric("Risk of the fix", plan.risk_level.capitalize())

        st.subheader("Cause")
        st.write(diagnosis.root_cause)
        if diagnosis.evidence_line:
            in_log = bool(diagnosis.confidence_parts.get("evidence"))
            st.write("Proof from the log:" if in_log else "Line the model pointed to:")
            st.code(diagnosis.evidence_line, language=None)
            if not in_log:
                st.caption("This exact line is not in the log, so it lowered the confidence. "
                           "See the evidence at the bottom of the page for the real log lines.")
        with st.expander("Why this confidence"):
            parts = diagnosis.confidence_parts
            st.write(
                f"- The model's own estimate: {parts.get('llm', 0):.0%}\n"
                f"- Classifier strength and agreement with the model: {parts.get('classifier', 0):.0%}\n"
                f"- Similarity to the closest past fix of this type: {parts.get('similarity', 0):.0%}\n"
                f"- The quoted proof line was found in the log: "
                f"{'yes' if parts.get('evidence') else 'no'}"
            )
            st.caption("The score mixes these four signals. It is a first version and has not "
                       "been calibrated on real data yet.")

        st.subheader("Proposed fix")
        st.write(plan.summary)
        if plan.kind == "edit":
            st.code(plan.diff, language="diff")
            st.caption(f"Made by: {plan.source}")
        elif plan.kind == "rerun":
            st.write("The agent will run the failed jobs again. No file is changed.")
        if plan.steps:
            st.write("Steps to fix it by hand:" if plan.kind != "rerun" else "Steps:")
            for step in plan.steps:
                st.write(f"- {step}")
        with st.expander("Risk check"):
            for reason in plan.risk_reasons:
                st.write(f"- {reason}")

        if status == "waiting_for_approval":
            approve, reject, _ = st.columns([2, 2, 6])
            if approve.button("Approve and apply", type="primary"):
                try:
                    agent.approve(number)
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not apply the fix: {error}")
            if reject.button("Reject"):
                agent.reject(number)
                st.rerun()
        elif status == "needs_manual_fix":
            st.warning("The agent has no safe automatic fix for this one. Follow the steps above.")
        elif status == "applied":
            if plan.pr_url:
                st.info(f"Pull request opened: {plan.pr_url}")
            if st.button("Check the rerun", type="primary"):
                with st.spinner("Waiting for the pipeline (up to 3 minutes) ..."):
                    try:
                        result = agent.verify(number, timeout=180)
                    except Exception as error:
                        st.error(f"Could not check the rerun: {error}")
                        st.stop()
                if result["status"] == "pending":
                    st.info(result["detail"] + " Press the button again in a moment.")
                else:
                    st.rerun()
        elif status == "verified":
            st.success(incident["verify_detail"] or "The pipeline passed.")
            if plan.pr_url:
                st.write(f"The fix is safe to merge: {plan.pr_url}")
        elif status == "fix_failed":
            st.error(incident["verify_detail"] or "The pipeline still fails.")
            st.write("Nothing was merged. Fix it by hand using the steps above.")
        elif status == "rejected":
            st.info("You rejected this fix. Nothing was changed.")

        if diagnosis.similar_fixes:
            with st.expander("Similar past fixes the agent looked at"):
                for fix in diagnosis.similar_fixes:
                    st.write(f"- {fix.get('similarity', 0):.0%} similar: {fix.get('root_cause', '')} "
                             f"Fix: {fix.get('fix_summary', '')}")
        with st.expander(f"Evidence: {evidence.metadata.get('kept_lines', 0)} of "
                         f"{evidence.metadata.get('total_log_lines', 0)} log lines kept"):
            st.code("\n".join(evidence.error_lines), language=None)

# ------------------------------------------------------------------- report
with tab_report:
    report = agent.store.mttr_report()
    a, b, c, d = st.columns(4)
    a.metric("Failures triaged", report["total"])
    b.metric("Fixes verified", report["verified"])
    c.metric("Mean time to resolution", minutes(report["mttr_seconds"]))
    d.metric("Average triage time", minutes(report["avg_triage_seconds"]))
    rate = report["fix_success_rate"]
    st.write("Fix success rate: " + ("no applied fixes yet" if rate is None else f"{rate:.0%} of applied fixes passed the rerun"))
    st.caption("Mean time to resolution runs from the moment the pipeline failed to the "
               "moment the rerun passed. It covers verified fixes only.")
    if report["by_category"]:
        st.dataframe(
            [{"Failure type": k, "Failures": v["total"], "Verified fixes": v["verified"]}
             for k, v in report["by_category"].items()],
            hide_index=True,
        )
    rows = [
        {"Incident": i["id"], "Type": i["category"], "Branch": i["branch"],
         "Confidence": f"{i['confidence']:.0f}%", "Risk": i["risk"],
         "Status": STATUS_WORDS.get(i["status"], i["status"]), "Failed at": i["failed_at"]}
        for i in agent.store.list()
    ]
    if rows:
        st.dataframe(rows, hide_index=True)

# --------------------------------------------------------------- knowledge
with tab_knowledge:
    st.write("Past failures and their fixes. The agent searches these before it asks the model. "
             "A fix is added here only after its rerun passed.")
    st.dataframe(
        [{"Type": f.get("category"), "Error": f.get("error_signature", "")[:120],
          "Fix": f.get("fix_summary"), "Source": f.get("source", "seed")}
         for f in agent.knowledge_base.past_fixes],
        hide_index=True,
    )
