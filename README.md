# Pipeline Medic

An AI agent for CI/CD pipeline failures. When a GitHub Actions pipeline fails, the agent
reads the log, says what type of failure it is, finds the cause, and proposes a fix.
After a developer approves, it opens a pull request with the fix and checks that the
pipeline passes.

Nothing is changed without approval, and nothing is merged by the agent.

It builds on the LogSage paper (Xu et al., 2025) and adds five things: fixed failure
types, a confidence score, search of past fixes by failure type, fixes through pull
requests, and a check that the original error is gone.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Collect | Download the log and files of the failed run | `medic/github_client.py` |
| 2. Clean | Remove timestamps, noise and secrets; keep the error lines | `medic/log_processor.py` |
| 3. Sort | Pick one of five types: build, test, dependency, infrastructure, deployment | `medic/classifier.py` |
| 4. Find the cause | Search similar past fixes of that type, then ask the LLM | `medic/knowledge_base.py`, `medic/analyzer.py` |
| 5. Suggest a fix | Fix plan, confidence score and risk level | `medic/remediation.py` |
| 6. Approval | The developer approves or rejects on the web page | `app/ui.py` |
| 7. Apply | New branch and pull request (or a rerun for infrastructure failures) | `medic/remediation.py` |
| 8. Verify | Wait for the pipeline, check the error is gone, save the fix for reuse | `medic/verifier.py` |

`medic/agent.py` (the `TriageAgent`) runs these steps in order. The class names match the
class diagram in the project review.

Everything runs on your laptop except the pipelines, which run on GitHub.

## Set up

You need three things installed first:

- **Python 3.10 or newer**: https://www.python.org/downloads/ (on Windows, tick "Add Python to PATH")
- **Git**: https://git-scm.com/downloads
- **Ollama**: https://ollama.com/download (open it once after installing)

Then, in a terminal inside the project folder:

| | Mac | Windows |
|---|---|---|
| Set up (one time) | `python3 install.py` | `python install.py` |
| Check | `python3 run.py check` | `python run.py check` |
| Start | `python3 run.py` | `python run.py` |

`install.py` creates a private Python environment, installs the packages, creates your
`.env` file, downloads the AI model (about 2 GB) and builds the search index.

Open `.env` and fill in two lines:

```
GITHUB_TOKEN=your token
GITHUB_REPO=your-github-name/pipeline-medic
```

Create the token at https://github.com/settings/tokens (classic token, scopes `repo` and
`workflow`). The `.env` file stays on your laptop and is never uploaded.

## Try it

1. Start the page: `python3 run.py` (Mac) or `python run.py` (Windows).
2. Open "Demo: break the demo app on purpose", pick a failure type and create it.
   This makes a new branch with one bad change. The main branch is not touched.
3. Wait about a minute, press **Reload**, then press **Triage** on the failed run.
4. Read the diagnosis on the "Diagnosis and approval" tab and press **Approve and apply**.
5. Press **Check the rerun**. When the pipeline passes, the fix is marked verified and
   saved to the knowledge base. Merge the pull request on GitHub yourself.

The five demo failures:

| Type | What is broken | How the agent fixes it |
|---|---|---|
| dependency | `requests` removed from `requirements.txt` | Repair tool adds the package |
| test | Discount formula uses `+` instead of `-` | LLM proposes a one-line code change |
| build | A colon removed, so the code does not compile | LLM proposes a one-line code change |
| deployment | Environment name misspelled in the deploy settings | LLM proposes a one-line settings change |
| infrastructure | Simulated server outage on the first attempt | Reruns the failed jobs, changes no file |

## Commands

Use `python3` on a Mac and `python` on Windows.

```
python run.py                    open the web page
python run.py check              is everything set up?
python run.py break dependency   break the demo app (or build, test, infrastructure, deployment, all)
python run.py failures           list failed runs
python run.py triage RUN_ID      diagnose a run in the terminal
python run.py approve N          apply the fix of incident N
python run.py verify N           wait for the rerun and check it
python run.py test               run the agent's own tests
python run.py evaluate           measure the classifier on labelled failures
```

## Safety rules built in

- No file is changed and no pull request is opened before approval.
- Fixes go to a separate branch (`medic/fix-...`). The agent never merges.
- The agent may only change files listed in `ALLOWED_FIX_PATHS` in `.env`. Workflow files,
  `.env` files and key files are always blocked.
- It only makes single-line changes to files it has read. Anything bigger becomes manual steps.
- A change that would leave a Python or JSON file with a syntax error is never proposed.
- Infrastructure failures are rerun, never "fixed" by editing code.
- A change to a test file is marked high risk, because it can hide a real bug.
- Tokens and passwords are removed from logs before the LLM sees them.

## The confidence score

The score mixes four signals: the model's own estimate (35%), how clearly the classifier
decided and whether the model agrees (25%), how similar the closest past fix is (20%), and
whether the log line the model quoted as proof is really in the log (20%).

These weights are a first version. They have not been calibrated on real data yet.
`python run.py evaluate` reports the calibration error once diagnoses have been marked
right or wrong.

## What is measured, and what is not yet

- `evaluation/labelled_failures.jsonl` holds 10 sample failures written for this project.
  They show that the evaluation tool works. They are too few and too clean to be a result.
- The next step is to label real failures (for example a sample of the 367 in the LogSage
  dataset) with the five types and run the evaluation on those.
- The MTTR report on the web page fills in as you triage and fix failures.
- The 15 starter entries in `knowledge/past_fixes.jsonl` are common failures written by
  hand. Entries with source `verified` are fixes this agent applied and checked.

## Working as a team (Mac and Windows)

- Share the project through GitHub: your teammate runs `git clone`, then `install.py`.
- Do not copy the `.venv` or `data` folders between laptops. Each laptop builds its own.
- Each person has their own `.env` and their own GitHub token. The teammate needs to be
  added as a collaborator on the repository.
- `knowledge/past_fixes.jsonl` is shared through Git. After a verified fix, commit that
  file so the other laptop learns the fix too.
- Every push to `main` runs the tests on Mac and Windows (`.github/workflows/agent-tests.yml`).

## Project layout

```
medic/            the agent (one file per class in the class diagram)
app/ui.py         the web page (Streamlit)
demo_app/         a small shop app with its own pipeline, used for the demo
tools/            break_demo.py and evaluate.py
knowledge/        past fixes, shared through Git
evaluation/       labelled failures for measuring the classifier
tests/            tests that run without network, GitHub or an LLM
.github/workflows demo-ci.yml (the demo pipeline) and agent-tests.yml
install.py        one-time setup
run.py            start the page or run a command
```

## Using a different model

The default is `llama3.2:3b` through Ollama, which fits an 8 GB laptop. To change it, edit
`LLM_MODEL` in `.env` and run `ollama pull <model>`. To use an online model instead, set
`LLM_PROVIDER=online`, `LLM_BASE_URL` and `LLM_API_KEY` (any OpenAI-compatible service).
