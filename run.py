"""Start Pipeline Medic. Works the same on Mac and Windows.

    python run.py                 open the web page
    python run.py check           is everything set up?
    python run.py break TYPE      break the demo app (build, test, dependency,
                                  infrastructure, deployment, or all)
    python run.py test            run the agent's own tests
    python run.py evaluate        measure the classifier on labelled failures
    python run.py failures | triage N | approve N | reject N | verify N

On a Mac, type python3 instead of python.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
PORT = "8501"


def main() -> int:
    if not PYTHON.exists():
        print("Run install.py first:  python install.py   (python3 on a Mac)")
        return 1
    args = sys.argv[1:]
    python = str(PYTHON)

    if not args:
        url = f"http://localhost:{PORT}"
        print(f"Opening {url}  (press Ctrl+C here to stop)")
        threading.Timer(3, webbrowser.open, [url]).start()
        command = [python, "-m", "streamlit", "run", "app/ui.py", "--server.port", PORT]
    elif args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    elif args[0] == "break":
        command = [python, "tools/break_demo.py", *args[1:]]
    elif args[0] == "test":
        command = [python, "-m", "pytest", "tests", "-q", *args[1:]]
    elif args[0] == "evaluate":
        command = [python, "tools/evaluate.py", *args[1:]]
    else:
        command = [python, "-m", "medic.cli", *args]

    try:
        return subprocess.run(command, cwd=ROOT).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
