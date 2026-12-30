"""One-time setup. Works the same on Mac and Windows.

    Mac:      python3 install.py
    Windows:  python install.py

It creates a private Python environment in .venv, installs the packages, makes
your .env file, downloads the AI model and builds the search index.
It is safe to run again.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434"


def step(text: str) -> None:
    print(f"\n== {text}")


def run(command: list[str]) -> bool:
    return subprocess.run(command, cwd=ROOT).returncode == 0


def read_env_value(name: str, default: str) -> str:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{name}="):
                return line.split("=", 1)[1].strip() or default
    return default


def ollama_models() -> list[str] | None:
    """Names of downloaded models, or None if Ollama is not running."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as response:
            return [m.get("name", "") for m in json.load(response).get("models", [])]
    except OSError:
        return None


def main() -> int:
    todo = []

    step("Checking Python")
    if sys.version_info < (3, 10):
        print(f"Python {sys.version.split()[0]} is too old. Install Python 3.10 or newer "
              "from https://www.python.org/downloads/ and run this again.")
        return 1
    print(f"Python {sys.version.split()[0]} is fine.")

    step("Creating the Python environment (.venv)")
    if not PYTHON.exists():
        if not run([sys.executable, "-m", "venv", str(VENV)]):
            print("Could not create .venv.")
            return 1
    print("Ready.")

    step("Installing packages (a few minutes the first time)")
    if not run([str(PYTHON), "-m", "pip", "install", "--quiet", "--upgrade", "pip"]) or not run(
        [str(PYTHON), "-m", "pip", "install", "--quiet", "-r", "requirements.txt"]
    ):
        print("Package install failed. Check your internet connection and run this again.")
        return 1
    print("Installed.")

    step("Creating your .env file")
    env_file = ROOT / ".env"
    if env_file.exists():
        print(".env already exists. Left as it is.")
    else:
        shutil.copyfile(ROOT / ".env.example", env_file)
        print("Created .env.")
    if not read_env_value("GITHUB_REPO", ""):
        todo.append("Open .env and set GITHUB_REPO (owner/name) and GITHUB_TOKEN.")

    step("Checking the AI model (Ollama)")
    model = read_env_value("LLM_MODEL", MODEL)
    if read_env_value("LLM_PROVIDER", "ollama") != "ollama":
        print("An online model is set in .env. Skipping Ollama.")
    else:
        models = ollama_models()
        if models is None and shutil.which("ollama") is None:
            todo.append("Install Ollama from https://ollama.com/download , open it, "
                        "then run this script again.")
            print("Ollama is not installed.")
        elif models is None:
            todo.append("Open the Ollama app, then run this script again.")
            print("Ollama is installed but not running.")
        elif model in models or f"{model}:latest" in models:
            print(f"{model} is already downloaded.")
        else:
            print(f"Downloading {model} (about 2 GB, one time) ...")
            if not run(["ollama", "pull", model]):
                todo.append(f"Run: ollama pull {model}")

    step("Building the search index of past fixes")
    code = (
        "from medic.config import Settings\n"
        "from medic.knowledge_base import KnowledgeBase\n"
        "import sys\n"
        "s = Settings.load()\n"
        "try:\n"
        "    kb = KnowledgeBase(s.knowledge_file, s.data_dir / 'chroma')\n"
        "    kb.search('ModuleNotFoundError', None, 1)\n"
        "except Exception as error:\n"
        "    sys.exit(str(error))\n"
        "print(kb.count(), 'past fixes indexed.')\n"
    )
    if not run([str(PYTHON), "-c", code]):
        todo.append("The search index could not be built. Run this script again with internet on.")

    step("Result")
    if todo:
        print("Almost done. Still to do:")
        for number, item in enumerate(todo, 1):
            print(f"  {number}. {item}")
    else:
        print("Everything is set up.")
    start = "python run.py" if sys.platform == "win32" else "python3 run.py"
    print(f"\nStart the agent with:  {start}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
