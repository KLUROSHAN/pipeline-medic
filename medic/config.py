"""Settings, read from the .env file in the project folder."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ALLOWED = "demo_app/**,requirements*.txt,**/requirements*.txt"
DEFAULT_BLOCKED = ".github/**,**/.env*,**/*.pem,**/*.key,**/secrets*"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env")


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class Settings:
    github_token: str = ""
    github_repo: str = ""
    llm_provider: str = "ollama"
    llm_model: str = "llama3.2:3b"
    ollama_url: str = "http://localhost:11434"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_context: int = 8192
    data_dir: Path = ROOT / "data"
    knowledge_file: Path = ROOT / "knowledge" / "past_fixes.jsonl"
    allowed_paths: list[str] = field(default_factory=lambda: _split(DEFAULT_ALLOWED))
    blocked_paths: list[str] = field(default_factory=lambda: _split(DEFAULT_BLOCKED))
    fix_branch_prefix: str = "medic/fix-"
    verify_timeout: int = 600

    @classmethod
    def load(cls) -> "Settings":
        _load_dotenv()
        env = os.environ.get
        settings = cls(
            github_token=env("GITHUB_TOKEN", "").strip(),
            github_repo=env("GITHUB_REPO", "").strip(),
            llm_provider=env("LLM_PROVIDER", "ollama").strip().lower(),
            llm_model=env("LLM_MODEL", "llama3.2:3b").strip(),
            ollama_url=env("OLLAMA_URL", "http://localhost:11434").strip().rstrip("/"),
            llm_base_url=env("LLM_BASE_URL", "").strip().rstrip("/"),
            llm_api_key=env("LLM_API_KEY", "").strip(),
            llm_context=int(env("LLM_CONTEXT", "8192")),
            data_dir=Path(env("MEDIC_DATA_DIR", str(ROOT / "data"))),
            allowed_paths=_split(env("ALLOWED_FIX_PATHS", DEFAULT_ALLOWED)),
            blocked_paths=_split(env("BLOCKED_FIX_PATHS", DEFAULT_BLOCKED)),
            verify_timeout=int(env("VERIFY_TIMEOUT", "600")),
        )
        if not settings.github_token:
            settings.github_token = _token_from_gh()
        return settings

    def problems(self) -> list[str]:
        """Plain-language list of what is still missing."""
        found = []
        if not self.github_token:
            found.append("GITHUB_TOKEN is empty. Add your GitHub token to the .env file.")
        if not self.github_repo or "/" not in self.github_repo:
            found.append("GITHUB_REPO is empty. Set it in .env as owner/repo-name.")
        return found


def _token_from_gh() -> str:
    """Use the GitHub CLI's login if it is installed, so .env can stay empty."""
    try:
        result = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""
