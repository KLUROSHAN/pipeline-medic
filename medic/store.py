"""Incident store: a small SQLite file that remembers every triaged failure.

It also gives the numbers for the MTTR (mean time to resolution) report.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo TEXT, run_id INTEGER, branch TEXT, workflow TEXT, run_url TEXT,
    status TEXT, category TEXT, confidence REAL, risk TEXT,
    failed_at TEXT, diagnosed_at TEXT, decided_at TEXT, applied_at TEXT, verified_at TEXT,
    run_json TEXT, evidence_json TEXT, diagnosis_json TEXT, fixplan_json TEXT,
    verify_detail TEXT, triage_seconds REAL
)
"""
COLUMNS = {
    "repo", "run_id", "branch", "workflow", "run_url", "status", "category", "confidence",
    "risk", "failed_at", "diagnosed_at", "decided_at", "applied_at", "verified_at", "run_json",
    "evidence_json", "diagnosis_json", "fixplan_json", "verify_detail", "triage_seconds",
}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _seconds_between(start: str, end: str) -> float | None:
    try:
        a = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        b = datetime.strptime(end, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
    return (b - a).total_seconds()


class IncidentStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.path))
        db.row_factory = sqlite3.Row
        return db

    def create(self, **fields) -> int:
        self._check(fields)
        names = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                f"INSERT INTO incidents ({names}) VALUES ({marks})", list(fields.values())
            )
            return cursor.lastrowid

    def update(self, incident_id: int, **fields) -> None:
        self._check(fields)
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with closing(self._connect()) as db, db:
            db.execute(
                f"UPDATE incidents SET {assignments} WHERE id = ?",
                [*fields.values(), incident_id],
            )

    @staticmethod
    def _check(fields: dict) -> None:
        unknown = set(fields) - COLUMNS
        if unknown:
            raise KeyError(f"Unknown incident fields: {sorted(unknown)}")

    def get(self, incident_id: int) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        return dict(row) if row else None

    def find_by_run(self, repo: str, run_id: int) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM incidents WHERE repo = ? AND run_id = ? ORDER BY id DESC LIMIT 1",
                (repo, run_id),
            ).fetchone()
        return dict(row) if row else None

    def list(self, limit: int = 100) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def mttr_report(self) -> dict:
        """Times in seconds. MTTR counts only failures whose fix was verified."""
        incidents = self.list(limit=10000)
        resolved = [i for i in incidents if i["status"] == "verified"]
        resolve_times = [
            t for i in resolved
            if (t := _seconds_between(i["failed_at"], i["verified_at"])) is not None and t >= 0
        ]
        triage_times = [i["triage_seconds"] for i in incidents if i["triage_seconds"]]
        by_category: dict[str, dict] = {}
        for incident in incidents:
            entry = by_category.setdefault(incident["category"] or "unknown", {"total": 0, "verified": 0})
            entry["total"] += 1
            entry["verified"] += incident["status"] == "verified"
        applied = [i for i in incidents if i["status"] in ("verified", "fix_failed")]
        return {
            "total": len(incidents),
            "verified": len(resolved),
            "fix_success_rate": len(resolved) / len(applied) if applied else None,
            "mttr_seconds": sum(resolve_times) / len(resolve_times) if resolve_times else None,
            "avg_triage_seconds": sum(triage_times) / len(triage_times) if triage_times else None,
            "by_category": by_category,
        }
