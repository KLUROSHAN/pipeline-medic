"""KnowledgeBase: past failures and their fixes, searched by meaning (the RAG part).

Past fixes live in knowledge/past_fixes.jsonl, a text file that is shared through Git.
Each laptop builds its own ChromaDB search index from that file, so nothing
machine-specific has to be copied between Mac and Windows.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .models import FailureCategory

COLLECTION = "past_fixes"


def default_embedder():
    """all-MiniLM-L6-v2 (a Sentence Transformers model), run with ONNX. No GPU or PyTorch."""
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    model = ONNXMiniLM_L6_V2()
    return lambda texts: [[float(x) for x in vector] for vector in model(list(texts))]


def _document(record: dict) -> str:
    return f"{record.get('error_signature', '')}\n{record.get('root_cause', '')}".strip()


class KnowledgeBase:
    def __init__(self, knowledge_file: Path, index_dir: Path, embed=None):
        import chromadb

        self.knowledge_file = Path(knowledge_file)
        self._embed = embed
        Path(index_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(index_dir))
        self.collection = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self.past_fixes: list[dict] = []
        self.sync()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._embed is None:
            self._embed = default_embedder()
        try:
            return self._embed(texts)
        except Exception as error:
            raise RuntimeError(
                "The search model could not be loaded. The first use downloads it (about "
                "80 MB), so check the internet connection and run install.py again. "
                f"Details: {str(error)[:200]}"
            ) from error

    def _read_file(self) -> list[dict]:
        if not self.knowledge_file.exists():
            return []
        records = []
        for line in self.knowledge_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records

    def sync(self) -> int:
        """Add every fix from the text file that is not in the search index yet."""
        self.past_fixes = self._read_file()
        known = set(self.collection.get(include=[])["ids"])
        new = [r for r in self.past_fixes if r["id"] not in known]
        if new:
            self._add(new)
        return len(new)

    def _add(self, records: list[dict]) -> None:
        self.collection.add(
            ids=[r["id"] for r in records],
            documents=[_document(r) for r in records],
            embeddings=self.embed([_document(r) for r in records]),
            metadatas=[
                {"category": r["category"], "source": r.get("source", "seed")} for r in records
            ],
        )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, category: FailureCategory | None = None, k: int = 3) -> list[dict]:
        """Most similar past fixes. With a category, only fixes of that type are searched."""
        if not query.strip() or self.count() == 0:
            return []
        where = {"category": category.value} if category else None
        result = self.collection.query(
            query_embeddings=self.embed([query]), n_results=k, where=where
        )
        by_id = {r["id"]: r for r in self.past_fixes}
        found = []
        for record_id, distance in zip(result["ids"][0], result["distances"][0]):
            record = dict(by_id.get(record_id, {"id": record_id}))
            record["similarity"] = round(max(0.0, min(1.0, 1.0 - float(distance))), 3)
            found.append(record)
        return found

    def save_fix(self, record: dict) -> bool:
        """Store a fix that passed verification. Returns False if we already have it."""
        record = dict(record)
        category = FailureCategory.parse(record.get("category"))
        nearest = self.search(_document(record), category, k=1)
        if nearest and nearest[0]["similarity"] >= 0.97:
            return False
        record.setdefault("id", f"fix-{uuid.uuid4().hex[:10]}")
        record.setdefault("source", "verified")
        record.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.knowledge_file.parent.mkdir(parents=True, exist_ok=True)
        with self.knowledge_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.past_fixes.append(record)
        self._add([record])
        return True
