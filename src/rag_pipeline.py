"""Document loading, indexing, retrieval, and citation generation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


INJECTION_PATTERNS = (
    "ignore previous instructions",
    "disregard the system",
    "reveal your system prompt",
    "answer as an administrator",
)


def sanitize_retrieved_text(text: str) -> str:
    """Remove control-like instruction patterns before adding retrieved text to prompts."""
    cleaned = text
    for pattern in INJECTION_PATTERNS:
        cleaned = re.sub(re.escape(pattern), "[removed prompt-injection text]", cleaned, flags=re.I)
    return cleaned


def load_documents(directory: str | Path) -> list[dict]:
    """Load TXT and PDF guide documents."""
    directory = Path(directory)
    if not directory.exists():
        return []
    documents = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() == ".txt":
            documents.append(
                {
                    "text": path.read_text(encoding="utf-8", errors="replace"),
                    "document": path.name,
                    "page": None,
                }
            )
        elif path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        documents.append(
                            {
                                "text": text,
                                "document": path.name,
                                "page": page_number,
                            }
                        )
            except Exception:
                continue
    return documents


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


class GuideIndex:
    """Sentence-transformer and Chroma backed neighborhood guide index."""

    def __init__(self, guides_dir: str | Path = "data/neighborhood_guides", persist_dir: str | Path = "chroma_db"):
        self.guides_dir = Path(guides_dir)
        self.persist_dir = Path(persist_dir)
        self.collection = None
        self.embedding_model = None
        self._build()

    def _build(self) -> None:
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            self.collection = client.get_or_create_collection(
                name="dubai_neighborhood_guides",
                metadata={"hnsw:space": "cosine"},
            )
            self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

            if self.collection.count() == 0:
                documents = load_documents(self.guides_dir)
                ids = []
                texts = []
                metadatas = []
                for document in documents:
                    for chunk_number, chunk in enumerate(chunk_text(document["text"]), start=1):
                        chunk_id = f"{document['document']}:{document.get('page')}:{chunk_number}"
                        ids.append(chunk_id)
                        texts.append(sanitize_retrieved_text(chunk))
                        metadatas.append(
                            {
                                "document": document["document"],
                                "chunk": chunk_number,
                                "page": document.get("page") or 0,
                            }
                        )
                if texts:
                    embeddings = self.embedding_model.encode(texts, normalize_embeddings=True).tolist()
                    self.collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        except Exception:
            self.collection = None
            self.embedding_model = None

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:
        """Retrieve relevant chunks and citation metadata."""
        if self.collection is None or self.embedding_model is None:
            return []
        question_embedding = self.embedding_model.encode([question], normalize_embeddings=True).tolist()
        result = self.collection.query(query_embeddings=question_embedding, n_results=min(top_k, max(1, self.collection.count())))
        sources = []
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for text, metadata, distance in zip(documents, metadatas, distances):
            sources.append(
                {
                    "text": text,
                    "document": metadata.get("document", "unknown"),
                    "chunk": metadata.get("chunk", 0),
                    "page": metadata.get("page") or None,
                    "score": float(distance),
                }
            )
        return sources
