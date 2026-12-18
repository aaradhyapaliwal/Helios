"""Stage 4B (PDF extraction + chunking) and Stage 4A (ChromaDB semantic search)."""
from __future__ import annotations

import re
import sys

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    CHUNK_MAX_WORDS,
    CHUNK_MIN_WORDS,
    CHUNK_OVERLAP_WORDS,
    COLLECTION_NAME,
    DB_DIR,
    EMBEDDING_MODEL,
    PAPERS_DIR,
    SCORE_THRESHOLD,
    TOP_K,
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def clean_text(raw: str) -> str:
    """Repair the usual PDF extraction damage: joined hyphenation, stray runs of space."""
    raw = raw.replace("\x00", " ")
    raw = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{2,}", "\n", raw)
    return raw.strip()


def _carry(sentences: list[str], overlap_words: int) -> list[str]:
    """Whole sentences to repeat at the start of the next chunk, never mid-sentence."""
    carried: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        words = len(sentence.split())
        if total + words > overlap_words:
            break
        carried.insert(0, sentence)
        total += words
    return carried


def chunk_text(text: str) -> list[str]:
    """Group sentences up to CHUNK_MAX_WORDS, with sentence-level overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in (s.strip() for s in _SENT_SPLIT.split(text)):
        if not sentence:
            continue

        words = len(sentence.split())

        if words > CHUNK_MAX_WORDS:
            if current:
                chunks.append(" ".join(current))
                current, current_words = [], 0
            step = CHUNK_MAX_WORDS - CHUNK_OVERLAP_WORDS
            pieces = sentence.split()
            for start in range(0, len(pieces), step):
                window = " ".join(pieces[start : start + CHUNK_MAX_WORDS])
                if len(window.split()) >= CHUNK_MIN_WORDS:
                    chunks.append(window)
            continue

        if current and current_words + words > CHUNK_MAX_WORDS:
            chunks.append(" ".join(current))
            current = _carry(current, CHUNK_OVERLAP_WORDS)
            current_words = sum(len(s.split()) for s in current)

        current.append(sentence)
        current_words += words

    if current and sum(len(s.split()) for s in current) >= CHUNK_MIN_WORDS:
        chunks.append(" ".join(current))

    return chunks


def extract_pages(path) -> list[tuple[int, str]]:
    """Page numbers are kept per page so chunk metadata stays accurate."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(i + 1, clean_text(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
        if any(text for _, text in pages):
            return [(page, text) for page, text in pages if text]
    except Exception as exc:
        print(f"  pypdf could not read {path.name}: {exc} -- trying pdfplumber")

    import pdfplumber

    pages: list[tuple[int, str]] = []
    with pdfplumber.open(str(path)) as pdf:
        for index, page in enumerate(pdf.pages):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append((index + 1, text))
    return pages


class RagEngine:
    def __init__(self) -> None:
        DB_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(DB_DIR))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        return self._embedder

    def index_file(self, path) -> int:
        stem = path.stem
        self.collection.delete(where={"source": path.name})

        ids: list[str] = []
        texts: list[str] = []
        metas: list[dict] = []

        for page, page_text in extract_pages(path):
            for i, chunk in enumerate(chunk_text(page_text)):
                ids.append(f"{stem}::p{page}::c{i}")
                texts.append(chunk)
                metas.append({"source": path.name, "page": page, "chunk": i, "words": len(chunk.split())})

        if not texts:
            print(f"  {path.name}: no extractable text (is it a scanned PDF?)")
            return 0

        embeddings = self.embedder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)
        return len(texts)

    def index_papers_dir(self) -> dict[str, int]:
        if not PAPERS_DIR.exists():
            return {}
        results = {}
        for path in sorted(PAPERS_DIR.glob("*.pdf")):
            print(f"Indexing {path.name} ...")
            results[path.name] = self.index_file(path)
        return results

    def search(self, query: str, k: int = TOP_K, threshold: float = SCORE_THRESHOLD) -> list[dict]:
        if self.collection.count() == 0:
            return []

        embedding = self.embedder.encode([query], normalize_embeddings=True)
        found = self.collection.query(
            query_embeddings=embedding.tolist(),
            n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict] = []
        for text, meta, distance in zip(
            found["documents"][0], found["metadatas"][0], found["distances"][0]
        ):
            hits.append({"text": text, "source": meta["source"], "page": meta["page"], "score": 1.0 - distance})
        return [hit for hit in hits if hit["score"] >= threshold]

    def context_block(self, hits: list[dict]) -> str:
        return "\n\n".join(
            f"[{hit['source']}, page {hit['page']} | relevance {hit['score']:.2f}]\n{hit['text']}"
            for hit in hits
        )

    def stats(self) -> dict:
        if self.collection.count() == 0:
            return {"documents": 0, "chunks": 0}
        got = self.collection.get(include=["metadatas"])
        sources = {meta["source"] for meta in got["metadatas"]}
        return {"documents": len(sources), "chunks": self.collection.count()}

    def sources(self) -> list[dict]:
        """One row per indexed paper: name, chunk count, which pages produced them.

        `stats` counts documents but says nothing about *which* ones, and a library panel
        needs the names -- including for a PDF whose text came out empty, which is exactly
        the failure a user would otherwise never see. The files on disk are unioned in so
        a PDF sitting in papers/ unindexed shows up as such instead of being invisible.
        """
        tally: dict[str, dict] = {}

        if self.collection.count():
            got = self.collection.get(include=["metadatas"])
            for meta in got["metadatas"]:
                name = meta["source"]
                entry = tally.setdefault(name, {"source": name, "chunks": 0, "pages": set()})
                entry["chunks"] += 1
                entry["pages"].add(int(meta.get("page", 0) or 0))

        if PAPERS_DIR.exists():
            for path in sorted(PAPERS_DIR.glob("*.pdf")):
                tally.setdefault(path.name, {"source": path.name, "chunks": 0, "pages": set()})

        rows: list[dict] = []
        for name, entry in tally.items():
            pages = sorted(p for p in entry["pages"] if p > 0)
            rows.append(
                {
                    "source": name,
                    "chunks": entry["chunks"],
                    "pages": pages,
                    "indexed": entry["chunks"] > 0,
                }
            )
        return sorted(rows, key=lambda row: row["source"])


if __name__ == "__main__":
    engine = RagEngine()
    command = sys.argv[1] if len(sys.argv) > 1 else "index"

    if command == "search":
        query = " ".join(sys.argv[2:]) or "how does multi-head attention work"
        print(f"\nQuery: {query}\n")
        for hit in engine.search(query):
            print(f"--- {hit['source']} p{hit['page']}  score {hit['score']:.3f} ---")
            print(hit["text"][:400], "\n")
    elif command == "probe":
        query = " ".join(sys.argv[2:]) or "what is this document about"
        print(f"\nQuery: {query}\n")
        for hit in engine.search(query, k=5, threshold=-1.0):
            print(f"--- {hit['source']} p{hit['page']}  score {hit['score']:.3f} ---")
            print(hit["text"][:400], "\n")
    elif command == "stats":
        print(engine.stats())
    else:
        print(engine.index_papers_dir())
        print(engine.stats())