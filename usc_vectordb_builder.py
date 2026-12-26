# usc_vectordb_builder.py
"""
Builds the two retrieval indexes from usc_complete.json, side by side in
PERSIST_DIRECTORY_PATH:

  1. ChromaDB collection: one MiniLM embedding per CHUNK.
  2. usc_text.sqlite3: full section text, plus an FTS5 (BM25) index over chunks.

Why chunks: all-MiniLM-L6-v2 only reads its first 256 word pieces (about 200
words) and roughly half of the Code's sections are longer than that. Embedding
whole sections leaves the rest of the text invisible to semantic search.

No statute gets special treatment here: there are no hand-written aliases.
"""
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import chromadb
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 150
CHUNK_OVERLAP = 30
BATCH = 2048


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def chunk_heading(section: dict) -> str:
    """Short context line repeated on every chunk so mid-section text stays identifiable."""
    parts = [section["section_title"], section["chapter_title"].title()]
    return ". ".join(p for p in parts if p)


def build_text_store(path: Path, sections: list[dict]) -> list[tuple[int, int, str, str]]:
    """Write sections and the BM25 index. Returns (chunk_id, section_id, heading, body) rows."""
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE sections (
            id INTEGER PRIMARY KEY, citation TEXT, title TEXT, title_name TEXT, chapter TEXT,
            chapter_title TEXT, section TEXT, section_title TEXT, text TEXT);
        CREATE INDEX by_citation ON sections(citation);
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, section_id INTEGER, heading TEXT, body TEXT);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            heading, body, content='chunks', content_rowid='id', tokenize='porter unicode61');
        """
    )
    chunks = []
    for sid, s in enumerate(sections):
        db.execute(
            "INSERT INTO sections VALUES (?,?,?,?,?,?,?,?,?)",
            (sid, s["citation"], s["title"], s["title_name"], s["chapter"], s["chapter_title"],
             s["Section"], s["section_title"], s["section_desc"]),
        )
        heading = chunk_heading(s)
        for body in chunk_words(s["section_desc"]):
            chunks.append((len(chunks), sid, heading, body))
    db.executemany("INSERT INTO chunks VALUES (?,?,?,?)", chunks)
    db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    db.commit()
    db.close()
    return chunks


def embed_batches(chunks, cache_dir: Path, device: str | None = None, reverse: bool = False) -> None:
    """Embed chunks batch by batch into cache_dir, skipping batches already there.

    An interrupted build resumes where it stopped. The cache folder is keyed by the text and the
    model, so a changed corpus never reuses stale vectors.
    """
    model = SentenceTransformer(EMBED_MODEL, device=device)
    if model.device.type != "cpu":
        model.half()  # about 2x faster on GPU; vectors match full precision to >0.999 cosine
    starts = range(0, len(chunks), BATCH)
    for start in reversed(starts) if reverse else starts:
        path = cache_dir / f"{start}.npy"
        if path.exists():
            continue
        texts = [f"{h}. {b}" for _, _, h, b in chunks[start:start + BATCH]]
        vectors = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
        partial = path.with_name(f"{start}.{os.getpid()}.partial.npy")
        np.save(partial, vectors.astype("float32"))
        partial.rename(path)
        print(f"  {model.device.type}: {len(list(cache_dir.glob('[0-9]*.npy')))}/{len(starts)} batches", flush=True)


def cache_dir_for(chunks, out_dir: Path) -> Path:
    digest = hashlib.sha256(EMBED_MODEL.encode())
    for _, _, heading, body in chunks:
        digest.update(f"{heading}. {body}\n".encode())
    path = out_dir.with_name(out_dir.name + ".embeddings") / digest.hexdigest()[:16]
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_usc_vectordb():
    load_dotenv()
    json_path = os.getenv("USC_JSON_PATH", "usc_complete.json")
    out_dir = Path(os.getenv("PERSIST_DIRECTORY_PATH", "./chroma_db"))
    collection_name = os.getenv("USC_COLLECTION_NAME", "usc_complete")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"{json_path} not found. Run 'python usc_parser.py' first.")
    with open(json_path, encoding="utf-8") as f:
        sections = json.load(f)
    print(f"{len(sections)} sections from {len({s['title'] for s in sections})} titles")

    # Build next to the live index and swap at the end, so a failed build never
    # leaves the app with half an index.
    tmp_dir = out_dir.with_name(out_dir.name + ".building")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)

    chunks = build_text_store(tmp_dir / "usc_text.sqlite3", sections)
    print(f"{len(chunks)} chunks written to the BM25 index")

    cache_dir = cache_dir_for(chunks, out_dir)
    embed_batches(chunks, cache_dir)

    client = chromadb.PersistentClient(path=str(tmp_dir))
    collection = client.create_collection(
        collection_name, embedding_function=None, metadata={"hnsw:space": "cosine"})
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        # Text lives in SQLite; Chroma only stores vectors and the section id.
        collection.add(ids=[str(c[0]) for c in batch], embeddings=np.load(cache_dir / f"{start}.npy"),
                       metadatas=[{"section_id": c[1]} for c in batch])
    assert collection.count() == len(chunks)
    del collection, client

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    shutil.rmtree(cache_dir.parent)
    print(f"Index ready in {out_dir}")


if __name__ == "__main__":
    build_usc_vectordb()
