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
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import chromadb
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from usc_parser import local_release, parse_all_usc_files, update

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


def embed_batches(chunks, cache_dir: Path, known: dict[str, np.ndarray] | None = None) -> None:
    """Embed chunks batch by batch into cache_dir, skipping batches already there.

    An interrupted build resumes where it stopped. The cache folder is keyed by the text and the
    model, so a changed corpus never reuses stale vectors. `known` holds vectors of unchanged text
    from the previous index.
    """
    known, model = known or {}, SentenceTransformer(EMBED_MODEL)
    if model.device.type != "cpu":
        model.half()  # about 2x faster on GPU; vectors match full precision to >0.999 cosine
    starts = range(0, len(chunks), BATCH)
    for start in starts:
        path = cache_dir / f"{start}.npy"
        if path.exists():
            continue
        texts = [f"{h}. {b}" for _, _, h, b in chunks[start:start + BATCH]]
        new = [t for t in texts if t not in known]
        encoded = iter(model.encode(new, batch_size=256, normalize_embeddings=True, show_progress_bar=False)) if new else iter(())
        vectors = np.stack([known[t] if t in known else next(encoded) for t in texts])
        partial = path.with_name(f"{start}.{os.getpid()}.partial.npy")
        np.save(partial, vectors.astype("float32"))
        partial.rename(path)
        print(f"  {model.device.type}: {len(list(cache_dir.glob('[0-9]*.npy')))}/{len(starts)} batches", flush=True)


def previous_vectors(index_dir: Path, collection_name: str, wanted: set[str]) -> dict[str, np.ndarray]:
    """Vectors already in the live index for text that has not changed, so an update only embeds new text."""
    if not (index_dir / "usc_text.sqlite3").exists():
        return {}
    db = sqlite3.connect(f"file:{index_dir / 'usc_text.sqlite3'}?mode=ro", uri=True)
    try:
        model = db.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()[0]
    except (sqlite3.OperationalError, TypeError):
        model = EMBED_MODEL  # indexes built before the meta table existed used this same model
    if model != EMBED_MODEL:
        return {}
    text_of = {str(i): f"{h}. {b}" for i, h, b in db.execute("SELECT id, heading, body FROM chunks")}
    ids = [i for i, t in text_of.items() if t in wanted]
    db.close()
    collection = chromadb.PersistentClient(path=str(index_dir)).get_collection(collection_name, embedding_function=None)
    vectors = {}
    for start in range(0, len(ids), 5000):
        got = collection.get(ids=ids[start:start + 5000], include=["embeddings"])
        vectors.update({text_of[i]: np.asarray(v, dtype="float32") for i, v in zip(got["ids"], got["embeddings"])})
    return vectors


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
    with sqlite3.connect(tmp_dir / "usc_text.sqlite3") as db:
        db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        db.executemany("INSERT INTO meta VALUES (?,?)", [
            ("release", local_release()), ("built", time.strftime("%Y-%m-%d")), ("embed_model", EMBED_MODEL)])
    print(f"{len(chunks)} chunks written to the BM25 index")

    wanted = {f"{h}. {b}" for _, _, h, b in chunks}
    known = previous_vectors(out_dir, collection_name, wanted)
    print(f"{len(wanted & known.keys())} of {len(wanted)} distinct chunks are unchanged and keep their vectors")
    cache_dir = cache_dir_for(chunks, out_dir)
    embed_batches(chunks, cache_dir, known)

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

    previous = out_dir.with_name(out_dir.name + ".previous")
    if out_dir.exists():
        shutil.rmtree(previous, ignore_errors=True)
        out_dir.rename(previous)
    tmp_dir.rename(out_dir)
    shutil.rmtree(cache_dir.parent)
    print(f"Index ready in {out_dir}")


def rollback() -> None:
    """Swap the live index with the one it replaced."""
    live = Path(os.getenv("PERSIST_DIRECTORY_PATH", "./chroma_db"))
    previous, spare = live.with_name(live.name + ".previous"), live.with_name(live.name + ".swap")
    if not previous.exists():
        raise SystemExit("There is no previous index to go back to.")
    live.rename(spare)
    previous.rename(live)
    spare.rename(previous)
    print("The previous index is live again. Restart the app to use it.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the search index from usc_complete.json")
    ap.add_argument("--update", action="store_true",
                    help="first download the newest U.S. Code release, and stop if there is nothing new")
    ap.add_argument("--rollback", action="store_true", help="go back to the previous index")
    args = ap.parse_args()
    load_dotenv()
    if args.rollback:
        rollback()
    elif not args.update or update():
        if args.update:
            parse_all_usc_files(output_file=os.getenv("USC_JSON_PATH", "usc_complete.json"))
        build_usc_vectordb()
