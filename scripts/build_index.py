"""Build the ChromaDB index from data/knowledge/manifest.csv.

Only files marked include=yes are indexed, and only if their SHA-256 matches the
manifest. Titles and publishers come from the manifest, never from file names.

    python -m scripts.build_index --check    # verify files, build nothing
    python -m scripts.build_index
"""
import argparse
import csv
import hashlib
import os

from services.advice.chunking import chunk_page, is_bibliography, is_readable
from services.advice.retriever import COLLECTION, load_model, EMBEDDER

MANIFEST = "data/knowledge/manifest.csv"


def read_manifest(path=MANIFEST):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def verify(rows, library):
    problems = []
    for row in rows:
        path = os.path.join(library, row["file"])
        if not os.path.exists(path):
            problems.append(f"missing: {row['file']}")
            continue
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != row["sha256"]:
                problems.append(f"changed: {row['file']}")
    return problems


def chunks_for(rows, library):
    """One record per unique chunk text within a crop. Repeated text is stored once."""
    import fitz
    fitz.TOOLS.mupdf_display_errors(False)
    seen, out, repeated, unreadable = set(), [], 0, 0
    for row in rows:
        with fitz.open(os.path.join(library, row["file"])) as document:
            for number, page in enumerate(document, 1):
                for text in chunk_page(page.get_text()):
                    if not is_readable(text) or is_bibliography(text):
                        unreadable += 1
                        continue
                    key = (row["crop"], text)
                    if key in seen:
                        repeated += 1
                        continue
                    seen.add(key)
                    out.append({"id": f"{row['sha256'][:12]}_{len(out)}", "text": text, "meta": {
                        "crop": row["crop"], "file": row["file"], "title": row["title"],
                        "publisher": row["publisher"], "year": row["year"], "source_url": row["source_url"],
                        "page": number}})
    return out, repeated, unreadable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default="data/knowledge_library")
    ap.add_argument("--out", default="data/knowledge_index_v2")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    rows = [r for r in read_manifest() if r["include"] == "yes"]
    problems = verify(rows, args.library)
    print(f"{len(rows) - len(problems)} of {len(rows)} included documents verified")
    if problems:
        raise SystemExit("\n".join(problems))
    if args.check:
        return
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists. Choose a new folder with --out.")
    chunks, repeated, unreadable = chunks_for(rows, args.library)
    print(f"{len(chunks)} chunks ({repeated} repeated and {unreadable} unreadable or bibliography chunks skipped)")
    vectors = load_model("embedder", EMBEDDER).encode([c["text"] for c in chunks], batch_size=64, show_progress_bar=True)

    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(args.out, settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 1000):
        part = chunks[i:i + 1000]
        collection.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                       metadatas=[c["meta"] for c in part], embeddings=vectors[i:i + 1000].tolist())
    print(f"Indexed {collection.count()} chunks from {len(rows)} documents into {args.out}")


if __name__ == "__main__":
    main()
