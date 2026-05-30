#!/usr/bin/env python3
"""
Hermes RAG — Data Feeder
Drop any .txt, .md, .json, or .csv file into data/ and run this script.
It will auto-chunk, embed, and ingest into Qdrant.
"""
import os, json, glob, sys
import httpx

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
TEI_URL    = os.getenv("TEI_URL",    "http://localhost:8080")
COLLECTION = os.getenv("COLLECTION_NAME", "hermes_docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
API_URL    = "http://localhost:8001"  # RAG API

def chunk_text(text, size=CHUNK_SIZE, overlap=64):
    if not text.strip(): return []
    if len(text) <= size: return [text.strip()]
    separator = "\n"
    parts = text.split(separator)
    chunks, current = [], ""
    for part in parts:
        if len(current) + len(part) <= size:
            current += (separator if current else "") + part
        else:
            if current.strip(): chunks.append(current.strip())
            current = part
    if current.strip(): chunks.append(current.strip())
    return chunks

def read_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", errors="ignore") as f: return f.read()
    elif ext == ".md":
        with open(path, "r", errors="ignore") as f: return f.read()
    elif ext == ".json":
        with open(path) as f:
            data = json.load(f)
            if isinstance(data, list):
                return "\n".join(json.dumps(d) for d in data)
            return json.dumps(data)
    elif ext == ".csv":
        import csv
        rows = []
        with open(path, errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                rows.append(", ".join(str(c) for c in row))
        return "\n".join(rows)
    return None

def embed(texts):
    r = httpx.post(f"{TEI_URL}/embed", json={"inputs": texts}, timeout=120)
    r.raise_for_status()
    return r.json()

def ingest_chunks(chunks, source, metadata=None):
    meta = metadata or {}
    meta["source"] = source
    import time
    for i, chunk in enumerate(chunks):
        doc_id = f"{source}_{int(time.time()*1000)}_{i}"
        vectors = embed([chunk])
        r = httpx.put(
            f"{QDRANT_URL}/collections/{COLLECTION}/points",
            json={
                "points": [{
                    "id": doc_id,
                    "vector": vectors[0],
                    "payload": {"text": chunk, **meta}
                }]
            },
            timeout=30
        )
        r.raise_for_status()
    return len(chunks)

def main():
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)

    files = []
    for ext in ("*.txt", "*.md", "*.json", "*.csv"):
        files.extend(glob.glob(os.path.join(data_dir, ext)))

    if not files:
        print(f"No data files found in {data_dir}/")
        print("Drop .txt, .md, .json, or .csv files into data/ and run again.")
        print("\nUsage examples:")
        print("  echo 'My project notes...' > data/notes.txt")
        print("  python scripts/feed_data.py")
        return

    print(f"Found {len(files)} files to ingest...")
    total_chunks = 0

    for path in files:
        filename = os.path.basename(path)
        print(f"\n[INGESTING] {filename}")
        content = read_file(path)
        if not content:
            print(f"  Skipping {filename} — unsupported type")
            continue

        chunks = chunk_text(content)
        count = ingest_chunks(chunks, source=filename)
        total_chunks += count
        print(f"  → {count} chunks indexed")

    print(f"\n✓ Done! {total_chunks} chunks from {len(files)} files ingested into Qdrant.")
    print(f"  Query: curl -X POST http://localhost:8001/query -d '{{\"question\": \"...\"}}'")

if __name__ == "__main__":
    main()