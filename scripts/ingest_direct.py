#!/usr/bin/env python3
"""Direct ingest script - bypasses Docker networking issues."""

import httpx
import uuid
import time
import json

TEI_URL = "http://localhost:8080"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "hermes_docs"

def embed_texts(texts):
    resp = httpx.post(f"{TEI_URL}/embed", json={"inputs": texts}, timeout=60)
    resp.raise_for_status()
    return resp.json()

def chunk_text(text, chunk_size=512, overlap=64):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks if chunks else [text]

def ensure_collection():
    resp = httpx.put(
        f"{QDRANT_URL}/collections/{COLLECTION}",
        json={
            "vectors": {
                "size": 384,  # all-MiniLM-L6-v2
                "distance": "Cosine"
            }
        },
        timeout=10
    )
    if resp.status_code not in (200, 201):
        body = resp.json()
        desc = body.get("status", {}).get("description", "")
        if "already exists" not in desc:
            print(f"Collection note: {desc}")

def upsert_point(doc_id, vector, text, metadata):
    resp = httpx.put(
        f"{QDRANT_URL}/collections/{COLLECTION}/points",
        json={
            "points": [{
                "id": doc_id,
                "vector": vector,
                "payload": {"text": text, **metadata}
            }]
        },
        timeout=10
    )
    resp.raise_for_status()

def ingest(text, metadata=None):
    ensure_collection()
    chunks = chunk_text(text)
    meta = metadata or {}
    time.sleep(2)  # Let collection settle after creation
    for i, chunk in enumerate(chunks):
        doc_id = str(uuid.uuid4())
        result = embed_texts([chunk])
        # TEI returns list of lists directly from /embed
        if isinstance(result, list):
            vector = result[0]
        else:
            vector = result["data"][0]["embedding"]
        upsert_point(doc_id, vector, chunk, {**meta, "chunk_index": i})
        print(f"  Chunk {i+1}/{len(chunks)} stored ({len(chunk)} chars)")
    return len(chunks)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        # File ingestion
        with open(sys.argv[1]) as f:
            text = f.read()
        source = sys.argv[1]
    else:
        # Stdin
        text = sys.stdin.read()
        source = "stdin"
    
    meta = {"source": source}
    n = ingest(text, meta)
    print(f"Done: {n} chunks stored")