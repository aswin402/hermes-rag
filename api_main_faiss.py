# Hermes RAG API — FAISS-based (no Qdrant/TEI containers)
# FastAPI + FAISS + sentence-transformers (in-process) + MiniMax LLM
# Features: semantic cache, context summarization, adaptive retrieval

import os, json, time, uuid, re, logging, pickle, math
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("hermes_rag")

app = FastAPI(title="Hermes RAG API — FAISS Edition", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────

DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
DATA_DIR.mkdir(exist_ok=True)

INDEX_PATH = DATA_DIR / "faiss_index.bin"
DOCS_PATH  = DATA_DIR / "documents.json"
META_PATH  = DATA_DIR / "metadata.json"

COLLECTION     = os.getenv("COLLECTION_NAME", "hermes_docs")
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", "64"))
TOP_K          = int(os.getenv("TOP_K", "8"))
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 outputs 384

# LLM config
LLM_PROVIDER   = os.getenv("LLM_PROVIDER", "minimax")
LLM_MODEL      = os.getenv("LLM_MODEL", "MiniMax-M2.7")
LLM_API_KEY    = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL   = os.getenv("LLM_BASE_URL", "https://api.minimax.io/v1")

# Cache config
CACHE_THRESHOLD   = float(os.getenv("CACHE_THRESHOLD", "0.85"))
CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "5000"))
CACHE_TTL_HOURS   = int(os.getenv("CACHE_TTL_HOURS", "24"))

# Context manager
CONTEXT_MAX_TOKENS    = int(os.getenv("CONTEXT_MAX_TOKENS", "16000"))
CONTEXT_SUMMARIZE_AT  = float(os.getenv("CONTEXT_SUMMARIZE_AT", "0.70"))
CONTEXT_HISTORY_DIR   = os.getenv("CONTEXT_HISTORY_DIR", "/app/data/contexts")
Path(CONTEXT_HISTORY_DIR).mkdir(exist_ok=True)

# ── In-memory stores ─────────────────────────────────────────────────────────

_semantic_cache: OrderedDict[str, dict] = OrderedDict()
_conversation_history: dict[str, list[dict]] = {}
_parent_store: dict[str, dict] = {}
_cache_hits = 0
_cache_misses = 0

# ── FAISS index + document store ────────────────────────────────────────────

_index = None          # faiss.Index
_doc_store: list[dict] = []  # parallel to FAISS vectors — each has {id, text, metadata}

def _init_index():
    global _index, _doc_store
    if INDEX_PATH.exists():
        try:
            _index = faiss.read_index(str(INDEX_PATH))
            meta = pickle.loads(INDEX_PATH.read_bytes().split(b"###META###")[1]) if b"###META###" in open(INDEX_PATH, 'rb').read() else None
            # Simpler: load doc store from json
            if DOCS_PATH.exists():
                _doc_store = json.loads(DOCS_PATH.read_text())
            logger.info(f"Loaded FAISS index with { _index.ntotal if _index else 0 } vectors")
        except Exception as e:
            logger.warning(f"Failed to load index: {e}, creating new")
            _index = None
            _doc_store = []

    if _index is None:
        # Inner product = cosine similarity (vectors are L2-normalized)
        _index = faiss.IndexFlatIP(EMBEDDING_DIM)
        _index = faiss.IndexIDMap(_index)
        _doc_store = []
        logger.info("Created new FAISS index (IndexFlatIP, L2-normalized)")


class FAISSManager:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = None
        self.model_name = model_name
        self._device = "cpu"

    def load(self):
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name} ...")
            self.model = SentenceTransformer(self.model_name, device=self._device)
            logger.info(f"Model loaded. Embedding dim: {self.model.get_sentence_embedding_dimension()}")

    def embed(self, texts: List[str]) -> np.ndarray:
        self.load()
        # normalize for cosine similarity via inner product
        emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(emb, dtype=np.float32)

_encoder = FAISSManager()
_encoder.load()

# Initialize index on startup
_init_index()

# ── Persistence helpers ──────────────────────────────────────────────────────

def _save_index():
    if _index is not None and _index.ntotal > 0:
        # Save FAISS index + doc store
        faiss.write_index(_index, str(INDEX_PATH))
        DOCS_PATH.write_text(json.dumps(_doc_store, ensure_ascii=False))
        logger.info(f"Index saved: {_index.ntotal} vectors")

def _load_docs():
    global _doc_store
    if DOCS_PATH.exists():
        _doc_store = json.loads(DOCS_PATH.read_text())
    return _doc_store

# ── Models ────────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    text: str
    metadata: Optional[dict] = None

class IngestBatchRequest(BaseModel):
    documents: List[dict]

class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"
    top_k: Optional[int] = None
    use_rerank: bool = True
    use_cache: bool = True
    system_prompt: Optional[str] = None

class CacheQueryRequest(BaseModel):
    question: str
    threshold: Optional[float] = None
    session_id: Optional[str] = "default"

class SummarizeRequest(BaseModel):
    session_id: str = "default"
    force: bool = False

# ── Helpers: Embedding (local) ───────────────────────────────────────────────

def embed_texts_local(texts: List[str]) -> List[List[float]]:
    emb = _encoder.embed(texts)
    return emb.tolist()

# ── Helpers: LLM (MiniMax via HTTP) ──────────────────────────────────────────

import httpx

async def llm_chat(messages: List[dict]) -> str:
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"model": LLM_MODEL, "messages": messages, "stream": False}

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            f"{LLM_BASE_URL}/chat/completions",
            json=payload,
            headers=headers
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

# ── Helpers: Context Management ───────────────────────────────────────────────

def _get_history_path(session_id: str) -> str:
    return f"{CONTEXT_HISTORY_DIR}/{session_id}.json"

def _load_history(session_id: str) -> List[dict]:
    path = _get_history_path(session_id)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return _conversation_history.get(session_id, [])

def _save_history(session_id: str, history: List[dict]):
    path = _get_history_path(session_id)
    try:
        with open(path, "w") as f:
            json.dump(history, f)
    except OSError as e:
        logger.warning(f"Failed to save history: {e}")
    _conversation_history[session_id] = history

def add_to_history(session_id: str, role: str, content: str):
    history = _load_history(session_id)
    if role == "assistant":
        content = re.sub(r'<think>.*?', '', content, flags=re.DOTALL).strip()
    history.append({
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat(),
        "tokens": estimate_tokens(content)
    })
    _save_history(session_id, history)
    return history

def estimate_tokens(text: str) -> int:
    return len(text) // 4

def get_context_tokens(history: List[dict]) -> int:
    return sum(m.get("tokens", estimate_tokens(m.get("content", ""))) for m in history)

def should_summarize(history: List[dict]) -> bool:
    return get_context_tokens(history) > (CONTEXT_MAX_TOKENS * CONTEXT_SUMMARIZE_AT)

def _build_summary_prompt(history: List[dict]) -> str:
    messages_text = "\n".join([
        f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
        for m in history
    ])
    return (
        "You are a conversation summarizer. Compress the following conversation into a "
        "compact summary that preserves:\n"
        "- Key facts and decisions\n"
        "- User preferences and context\n"
        "- Current task/progress\n"
        "- Any unresolved questions\n\n"
        f"CONVERSATION:\n{messages_text}\n\n"
        "Respond with a concise summary followed by a brief 'Current Status:' section."
    )

async def summarize_history(session_id: str, force: bool = False) -> dict:
    history = _load_history(session_id)
    if not force and not should_summarize(history):
        return {"status": "skipped", "reason": "context_within_limits",
                "total_tokens": get_context_tokens(history), "messages_count": len(history)}
    if len(history) < 3:
        return {"status": "skipped", "reason": "too_few_messages",
                "total_tokens": get_context_tokens(history)}

    messages = [
        {"role": "system", "content": "You are a helpful conversation summarizer. Respond directly with the summary. Do not include any chain of thought or <think> tags."},
        {"role": "user", "content": _build_summary_prompt(history)}
    ]
    summary = await llm_chat(messages)
    summary = re.sub(r'<think>.*?', '', summary, flags=re.DOTALL).strip()

    recent = history[-2:] if len(history) >= 2 else history
    summary_msg = {
        "role": "system",
        "content": f"[Earlier conversation summary]\n{summary}",
        "timestamp": datetime.now().isoformat(),
        "tokens": estimate_tokens(summary),
        "is_summary": True
    }
    new_history = [summary_msg] + recent
    _save_history(session_id, new_history)
    return {
        "status": "summarized",
        "summary_preview": summary[:200],
        "original_messages": len(history),
        "compressed_to": len(new_history),
        "tokens_saved": get_context_tokens(history) - get_context_tokens(new_history)
    }

# ── Helpers: Semantic Cache ──────────────────────────────────────────────────

async def semantic_cache_lookup(question: str, session_id: str = "default",
                                threshold: float = None) -> Optional[dict]:
    global _cache_hits, _cache_misses
    if threshold is None:
        threshold = CACHE_THRESHOLD

    history = _load_history(session_id)
    for msg in reversed(history[-10:]):
        if msg.get("role") == "assistant" and msg.get("question", "").lower() == question.lower():
            _cache_hits += 1
            return {"cache_hit": True, "answer": msg["content"], "age_seconds": 0, "source": "exact_match"}

    try:
        q_vec = _encoder.embed([question])[0]
        for key, entry in list(_semantic_cache.items())[:50]:
            v1 = np.array(entry["embedding"], dtype=np.float32)
            v2 = np.array(q_vec, dtype=np.float32)
            sim = float(np.dot(v1, v2))  # inner product = cosine since normalized
            if sim >= threshold:
                _semantic_cache.move_to_end(key)
                age = (datetime.now() - entry["timestamp"]).total_seconds()
                _cache_hits += 1
                return {
                    "cache_hit": True, "answer": entry["answer"],
                    "score": round(sim, 3), "age_seconds": int(age), "source": "semantic_cache"
                }
    except Exception as e:
        logger.warning(f"Cache lookup failed: {e}")

    _cache_misses += 1
    return None

async def semantic_cache_store(question: str, answer: str, session_id: str = "default"):
    global _cache_hits, _cache_misses
    try:
        q_vec = _encoder.embed([question])[0]
        cache_key = f"{session_id}:{uuid.uuid4().hex[:8]}"
        _semantic_cache[cache_key] = {
            "question": question, "answer": answer,
            "embedding": q_vec.tolist(),
            "timestamp": datetime.now(),
            "session_id": session_id
        }
        while len(_semantic_cache) > CACHE_MAX_ENTRIES:
            _semantic_cache.popitem(last=False)
    except Exception as e:
        logger.warning(f"Cache store failed: {e}")

# ── Helpers: Query Complexity ────────────────────────────────────────────────

def classify_query_complexity(query: str) -> str:
    query_lower = query.lower()
    word_count = len(query.split())
    complex_indicators = ["compare", "analyze", "explain", "difference", "versus",
                          "evaluate", "assess", "synthesize", "comprehensive",
                          "detailed", "thorough", "multi-step", "why and how"]
    simple_indicators = ["what is", "who is", "when did", "where is", "give me",
                        "list", "show", "tell me", "define", "quick"]
    complexity_score = sum(1 for ci in complex_indicators if ci in query_lower)
    simplicity_score = sum(1 for si in simple_indicators if si in query_lower)

    if complexity_score >= 2 or (complexity_score >= 1 and word_count > 20):
        return "complex"
    elif simplicity_score >= 1 and word_count < 10:
        return "simple"
    elif word_count > 15 or complexity_score >= 1:
        return "moderate"
    return "simple"

# ── Helpers: Chunking ─────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text.strip():
        return []
    if len(text) <= size:
        return [text.strip()]
    separator = "\n"
    parts = text.split(separator)
    chunks, current = [], ""
    for part in parts:
        if len(current) + len(part) <= size:
            current += (separator if current else "") + part
        else:
            if current.strip():
                chunks.append(current.strip())
            current = part
    if current.strip():
        chunks.append(current.strip())
    return chunks

# ── FAISS search ─────────────────────────────────────────────────────────────

def faiss_search(query_vector: np.ndarray, top_k: int = TOP_K, score_threshold: float = 0.0) -> List[dict]:
    if _index is None or _index.ntotal == 0:
        return []

    # search returns (distances, ids)
    D, I = _index.search(query_vector.reshape(1, -1).astype(np.float32), top_k * 3)

    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        if score_threshold > 0 and score < score_threshold:
            continue
        if idx < len(_doc_store):
            doc = _doc_store[int(idx)]
            results.append({
                "id": doc["id"],
                "score": round(float(score), 4),
                "text": doc["text"],
                "metadata": doc.get("metadata", {})
            })
    return results[:top_k]

# ── Routes: Health & Info ─────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "3.0.0",
        "engine": "faiss",
        "llm_provider": LLM_PROVIDER,
        "llm_model": LLM_MODEL,
        "embedding_model": _encoder.model_name,
        "embedding_dim": EMBEDDING_DIM,
        "vectors_indexed": int(_index.ntotal) if _index else 0,
        "features": ["semantic_cache", "context_summarization", "adaptive_retrieval"]
    }

@app.get("/info")
async def info():
    return {
        "framework": "FastAPI",
        "python_version": "3.11",
        "version": "3.0.0",
        "engine": "faiss + sentence-transformers",
        "embedding_model": _encoder.model_name,
    }

@app.get("/details")
async def details():
    import psutil
    return {
        "version": "3.0.0",
        "engine": "faiss",
        "embedding_model": _encoder.model_name,
        "embedding_dim": EMBEDDING_DIM,
        "vectors_indexed": int(_index.ntotal) if _index else 0,
        "cache_threshold": CACHE_THRESHOLD,
        "context_max_tokens": CONTEXT_MAX_TOKENS,
        "top_k": TOP_K,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "llm_provider": LLM_PROVIDER,
        "llm_model": LLM_MODEL,
        "system": {
            "cpu_count": psutil.cpu_count(),
            "total_ram_mb": round(psutil.virtual_memory().total / 1024 / 1024, 0),
            "available_ram_mb": round(psutil.virtual_memory().available / 1024 / 1024, 0),
            "disk_free_gb": round(psutil.disk_usage("/").free / 1024 / 1024 / 1024, 1),
        }
    }

# ── Routes: Search ────────────────────────────────────────────────────────────

@app.post("/search")
async def search_vectors(req: dict):
    query = req.get("query", "")
    top_k = req.get("top_k", TOP_K)
    if not query:
        raise HTTPException(status_code=400, detail="query is required")

    q_emb = _encoder.embed([query])
    results = faiss_search(q_emb[0], top_k=top_k)
    return {
        "results": results,
        "query": query,
        "count": len(results)
    }

# ── Routes: Cache ─────────────────────────────────────────────────────────────

@app.get("/cache/stats")
async def cache_stats():
    global _cache_hits, _cache_misses
    in_memory_count = len(_semantic_cache)
    total = _cache_hits + _cache_misses
    hit_rate = round(_cache_hits / total * 100, 1) if total > 0 else 0
    return {
        "in_memory_entries": in_memory_count,
        "threshold": CACHE_THRESHOLD,
        "max_entries": CACHE_MAX_ENTRIES,
        "ttl_hours": CACHE_TTL_HOURS,
        "hit_rate": hit_rate,
        "total_requests": total,
        "engine": "faiss",
    }

@app.post("/cache/lookup")
async def cache_lookup(req: CacheQueryRequest):
    result = await semantic_cache_lookup(req.question, req.session_id or "default", req.threshold)
    if result and result.get("cache_hit"):
        return result
    return {"cache_hit": False, "message": "No cache entry found"}

@app.post("/cache/store")
async def cache_store(req: CacheQueryRequest):
    metadata = req.dict()
    if "answer" not in metadata:
        raise HTTPException(status_code=400, detail="answer required in request")
    await semantic_cache_store(req.question, metadata["answer"], req.session_id or "default")
    return {"status": "stored"}

@app.delete("/cache/clear")
async def cache_clear(session_id: str = Query("default")):
    global _cache_hits, _cache_misses
    if session_id == "all":
        _semantic_cache.clear()
        _cache_hits = 0
        _cache_misses = 0
        return {"status": "all_cleared"}
    keys_to_remove = [k for k, v in _semantic_cache.items() if v.get("session_id") == session_id]
    for k in keys_to_remove:
        del _semantic_cache[k]
    return {"status": "cleared", "session_id": session_id, "entries_removed": len(keys_to_remove)}

# ── Routes: Context Management ────────────────────────────────────────────────

@app.get("/context/history")
async def get_history(session_id: str = Query("default"), limit: int = Query(50)):
    history = _load_history(session_id)
    total_tokens = get_context_tokens(history)
    return {
        "session_id": session_id,
        "messages": history[-limit:] if limit else history,
        "total_messages": len(history),
        "total_tokens": total_tokens,
        "token_limit": CONTEXT_MAX_TOKENS,
        "utilization_pct": round(total_tokens / CONTEXT_MAX_TOKENS * 100, 1),
        "should_summarize": should_summarize(history)
    }

@app.post("/context/add")
async def add_message(session_id: str = Query("default"), role: str = Query(...), content: str = Query(...)):
    if role not in ("user", "assistant", "system"):
        raise HTTPException(status_code=400, detail="role must be: user, assistant, or system")
    history = add_to_history(session_id, role, content)
    return {"status": "added", "session_id": session_id,
            "total_messages": len(history), "total_tokens": get_context_tokens(history)}

@app.post("/context/summarize")
async def summarize_context(req: SummarizeRequest):
    return await summarize_history(req.session_id, force=req.force)

@app.get("/context/stats")
async def context_stats(session_id: str = Query("default")):
    history = _load_history(session_id)
    total_tokens = get_context_tokens(history)
    role_counts = {"user": 0, "assistant": 0, "system": 0}
    for msg in history:
        role = msg.get("role", "unknown")
        if role in role_counts:
            role_counts[role] += 1
    summary_count = sum(1 for m in history if m.get("is_summary", False))
    return {
        "session_id": session_id,
        "total_messages": len(history),
        "total_tokens": total_tokens,
        "token_limit": CONTEXT_MAX_TOKENS,
        "utilization_pct": round(total_tokens / CONTEXT_MAX_TOKENS * 100, 1),
        "role_breakdown": role_counts,
        "summary_messages": summary_count,
        "should_summarize": should_summarize(history),
    }

@app.delete("/context/clear")
async def clear_context(session_id: str = Query("default")):
    _save_history(session_id, [])
    return {"status": "cleared", "session_id": session_id}

# ── Routes: Query (RAG) ───────────────────────────────────────────────────────

@app.post("/query")
async def query(req: QueryRequest):
    session_id = req.session_id or "default"
    top_k = req.top_k or TOP_K

    # Track in history
    add_to_history(session_id, "user", req.question)

    # ── 1. Semantic cache check ─────────────────────────────────────────────
    if req.use_cache:
        cache_result = await semantic_cache_lookup(req.question, session_id)
        if cache_result and cache_result.get("cache_hit"):
            add_to_history(session_id, "assistant", cache_result["answer"])
            return {
                "answer": cache_result["answer"],
                "sources": [],
                "retrieved_chunks": 0,
                "cache_hit": True,
                "cache_source": cache_result.get("source", "unknown"),
                "cache_score": cache_result.get("score", 1.0),
                "age_seconds": cache_result.get("age_seconds", 0),
                "model": LLM_MODEL
            }

    # ── 2. Adaptive retrieval ───────────────────────────────────────────────
    complexity = classify_query_complexity(req.question)
    if complexity == "complex":
        top_k = min(top_k + 4, TOP_K * 2)
        score_threshold = 0.0
    elif complexity == "simple":
        top_k = min(top_k - 2, 3)
        score_threshold = 0.7
    else:
        score_threshold = 0.5

    # ── 3. Embed + search ──────────────────────────────────────────────────
    q_emb = _encoder.embed([req.question])
    results = faiss_search(q_emb[0], top_k=top_k, score_threshold=score_threshold)

    if not results:
        return {
            "answer": "No relevant information found in the knowledge base.",
            "sources": [], "retrieved_chunks": 0,
            "cache_hit": False, "complexity": complexity
        }

    # ── 4. Build context ───────────────────────────────────────────────────
    context_parts, sources = [], []
    for r in results:
        context_parts.append(f"[Source {r['id'][:8]}]: {r['text']}")
        sources.append({
            "id": r["id"],
            "text": r["text"][:300],
            "metadata": r.get("metadata", {}),
            "score": r.get("score", 0)
        })
    context = "\n\n".join(context_parts)

    # ── 5. Generate answer ──────────────────────────────────────────────────
    system = req.system_prompt or (
        "You are a helpful AI assistant. Answer based ONLY on the provided context below. "
        "If the answer isn't in the context, clearly state that you don't have that information. "
        "Cite sources when relevant using [Source ID] format."
    )
    if complexity == "complex":
        system += " Provide a thorough, detailed answer."
    elif complexity == "simple":
        system += " Give a concise, direct answer."

    answer = await llm_chat([
        {"role": "system", "content": system},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {req.question}\n\nANSWER:"}
    ])

    # ── 6. Cache answer ────────────────────────────────────────────────────
    if req.use_cache and answer:
        await semantic_cache_store(req.question, answer, session_id)

    add_to_history(session_id, "assistant", answer)

    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(results),
        "cache_hit": False,
        "complexity": complexity,
        "adaptive_top_k": top_k,
        "model": LLM_MODEL
    }

# ── Routes: Ingest ────────────────────────────────────────────────────────────

@app.post("/ingest")
async def ingest(req: IngestRequest):
    global _index, _doc_store
    chunks = chunk_text(req.text)
    meta = req.metadata or {}

    ids = []
    for i, chunk in enumerate(chunks):
        doc_id = str(uuid.uuid4())
        vec = _encoder.embed([chunk])[0]
        _index.add_with_ids(np.array([vec], dtype=np.float32), np.array([len(_doc_store)], dtype=np.int64))
        _doc_store.append({"id": doc_id, "text": chunk, "metadata": {**meta, "chunk_index": i}})
        ids.append(doc_id)

    _save_index()
    logger.info(f"Ingested {len(chunks)} chunks")
    return {"status": "ok", "chunks_created": len(chunks), "ids": ids}

@app.post("/ingest/batch")
async def ingest_batch(req: IngestBatchRequest, background: BackgroundTasks):
    background.add_task(_batch_ingest, req.documents)
    return {"status": "accepted", "count": len(req.documents)}

async def _batch_ingest(documents: List[dict]):
    global _index, _doc_store
    total = 0
    for doc in documents:
        text = doc["text"]
        meta = doc.get("metadata", {})
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            doc_id = str(uuid.uuid4())
            try:
                vec = _encoder.embed([chunk])[0]
                _index.add_with_ids(np.array([vec], dtype=np.float32), np.array([len(_doc_store)], dtype=np.int64))
                _doc_store.append({"id": doc_id, "text": chunk, "metadata": {**meta, "chunk_index": i}})
                total += 1
            except Exception as e:
                logger.error(f"Failed: {doc_id} — {e}")
    _save_index()
    logger.info(f"Batch done: {total} chunks")

# ── Routes: Collection ────────────────────────────────────────────────────────

@app.get("/collection/info")
async def collection_info():
    return {
        "result": {
            "status": "green",
            "vectors_count": int(_index.ntotal) if _index else 0,
            "embedding_dim": EMBEDDING_DIM,
            "engine": "faiss IndexFlatIP"
        },
        "status": "ok"
    }

@app.get("/collection")
async def list_collections():
    return {"collections": [{"name": COLLECTION, "vectors_count": int(_index.ntotal) if _index else 0}]}

# ── Routes: Chunks ─────────────────────────────────────────────────────────────

@app.get("/chunks")
async def list_chunks(limit: int = 100, offset: int = 0):
    """List all chunks grouped by document."""
    docs = {}
    for doc in _doc_store[offset:offset+limit]:
        title = doc.get("metadata", {}).get("title") or doc.get("metadata", {}).get("source") or "Untitled"
        if title not in docs:
            docs[title] = []
        docs[title].append({
            "id": doc["id"],
            "text": doc.get("text", ""),
            "chunk_index": doc.get("metadata", {}).get("chunk_index", 0),
            "metadata": {k: v for k, v in doc.get("metadata", {}).items() if k not in ("text", "chunk_index")}
        })

    return {
        "documents": [{"title": t, "chunks": chunks, "count": len(chunks)} for t, chunks in sorted(docs.items())],
        "total_chunks": len(_doc_store),
        "vectors_indexed": int(_index.ntotal) if _index else 0,
        "engine": "faiss"
    }

@app.post("/chunks/delete_all")
async def delete_all_chunks():
    global _index, _doc_store
    _index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBEDDING_DIM))
    _doc_store = []
    if INDEX_PATH.exists():
        INDEX_PATH.unlink()
    if DOCS_PATH.exists():
        DOCS_PATH.unlink()
    return {"status": "ok", "message": "All chunks deleted"}

@app.delete("/chunks/{chunk_id}")
async def delete_chunk(chunk_id: str):
    global _index, _doc_store
    idx_to_remove = None
    for i, doc in enumerate(_doc_store):
        if doc["id"] == chunk_id:
            idx_to_remove = i
            break

    if idx_to_remove is None:
        raise HTTPException(status_code=404, detail=f"Chunk not found: {chunk_id}")

    # Remove from doc store
    _doc_store.pop(idx_to_remove)

    # Rebuild index (FAISS doesn't support direct removal — rebuild from doc_store)
    if len(_doc_store) > 0:
        texts = [d["text"] for d in _doc_store]
        vecs = _encoder.embed(texts)
        _index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBEDDING_DIM))
        _index.add_with_ids(vecs.astype(np.float32), np.arange(len(_doc_store), dtype=np.int64))
    else:
        _index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBEDDING_DIM))

    _save_index()
    return {"status": "ok", "deleted": chunk_id}

@app.delete("/documents/{document_name}")
async def delete_document(document_name: str):
    global _index, _doc_store
    original_count = len(_doc_store)
    remaining = [d for d in _doc_store if d.get("metadata", {}).get("title") != document_name and d.get("metadata", {}).get("source") != document_name]

    if len(remaining) == original_count:
        raise HTTPException(status_code=404, detail=f"No document found: '{document_name}'")

    _doc_store = remaining

    # Rebuild index
    if len(_doc_store) > 0:
        texts = [d["text"] for d in _doc_store]
        vecs = _encoder.embed(texts)
        _index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBEDDING_DIM))
        _index.add_with_ids(vecs.astype(np.float32), np.arange(len(_doc_store), dtype=np.int64))
    else:
        _index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBEDDING_DIM))

    _save_index()
    deleted = original_count - len(_doc_store)
    return {"status": "ok", "deleted": deleted, "document": document_name}

# ── Routes: Docker Stats (fallback only — no docker needed anymore) ──────────

@app.get("/docker-stats")
async def docker_stats():
    """FAISS runs in-process — no Docker containers needed anymore.
    Return placeholder stats reflecting the new lightweight architecture."""
    import psutil
    vm = psutil.virtual_memory()
    return [
        {
            "name": "hermes_rag_api",
            "cpu": "0.00%",
            "memUsage": f"{psutil.Process().memory_info().rss // (1024*1024)}MiB",
            "memLimit": f"{int(vm.total / 1024 / 1024)}MiB",
            "memPerc": f"{psutil.Process().memory_info().rss / vm.total * 100:.1f}%",
            "netIO": "0B / 0B",
            "status": "running",
            "note": "FAISS in-process — no external containers"
        }
    ]