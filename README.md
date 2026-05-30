# Hermes RAG System — FAISS-based, No Docker

A lightweight, single-process RAG pipeline. No Qdrant, no TEI, no Docker containers.

---

## Stack

| Component | Tool | Why |
|-----------|------|-----|
| Vector DB | FAISS (IndexFlatIP) | In-process, ~0.1ms search, no server needed |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | 384 dim, 90MB, runs in same process |
| LLM | MiniMax (or any OpenAI-compatible API) | No GPU needed |

RAM: ~822MB total (vs ~1.2GB for the old 3-container setup)

---

## Quick Start

```bash
cd ~/hermes-rag

# API key is loaded from ~/.hermes/.env automatically when using start.sh
# Or set manually:
export LLM_API_KEY=your_key_here

# Start (no docker needed)
./start.sh

# Verify
curl http://localhost:8003/health
```

### Using the Dashboard (localhost:5173)

```bash
cd ~/hermes-rag-dashboard
npx vite --host 127.0.0.1 --port 5173
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/health` | System health + stats |
| GET | `/info` | Python/framework info |
| POST | `/query` | RAG question answering |
| POST | `/ingest` | Add a document |
| GET | `/chunks` | List indexed chunks |
| POST | `/search` | Semantic search |
| GET | `/cache/stats` | Cache metrics |
| GET | `/context/stats` | Context history stats |
| DELETE | `/documents/{name}` | Delete by source |

---

## Feeding Data

```bash
# Single document
curl -X POST http://localhost:8003/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "Your document content...", "source": "my-doc"}'

# Query it
curl -X POST http://localhost:8003/query \
  -H "Content-Type: application/json" \
  -d '{"question": "what is this about?"}'
```

---

## Environment Variables

| Variable | Default | Notes |
|----------|---------|-------|
| `LLM_API_KEY` | from `~/.hermes/.env` | MiniMax API key |
| `LLM_PROVIDER` | `minimax` | LLM provider |
| `LLM_MODEL` | `MiniMax-M2.7` | Model name |
| `LLM_BASE_URL` | `https://api.minimax.io/v1` | API base |
| `DATA_DIR` | `./data` | FAISS index + docs |
| `CONTEXT_HISTORY_DIR` | `./data/contexts` | Context sessions |
| `UVICORN_PORT` | `8003` | Server port |

---

## Legacy Setup (Docker-based)

The old Qdrant + TEI + Docker setup is preserved in:
- `docker-compose.legacy.yml` — original multi-container config
- `Dockerfile.legacy.qdrant` — Qdrant container config

To restore the Docker setup someday:
```bash
docker compose -f docker-compose.legacy.yml up -d
```

---

## File Structure

```
hermes-rag/
├── api/
│   ├── main.py              # FastAPI RAG server (FAISS + sentence-transformers)
│   ├── requirements.txt
│   └── Dockerfile
├── data/                    # FAISS index + documents + context history
│   ├── contexts/
│   ├── docs.jsonl
│   └── faiss_index.bin
├── scripts/                 # Utility scripts
├── venv/                    # Python virtual environment
├── start.sh                 # Start script (loads key from ~/.hermes/.env)
├── docker-compose.yml       # (placeholder — legacy)
├── docker-compose.legacy.yml  # Original multi-container setup (preserved)
├── Dockerfile.legacy.qdrant # Original Qdrant Dockerfile (preserved)
└── README.md
```