#!/bin/bash
# Start FAISS-based RAG API server
# Usage: ./start.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
export CONTEXT_HISTORY_DIR="${CONTEXT_HISTORY_DIR:-$SCRIPT_DIR/data/contexts}"

# Load .env if it exists and has real key
if [ -f "$SCRIPT_DIR/.env" ]; then
    source "$SCRIPT_DIR/.env"
fi

# Fallback: try to get from hermes config
if [ -z "$LLM_API_KEY" ] || [ "$LLM_API_KEY" = "sk-cp-..." ]; then
    HERMES_ENV="$HOME/.hermes/.env"
    if [ -f "$HERMES_ENV" ]; then
        source "$HERMES_ENV" 2>/dev/null
    fi
fi

VENV="$SCRIPT_DIR/venv"
UVICORN_PORT="${UVICORN_PORT:-8003}"

echo "Starting FAISS RAG API on port $UVICORN_PORT..."
echo "Data dir: $DATA_DIR"
echo "Embedding: sentence-transformers/all-MiniLM-L6-v2 (384 dim)"
echo "LLM: $LLM_PROVIDER / $LLM_MODEL"

"$VENV/bin/python" -m uvicorn api.main:app --host 0.0.0.0 --port "$UVICORN_PORT" --no-access-log