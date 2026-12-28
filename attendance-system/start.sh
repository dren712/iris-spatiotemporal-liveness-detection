#!/usr/bin/env bash
set -euo pipefail

mkdir -p data models app/static/uploads/students app/static/uploads/fake_attempts

CHECKPOINT_PATH="${LIVENESS_CHECKPOINT_PATH:-models/final_mobilenetv3_lstm.pt}"

if [[ -n "${MODEL_URL:-}" && ! -f "$CHECKPOINT_PATH" ]]; then
  echo "[start.sh] Downloading liveness checkpoint from MODEL_URL -> $CHECKPOINT_PATH"
  if [[ -n "${HF_TOKEN:-}" ]]; then
    curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" "$MODEL_URL" -o "$CHECKPOINT_PATH"
  else
    curl -fsSL "$MODEL_URL" -o "$CHECKPOINT_PATH"
  fi
fi

PORT="${PORT:-8000}"
echo "[start.sh] Starting FastAPI server on 0.0.0.0:${PORT}"
exec uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
