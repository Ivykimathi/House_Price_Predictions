#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"; cd "$PROJECT_DIR"
exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
