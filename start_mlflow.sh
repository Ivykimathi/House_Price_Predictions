#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"; cd "$PROJECT_DIR"
exec .venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
