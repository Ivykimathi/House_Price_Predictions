#!/usr/bin/env bash
# Starts Airflow scheduler (background) + webserver on http://localhost:8080 (login admin/admin)
source "$(dirname "$0")/env.sh"; cd "$PROJECT_DIR"
airflow db migrate >/dev/null
airflow users create -u admin -p admin -f Admin -l User -r Admin -e admin@example.com >/dev/null 2>&1 || true
airflow scheduler > logs_scheduler.txt 2>&1 &
exec airflow webserver --port 8080
