#!/usr/bin/env bash
# Smoke test for the deployed MLflow server, using only curl.
#   ./scripts/check_server.sh                  # reads the URL from `terraform output`
#   ./scripts/check_server.sh http://1.2.3.4:5000
#
# Waits for /health, then creates an experiment and a run, logs a metric through
# the REST API, and reads it back.
set -euo pipefail

URL="${1:-$(terraform output -raw mlflow_url)}"
echo "MLflow server: $URL"

echo -n "waiting for /health "
for i in $(seq 1 60); do
  if curl -sf -m 5 "$URL/health" >/dev/null; then echo " OK"; break; fi
  echo -n "."; sleep 10
  if [ "$i" = 60 ]; then echo; echo "not healthy after 10 minutes; check: terraform output startup_log_command"; exit 1; fi
done

api() { curl -sf -m 60 -X "$1" "$URL/api/2.0/mlflow/$2" -H 'Content-Type: application/json' ${3:+-d "$3"}; }
field() { sed -n "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p"; }

EXP_NAME="smoke-test-$(date +%Y%m%d-%H%M%S)"
EXP_ID=$(api POST experiments/create "{\"name\": \"$EXP_NAME\"}" | field experiment_id)
echo "created experiment $EXP_NAME (id $EXP_ID)"

RUN_ID=$(api POST runs/create "{\"experiment_id\": \"$EXP_ID\", \"run_name\": \"curl-check\"}" | field run_id)
api POST runs/log-metric "{\"run_id\": \"$RUN_ID\", \"key\": \"smoke_metric\", \"value\": 0.42, \"timestamp\": $(date +%s)000}" >/dev/null
api POST runs/update "{\"run_id\": \"$RUN_ID\", \"status\": \"FINISHED\"}" >/dev/null

if api GET "runs/get?run_id=$RUN_ID" | grep -q '"smoke_metric"'; then
  echo "logged and read back smoke_metric on run $RUN_ID"
  echo "PASS"
else
  echo "FAIL: metric not found on run $RUN_ID"; exit 1
fi
