#!/usr/bin/env bash
# Start the service, wait for it, ask three questions from the terminal.
# Used for the demo recording; safe to re-run.
set -euo pipefail

cd "$(dirname "$0")/.."
. .venv/bin/activate

PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}"

uvicorn app.main:app --port "$PORT" --log-level warning &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -sf "$BASE/health" >/dev/null 2>&1; then break; fi
  sleep 1
done

echo "GET /health -> $(curl -s "$BASE/health")"
echo

for question in \
  "How much paternity leave do I get?" \
  "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?" \
  "Can I bring my dog to the office?"; do
  echo "POST /ask  {\"question\": \"$question\"}"
  curl -s -X POST "$BASE/ask" -H 'Content-Type: application/json' \
    -d "{\"question\": \"$question\"}" | python -m json.tool
  echo
done
