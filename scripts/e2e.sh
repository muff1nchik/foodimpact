#!/bin/sh
# Браузерный сценарий на отдельном стенде: свои порты и том, основная демобаза не затрагивается.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export E2E_COMPOSE_PROJECT=foodimpact-e2e
export GUEST_MODE=0 E2E_GUEST_MODE=0 GUEST_COOKIE_SECURE=0
if [ "${1:-}" = --guest ]; then
  shift
  export GUEST_MODE=1 E2E_GUEST_MODE=1 GUEST_SESSION_LIMIT=3 GUEST_SESSION_TTL_SECONDS=3600
  set -- --project mobile --grep 'отзыв партии до утверждения|гостевая сессия' "$@"
fi
export WEB_PORT="${E2E_WEB_PORT:-18080}" API_PORT="${E2E_API_PORT:-18000}" DB_PORT="${E2E_DB_PORT:-55329}"
compose() { docker compose -p "$E2E_COMPOSE_PROJECT" -f "$ROOT/compose.yaml" "$@"; }
trap 'compose down -v >/dev/null 2>&1' EXIT
compose down -v >/dev/null 2>&1
compose up -d --build --wait
cd frontend
E2E_BASE_URL="http://127.0.0.1:$WEB_PORT" npx playwright test "$@"
