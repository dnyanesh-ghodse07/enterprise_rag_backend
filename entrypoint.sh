#!/bin/bash
# ═══════════════════════════════════════════════════════
# COGNIX BACKEND ENTRYPOINT
#
# This script runs BEFORE the application starts.
# It handles:
#   1. Waiting for dependencies (database, qdrant)
#   2. Running database migrations
#   3. Starting the application
#
# WHY A SCRIPT:
# Docker's CMD only runs ONE command.
# We need to run multiple commands in sequence.
# ═══════════════════════════════════════════════════════

set -e  # Exit on any error

echo "╔══════════════════════════════════════╗"
echo "║       COGNIX Backend Starting        ║"
echo "╚══════════════════════════════════════╝"

# ─── Step 1: Wait for PostgreSQL ──────────────────────
echo "⏳ Waiting for PostgreSQL..."

MAX_RETRIES=30
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if python -c "
import asyncio
import asyncpg

async def check():
    conn = await asyncpg.connect('${DATABASE_URL}'.replace('+asyncpg', ''))
    await conn.close()

asyncio.run(check())
" 2>/dev/null; then
        echo "✅ PostgreSQL is ready!"
        break
    fi
    
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "   Attempt $RETRY_COUNT/$MAX_RETRIES..."
    sleep 2
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo "❌ PostgreSQL not available after $MAX_RETRIES attempts"
    exit 1
fi

# ─── Step 2: Run Database Migrations ──────────────────
echo "🔄 Running database migrations..."
alembic upgrade head
echo "✅ Migrations complete!"

# ─── Step 3: Start the Application ───────────────────
echo "🚀 Starting Cognix backend..."
echo "   Workers: ${GUNICORN_WORKERS:-4}"
echo "   Port: 8000"
echo ""

# Execute the CMD from Dockerfile (gunicorn)
exec "$@"
