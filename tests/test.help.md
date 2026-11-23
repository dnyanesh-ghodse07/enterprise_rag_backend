cd backend

# ─── Run ALL unit tests ──────────────────────────
pytest tests/unit/ -v
# Expected: ~20+ tests, all passing, < 5 seconds

# ─── Run with coverage report ────────────────────
pytest tests/unit/ --cov=app --cov-report=term-missing
# Shows which lines are NOT tested

# ─── Run integration tests ───────────────────────
pytest tests/integration/ -v
# Expected: ~10+ tests, needs database, < 30 seconds

# ─── Run a specific test file ────────────────────
pytest tests/unit/test_retry.py -v

# ─── Run a specific test class ───────────────────
pytest tests/unit/test_retry.py::TestRetryPolicy -v

# ─── Run a specific test method ──────────────────
pytest tests/unit/test_retry.py::TestRetryPolicy::test_exponential_backoff_without_jitter -v

# ─── Run evaluation suite (uses real APIs) ───────
pytest tests/evaluation/ -m evaluation -v --timeout=600

# ─── Run everything ─────────────────────────────
pytest -v --cov=app --cov-report=html
# Open htmlcov/index.html for visual coverage report
