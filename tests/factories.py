"""
Test data factories — create realistic test data easily.

FACTORIES generate test objects with sensible defaults.
Override only the fields you care about in each test.

USAGE:
  # Create a document with defaults
  doc = DocumentFactory.create()
  
  # Create with custom title
  doc = DocumentFactory.create(title="Q4 Report")
  
  # Create a batch
  docs = DocumentFactory.create_batch(10)
"""

from uuid import uuid4
from datetime import datetime, timezone


class TenantFactory:
    """Generate test tenant data."""
    
    _counter = 0
    
    @classmethod
    def create(cls, **overrides) -> dict:
        cls._counter += 1
        defaults = {
            "id": uuid4(),
            "name": f"Test Corp {cls._counter}",
            "slug": f"test-corp-{cls._counter}",
        }
        defaults.update(overrides)
        return defaults


class UserFactory:
    """Generate test user data."""
    
    _counter = 0
    
    @classmethod
    def create(cls, **overrides) -> dict:
        cls._counter += 1
        defaults = {
            "id": uuid4(),
            "email": f"user{cls._counter}@test.com",
            "full_name": f"Test User {cls._counter}",
            "role": "user",
            "tenant_id": uuid4(),
        }
        defaults.update(overrides)
        return defaults


class DocumentFactory:
    """Generate test document data."""
    
    _counter = 0
    
    @classmethod
    def create(cls, **overrides) -> dict:
        cls._counter += 1
        defaults = {
            "id": uuid4(),
            "title": f"Test Document {cls._counter}",
            "filename": f"test_doc_{cls._counter}.pdf",
            "mime_type": "application/pdf",
            "file_size": 1024 * 1024,  # 1MB
            "status": "ready",
            "current_version": 1,
            "tenant_id": uuid4(),
            "created_at": datetime.now(timezone.utc),
        }
        defaults.update(overrides)
        return defaults


class ChunkFactory:
    """Generate test chunk data."""
    
    _counter = 0
    
    @classmethod
    def create(cls, **overrides) -> dict:
        cls._counter += 1
        defaults = {
            "chunk_id": str(uuid4()),
            "content": f"This is test chunk content number {cls._counter}. "
                       f"It contains enough text to be meaningful for testing.",
            "chunk_index": cls._counter,
            "page_number": (cls._counter // 3) + 1,
            "section_heading": f"Section {cls._counter}",
            "token_count": 25,
            "document_id": str(uuid4()),
            "document_title": "Test Document",
        }
        defaults.update(overrides)
        return defaults
    
    @classmethod
    def create_batch(cls, count: int, **overrides) -> list[dict]:
        return [cls.create(**overrides) for _ in range(count)]


class GoldenTestCaseFactory:
    """Generate test cases for the golden test set."""
    
    @classmethod
    def create(cls, **overrides) -> dict:
        defaults = {
            "id": str(uuid4()),
            "question": "What was Q4 revenue?",
            "expected_answer": "Q4 revenue was $50 million.",
            "expected_sources": ["Q4 Financial Report"],
            "key_facts": ["$50 million", "Q4", "revenue"],
            "difficulty": "easy",
            "category": "factual",
        }
        defaults.update(overrides)
        return defaults
