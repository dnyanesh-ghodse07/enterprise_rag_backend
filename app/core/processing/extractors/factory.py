"""
Extractor factory — selects the right extractor for each file type.
"""

import asyncio
import logging
from pathlib import Path

from app.core.processing.extractors.base import BaseExtractor
from app.core.processing.extractors.pdf_extractor import PDFExtractor
from app.core.processing.extractors.docx_extractor import DOCXExtractor
from app.core.processing.extractors.text_extractor import TextExtractor
from app.core.storage import get_storage

logger = logging.getLogger(__name__)

# Registry of all available extractors
_EXTRACTORS: list[BaseExtractor] = [
    PDFExtractor(),
    DOCXExtractor(),
    TextExtractor(),
]


def get_extractor(mime_type: str) -> BaseExtractor | None:
    """
    Get the appropriate extractor for a MIME type.
    
    Returns None if no extractor can handle the type.
    """
    for extractor in _EXTRACTORS:
        if extractor.can_handle(mime_type):
            return extractor
    
    logger.warning(f"No extractor found for MIME type: {mime_type}")
    return None


def get_supported_mime_types() -> list[str]:
    """Return all MIME types we can extract text from."""
    mime_types = []
    for extractor in _EXTRACTORS:
        mime_types.extend(extractor.supported_mime_types)
    return mime_types


async def extract_text(
    file_or_key: str | Path | bytes,
    mime_type: str | None = None,
    filename: str | None = None,
) -> tuple[str, int]:
    """
    Extract text and page count from a file, storage key, or raw bytes.

    Args:
        file_or_key: Storage key (e.g. 'tenants/...'), local file path, or raw bytes.
        mime_type: MIME type of the file (e.g. 'application/pdf').
        filename: Optional original filename for format detection and logging.

    Returns:
        tuple[str, int]: (extracted_text, page_count)

    Raises:
        ValueError: If no extractor is available for the MIME type.
        RuntimeError: If text extraction fails.
    """
    content: bytes
    if isinstance(file_or_key, (bytes, bytearray)):
        content = bytes(file_or_key)
        name = filename or "document"
    else:
        path_str = str(file_or_key)
        name = filename or Path(path_str).name
        local_path = Path(path_str)

        if local_path.is_file():
            content = await asyncio.to_thread(local_path.read_bytes)
        else:
            storage = get_storage()
            content = await storage.get(path_str)

    resolved_mime = mime_type
    if not resolved_mime and name:
        import mimetypes
        resolved_mime, _ = mimetypes.guess_type(name)

    if not resolved_mime:
        resolved_mime = "text/plain"

    extractor = get_extractor(resolved_mime)
    if not extractor:
        # Check text extractor fallback
        text_ext = TextExtractor()
        if text_ext.can_handle(resolved_mime):
            extractor = text_ext
        else:
            raise ValueError(f"No extractor available for MIME type: {resolved_mime}")

    result = await extractor.extract(content, name)
    if not result.success:
        raise RuntimeError(result.error or f"Text extraction failed for {name}")

    page_count = len(result.pages) or result.metadata.get("total_pages", 1) or 1
    return result.text, page_count

