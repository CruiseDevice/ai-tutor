"""Tests for the shape of DocumentService, which document processing depends on."""
import inspect

import app.services.document_service as document_service_module
from app.services.document_service import DocumentService


def test_module_defines_document_service_once():
    """A second definition silently shadows every method defined before it."""
    source = inspect.getsource(document_service_module)
    assert source.count("\nclass DocumentService:") == 1


def test_document_service_exposes_every_method_its_paths_call():
    """Upload, processing and the helpers they call must all be on the one class."""
    service = DocumentService()

    for name in (
        "upload_to_s3",
        "get_signed_url",
        "process_document_streaming",
        "process_document",
        "_generate_embeddings_parallel",
        "_save_chunks_parallel",
        "_extract_and_save_sentences",
        "_chunk_with_semantic_boundaries",
    ):
        assert callable(getattr(service, name)), name
    assert service.embedding_service is not None
