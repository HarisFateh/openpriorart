"""Readers for European Patent Office bulk data."""

from .bulk import DocEntry, iter_documents, list_documents
from .parse import expand_claim_ranges, parse_categories, parse_ep_xml

__all__ = [
    "DocEntry",
    "expand_claim_ranges",
    "iter_documents",
    "list_documents",
    "parse_categories",
    "parse_ep_xml",
]
