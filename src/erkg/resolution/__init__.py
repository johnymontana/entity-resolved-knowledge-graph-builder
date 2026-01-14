"""Entity resolution strategies for deduplicating extracted entities."""

from erkg.resolution.base import EntityResolver, ResolutionMatch, ResolvedEntity
from erkg.resolution.composite import CompositeResolver
from erkg.resolution.exact_match import ExactMatchResolver
from erkg.resolution.fuzzy_match import FuzzyMatchResolver
from erkg.resolution.semantic_match import SemanticMatchResolver

__all__ = [
    "EntityResolver",
    "ResolvedEntity",
    "ResolutionMatch",
    "ExactMatchResolver",
    "FuzzyMatchResolver",
    "SemanticMatchResolver",
    "CompositeResolver",
]
