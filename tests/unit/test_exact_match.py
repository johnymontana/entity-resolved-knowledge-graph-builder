"""Tests for ExactMatchResolver."""

import pytest

from erkg.extraction.models import ExtractedEntity, Span
from erkg.resolution.exact_match import ExactMatchResolver


class TestExactMatchResolver:
    """Tests for exact match entity resolution."""

    def test_resolve_identical_entities(self):
        """Test that identical entities are merged."""
        resolver = ExactMatchResolver(case_sensitive=False)
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="apple", entity_type="company", confidence=0.85),
            ExtractedEntity(text="APPLE", entity_type="company", confidence=0.8),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].mention_count == 3
        assert "Apple" in resolved[0].aliases
        assert "apple" in resolved[0].aliases
        assert "APPLE" in resolved[0].aliases

    def test_resolve_preserves_different_types(self):
        """Test that entities of different types are not merged."""
        resolver = ExactMatchResolver()
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="Apple", entity_type="fruit", confidence=0.8),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 2
        types = {r.entity_type for r in resolved}
        assert types == {"company", "fruit"}

    def test_resolve_case_sensitive(self):
        """Test case-sensitive matching."""
        resolver = ExactMatchResolver(case_sensitive=True)
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="apple", entity_type="company", confidence=0.85),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 2

    def test_resolve_empty_list(self):
        """Test handling empty input."""
        resolver = ExactMatchResolver()
        resolved = resolver.resolve([])
        assert resolved == []

    def test_resolve_single_entity(self):
        """Test single entity is returned unchanged."""
        resolver = ExactMatchResolver()
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].canonical_name == "Apple"
        assert resolved[0].mention_count == 1

    def test_resolve_whitespace_normalization(self):
        """Test that whitespace differences are handled."""
        resolver = ExactMatchResolver()
        entities = [
            ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.9),
            ExtractedEntity(text="Tim  Cook", entity_type="person", confidence=0.85),
            ExtractedEntity(text=" Tim Cook ", entity_type="person", confidence=0.8),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].mention_count == 3

    def test_find_matches(self):
        """Test finding matches without resolving."""
        resolver = ExactMatchResolver()
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="apple", entity_type="company", confidence=0.85),
            ExtractedEntity(text="Microsoft", entity_type="company", confidence=0.88),
        ]

        matches = resolver.find_matches(entities)

        assert len(matches) == 1
        assert matches[0].similarity_score == 1.0
        assert matches[0].match_type == "exact"

    def test_canonical_name_selection(self):
        """Test canonical name is selected correctly (most frequent)."""
        resolver = ExactMatchResolver()
        entities = [
            ExtractedEntity(text="apple", entity_type="company"),
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Apple", entity_type="company"),  # Most frequent
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].canonical_name == "Apple"  # Most frequent form

    def test_confidence_averaging(self):
        """Test that confidence is averaged correctly."""
        resolver = ExactMatchResolver()
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="apple", entity_type="company", confidence=0.8),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].confidence == pytest.approx(0.85, abs=0.01)

    def test_source_entities_preserved(self):
        """Test that source entities are preserved in resolved entity."""
        resolver = ExactMatchResolver()
        e1 = ExtractedEntity(text="Apple", entity_type="company", confidence=0.9)
        e2 = ExtractedEntity(text="apple", entity_type="company", confidence=0.8)
        entities = [e1, e2]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert len(resolved[0].source_entities) == 2
        assert e1 in resolved[0].source_entities
        assert e2 in resolved[0].source_entities
