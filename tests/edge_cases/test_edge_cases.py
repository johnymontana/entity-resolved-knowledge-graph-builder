"""Edge case tests for various scenarios."""

import pytest

from erkg.extraction.models import ExtractedEntity, ExtractionResult, Span
from erkg.resolution.composite import CompositeResolver
from erkg.resolution.exact_match import ExactMatchResolver


class TestEmptyInputs:
    """Tests for handling empty inputs."""

    def test_empty_text_extraction_result(self):
        """Test ExtractionResult with empty text."""
        result = ExtractionResult(
            source_text="",
            entities=[],
            relations=[],
        )

        assert result.entity_count == 0
        assert result.relation_count == 0
        assert result.entities_by_type() == {}

    def test_empty_entity_list_resolution(self):
        """Test resolution with empty entity list."""
        resolver = ExactMatchResolver()
        resolved = resolver.resolve([])

        assert resolved == []

    def test_whitespace_only_text(self):
        """Test entity with whitespace-only text."""
        entity = ExtractedEntity(
            text="   ",
            entity_type="unknown",
        )

        # Normalized text should be empty
        assert entity.normalized_text == ""


class TestUnicodeHandling:
    """Tests for Unicode text handling."""

    def test_unicode_entity_names(self):
        """Test entities with Unicode characters."""
        entities = [
            ExtractedEntity(text="北京", entity_type="location"),  # Beijing in Chinese
            ExtractedEntity(text="東京", entity_type="location"),  # Tokyo in Japanese
            ExtractedEntity(text="München", entity_type="location"),  # Munich in German
        ]

        resolver = ExactMatchResolver()
        resolved = resolver.resolve(entities)

        assert len(resolved) == 3

    def test_unicode_normalization(self):
        """Test that Unicode text is normalized correctly."""
        entity = ExtractedEntity(
            text="Café",
            entity_type="place",
        )

        assert entity.normalized_text == "café"

    def test_emoji_in_text(self):
        """Test handling of emoji in text."""
        entity = ExtractedEntity(
            text="Apple 🍎",
            entity_type="company",
        )

        assert "🍎" in entity.text


class TestOverlappingEntities:
    """Tests for overlapping entity spans."""

    def test_overlapping_span_detection(self):
        """Test detection of overlapping spans."""
        # "New York Times" contains "New York"
        span1 = Span(0, 8)  # "New York"
        span2 = Span(0, 14)  # "New York Times"

        assert span1.overlaps(span2)
        assert span2.overlaps(span1)
        assert span2.contains(span1)
        assert not span1.contains(span2)

    def test_nested_entities(self):
        """Test handling of nested entity mentions."""
        entities = [
            ExtractedEntity(
                text="New York",
                entity_type="location",
                span=Span(0, 8),
            ),
            ExtractedEntity(
                text="New York Times",
                entity_type="organization",
                span=Span(0, 14),
            ),
        ]

        # Should remain separate due to different types
        resolver = ExactMatchResolver()
        resolved = resolver.resolve(entities)

        assert len(resolved) == 2

    def test_adjacent_non_overlapping(self):
        """Test adjacent but non-overlapping spans."""
        span1 = Span(0, 5)
        span2 = Span(5, 10)

        assert not span1.overlaps(span2)
        assert not span2.overlaps(span1)


class TestSpecialCharacters:
    """Tests for special characters in entity names."""

    def test_punctuation_in_names(self):
        """Test entities with punctuation."""
        entities = [
            ExtractedEntity(text="Apple Inc.", entity_type="company"),
            ExtractedEntity(text="Apple Inc", entity_type="company"),
        ]

        resolver = ExactMatchResolver()
        resolved = resolver.resolve(entities)

        # These are different after normalization
        assert len(resolved) == 2

    def test_ampersand_in_names(self):
        """Test entities with ampersands."""
        entities = [
            ExtractedEntity(text="Johnson & Johnson", entity_type="company"),
            ExtractedEntity(text="Johnson and Johnson", entity_type="company"),
        ]

        resolver = ExactMatchResolver()
        resolved = resolver.resolve(entities)

        # Exact match won't merge these
        assert len(resolved) == 2

    def test_quotes_in_names(self):
        """Test entities with quotes."""
        entity = ExtractedEntity(
            text='"The Office"',
            entity_type="tv_show",
        )

        assert entity.text == '"The Office"'


class TestExtremeCases:
    """Tests for extreme/boundary cases."""

    def test_very_long_entity_name(self):
        """Test handling of very long entity names."""
        long_name = "A" * 10000
        entity = ExtractedEntity(
            text=long_name,
            entity_type="unknown",
        )

        assert len(entity.text) == 10000
        assert len(entity.normalized_text) == 10000

    def test_many_duplicates(self):
        """Test resolution with many duplicate entities."""
        entities = [ExtractedEntity(text="Apple", entity_type="company") for _ in range(1000)]

        resolver = ExactMatchResolver()
        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].mention_count == 1000

    def test_single_character_entity(self):
        """Test single character entities."""
        entity = ExtractedEntity(
            text="X",
            entity_type="unknown",
        )

        assert entity.text == "X"
        assert len(Span(0, 1)) == 1

    def test_zero_length_span(self):
        """Test zero-length span (edge case)."""
        span = Span(5, 5)
        assert len(span) == 0
        assert not span.overlaps(Span(0, 5))

    def test_confidence_boundaries(self):
        """Test confidence at exact boundaries."""
        entity_low = ExtractedEntity(text="Test", entity_type="test", confidence=0.0)
        entity_high = ExtractedEntity(text="Test", entity_type="test", confidence=1.0)

        assert entity_low.confidence == 0.0
        assert entity_high.confidence == 1.0


class TestTypeEdgeCases:
    """Tests for entity type edge cases."""

    def test_empty_type(self):
        """Test entity with empty type string."""
        entity = ExtractedEntity(
            text="Test",
            entity_type="",
        )

        assert entity.entity_type == ""

    def test_case_sensitive_types(self):
        """Test that entity types are case-sensitive."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="Company"),
            ExtractedEntity(text="Apple", entity_type="company"),
        ]

        resolver = ExactMatchResolver()
        resolved = resolver.resolve(entities)

        # Different types should not merge
        assert len(resolved) == 2
