"""Tests for extraction data models."""

import pytest

from erkg.extraction.models import (
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
    Span,
)


class TestSpan:
    """Tests for Span class."""

    def test_span_creation(self):
        """Test basic span creation."""
        span = Span(start=0, end=10)
        assert span.start == 0
        assert span.end == 10

    def test_span_length(self):
        """Test span length calculation."""
        span = Span(start=5, end=15)
        assert len(span) == 10

    def test_span_invalid_negative_start(self):
        """Test that negative start raises error."""
        with pytest.raises(ValueError, match="start must be non-negative"):
            Span(start=-1, end=10)

    def test_span_invalid_end_before_start(self):
        """Test that end < start raises error."""
        with pytest.raises(ValueError, match="end must be >= start"):
            Span(start=10, end=5)

    def test_span_overlaps_true(self):
        """Test overlapping spans."""
        span1 = Span(0, 10)
        span2 = Span(5, 15)
        assert span1.overlaps(span2)
        assert span2.overlaps(span1)

    def test_span_overlaps_false(self):
        """Test non-overlapping spans."""
        span1 = Span(0, 10)
        span2 = Span(10, 20)
        assert not span1.overlaps(span2)

    def test_span_overlaps_contained(self):
        """Test contained span is overlapping."""
        span1 = Span(0, 20)
        span2 = Span(5, 15)
        assert span1.overlaps(span2)

    def test_span_contains(self):
        """Test span contains another."""
        span1 = Span(0, 20)
        span2 = Span(5, 15)
        assert span1.contains(span2)
        assert not span2.contains(span1)


class TestExtractedEntity:
    """Tests for ExtractedEntity class."""

    def test_entity_creation(self):
        """Test basic entity creation."""
        entity = ExtractedEntity(
            text="Apple",
            entity_type="company",
            confidence=0.95,
        )
        assert entity.text == "Apple"
        assert entity.entity_type == "company"
        assert entity.confidence == 0.95
        assert entity.span is None

    def test_entity_with_span(self):
        """Test entity with span."""
        entity = ExtractedEntity(
            text="Apple",
            entity_type="company",
            span=Span(0, 5),
        )
        assert entity.span.start == 0
        assert entity.span.end == 5

    def test_entity_normalized_text(self):
        """Test text normalization."""
        entity = ExtractedEntity(text="  Apple  Inc  ", entity_type="company")
        assert entity.normalized_text == "apple inc"

    def test_entity_invalid_confidence(self):
        """Test invalid confidence raises error."""
        with pytest.raises(ValueError, match="confidence must be between"):
            ExtractedEntity(text="Test", entity_type="test", confidence=1.5)

    def test_entity_equality(self):
        """Test entity equality."""
        e1 = ExtractedEntity(text="Apple", entity_type="company", span=Span(0, 5))
        e2 = ExtractedEntity(text="Apple", entity_type="company", span=Span(0, 5))
        e3 = ExtractedEntity(text="Apple", entity_type="company", span=Span(10, 15))

        assert e1 == e2
        assert e1 != e3

    def test_entity_hash(self):
        """Test entity hashing for use in sets."""
        e1 = ExtractedEntity(text="Apple", entity_type="company")
        e2 = ExtractedEntity(text="Apple", entity_type="company")

        entity_set = {e1, e2}
        assert len(entity_set) == 1


class TestExtractedRelation:
    """Tests for ExtractedRelation class."""

    def test_relation_creation(self):
        """Test basic relation creation."""
        head = ExtractedEntity(text="Tim Cook", entity_type="person")
        tail = ExtractedEntity(text="Apple", entity_type="company")

        relation = ExtractedRelation(
            head_entity=head,
            tail_entity=tail,
            relation_type="works_for",
            confidence=0.9,
        )

        assert relation.head_entity.text == "Tim Cook"
        assert relation.tail_entity.text == "Apple"
        assert relation.relation_type == "works_for"

    def test_relation_as_triple(self):
        """Test relation as triple representation."""
        head = ExtractedEntity(text="Tim Cook", entity_type="person")
        tail = ExtractedEntity(text="Apple", entity_type="company")

        relation = ExtractedRelation(
            head_entity=head,
            tail_entity=tail,
            relation_type="works_for",
        )

        assert relation.as_triple == ("Tim Cook", "works_for", "Apple")


class TestExtractionResult:
    """Tests for ExtractionResult class."""

    def test_result_creation(self):
        """Test basic result creation."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]

        result = ExtractionResult(
            source_text="Apple CEO Tim Cook",
            entities=entities,
            relations=[],
        )

        assert result.entity_count == 2
        assert result.relation_count == 0

    def test_result_entities_by_type(self):
        """Test grouping entities by type."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Microsoft", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]

        result = ExtractionResult(
            source_text="test",
            entities=entities,
            relations=[],
        )

        by_type = result.entities_by_type()
        assert len(by_type["company"]) == 2
        assert len(by_type["person"]) == 1

    def test_result_get_entities_of_type(self):
        """Test filtering entities by type."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]

        result = ExtractionResult(
            source_text="test",
            entities=entities,
            relations=[],
        )

        companies = result.get_entities_of_type("company")
        assert len(companies) == 1
        assert companies[0].text == "Apple"

    def test_result_get_relations_involving(self):
        """Test getting relations for an entity."""
        head = ExtractedEntity(text="Tim Cook", entity_type="person")
        tail1 = ExtractedEntity(text="Apple", entity_type="company")
        tail2 = ExtractedEntity(text="Cupertino", entity_type="location")

        relations = [
            ExtractedRelation(head, tail1, "works_for"),
            ExtractedRelation(head, tail2, "lives_in"),
        ]

        result = ExtractionResult(
            source_text="test",
            entities=[head, tail1, tail2],
            relations=relations,
        )

        tim_relations = result.get_relations_involving("Tim Cook")
        assert len(tim_relations) == 2
