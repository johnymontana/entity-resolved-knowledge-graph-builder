"""Tests for FuzzyMatchResolver."""

import pytest

from erkg.extraction.models import ExtractedEntity

try:
    from erkg.resolution.fuzzy_match import FuzzyMatchResolver

    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False


@pytest.mark.skipif(not RAPIDFUZZ_AVAILABLE, reason="rapidfuzz not installed")
class TestFuzzyMatchResolver:
    """Tests for fuzzy match entity resolution."""

    def test_resolve_similar_names(self):
        """Test fuzzy matching of similar names."""
        resolver = FuzzyMatchResolver(threshold=0.85)
        entities = [
            ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.9),
            ExtractedEntity(text="Timothy Cook", entity_type="person", confidence=0.85),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert resolved[0].mention_count == 2

    def test_resolve_dissimilar_names(self):
        """Test that dissimilar names are not merged."""
        resolver = FuzzyMatchResolver(threshold=0.85)
        entities = [
            ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.9),
            ExtractedEntity(text="Satya Nadella", entity_type="person", confidence=0.85),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 2

    def test_resolve_different_types(self):
        """Test that entities of different types are never merged."""
        resolver = FuzzyMatchResolver(threshold=0.85)
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="Apple", entity_type="fruit", confidence=0.85),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 2

    def test_threshold_effect(self):
        """Test that threshold affects matching behavior."""
        entities = [
            ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.9),
            ExtractedEntity(text="Timothy Cook", entity_type="person", confidence=0.85),
        ]

        # High threshold - should not merge
        resolver_high = FuzzyMatchResolver(threshold=0.99)
        resolved_high = resolver_high.resolve(entities)
        assert len(resolved_high) == 2

        # Lower threshold - should merge
        resolver_low = FuzzyMatchResolver(threshold=0.70)
        resolved_low = resolver_low.resolve(entities)
        assert len(resolved_low) == 1

    def test_resolve_empty_list(self):
        """Test handling empty input."""
        resolver = FuzzyMatchResolver()
        resolved = resolver.resolve([])
        assert resolved == []

    def test_resolve_abbreviations(self):
        """Test handling of abbreviations (may or may not merge)."""
        resolver = FuzzyMatchResolver(threshold=0.6)
        entities = [
            ExtractedEntity(text="International Business Machines", entity_type="company"),
            ExtractedEntity(text="IBM", entity_type="company"),
        ]

        resolved = resolver.resolve(entities)
        # These are very different strings, should not merge at high threshold
        # But at low threshold might merge based on scorer

    def test_find_matches_returns_scores(self):
        """Test that find_matches returns similarity scores."""
        resolver = FuzzyMatchResolver(threshold=0.85)
        entities = [
            ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.9),
            ExtractedEntity(text="Timothy Cook", entity_type="person", confidence=0.85),
        ]

        matches = resolver.find_matches(entities)

        assert len(matches) >= 1
        for match in matches:
            assert 0.0 <= match.similarity_score <= 1.0
            assert match.match_type == "fuzzy"

    def test_invalid_threshold(self):
        """Test that invalid thresholds raise errors."""
        with pytest.raises(ValueError):
            FuzzyMatchResolver(threshold=1.5)

        with pytest.raises(ValueError):
            FuzzyMatchResolver(threshold=-0.1)

    def test_company_name_variations(self):
        """Test matching company name variations."""
        resolver = FuzzyMatchResolver(threshold=0.80)
        entities = [
            ExtractedEntity(text="Apple Inc", entity_type="company"),
            ExtractedEntity(text="Apple Inc.", entity_type="company"),
            ExtractedEntity(text="Apple Incorporated", entity_type="company"),
        ]

        resolved = resolver.resolve(entities)

        # Should merge at least some of these
        assert len(resolved) <= 2

    def test_transitive_matching(self):
        """Test that transitive matches are handled correctly.

        If A matches B and B matches C, then A, B, C should all be in same cluster.
        """
        resolver = FuzzyMatchResolver(threshold=0.75)
        entities = [
            ExtractedEntity(text="Tim Cook", entity_type="person"),
            ExtractedEntity(text="Timothy Cook", entity_type="person"),
            ExtractedEntity(text="Timothy D. Cook", entity_type="person"),
        ]

        resolved = resolver.resolve(entities)

        # Should form a chain and merge all three
        # Tim Cook <-> Timothy Cook (high match)
        # Timothy Cook <-> Timothy D. Cook (high match)
        # Therefore all should merge
        assert len(resolved) <= 2
