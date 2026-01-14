"""Integration tests for entity resolution chains."""

import pytest

from erkg.config import ResolutionConfig
from erkg.extraction.models import ExtractedEntity
from erkg.resolution.composite import CompositeResolver
from erkg.resolution.exact_match import ExactMatchResolver

try:
    from erkg.resolution.fuzzy_match import FuzzyMatchResolver

    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False


class TestResolutionChain:
    """Test resolution with multiple strategies chained."""

    def test_exact_then_fuzzy_resolution(self):
        """Test chaining exact and fuzzy resolvers."""
        if not RAPIDFUZZ_AVAILABLE:
            pytest.skip("rapidfuzz not installed")

        entities = [
            # These should match exactly
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="apple", entity_type="company"),
            # These should match fuzzily
            ExtractedEntity(text="Tim Cook", entity_type="person"),
            ExtractedEntity(text="Timothy Cook", entity_type="person"),
            # This should remain separate
            ExtractedEntity(text="Microsoft", entity_type="company"),
        ]

        resolver = CompositeResolver(
            resolvers=[
                ExactMatchResolver(),
                FuzzyMatchResolver(threshold=0.85),
            ]
        )

        resolved = resolver.resolve(entities)

        # Should have 3 clusters: Apple, Tim Cook, Microsoft
        assert len(resolved) == 3

        # Verify Apple merged correctly
        apple = next(r for r in resolved if "apple" in r.aliases or "Apple" in r.aliases)
        assert apple.mention_count == 2

    def test_resolution_across_documents(self):
        """Test resolution of entities from multiple documents."""
        # Document 1 entities
        doc1_entities = [
            ExtractedEntity(text="Apple Inc", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]

        # Document 2 entities
        doc2_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Timothy Cook", entity_type="person"),
            ExtractedEntity(text="Apple Inc.", entity_type="company"),
        ]

        # Combine all entities
        all_entities = doc1_entities + doc2_entities

        resolver = CompositeResolver(config=ResolutionConfig(fuzzy_threshold=0.80))

        resolved = resolver.resolve(all_entities)

        # Should merge Apple variants and Tim Cook variants
        assert len(resolved) <= 3

    def test_no_cross_type_merging(self):
        """Ensure entities of different types are never merged."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Apple", entity_type="fruit"),
            ExtractedEntity(text="apple", entity_type="company"),
            ExtractedEntity(text="apple", entity_type="fruit"),
        ]

        resolver = CompositeResolver()
        resolved = resolver.resolve(entities)

        assert len(resolved) == 2
        types = {r.entity_type for r in resolved}
        assert types == {"company", "fruit"}

    def test_large_entity_set(self):
        """Test resolution with a larger set of entities."""
        # Generate entities
        entities = []
        for i in range(100):
            entities.append(
                ExtractedEntity(
                    text=f"Company_{i % 20}",  # 20 unique companies
                    entity_type="company",
                    confidence=0.9,
                )
            )

        resolver = CompositeResolver(resolvers=[ExactMatchResolver()])

        resolved = resolver.resolve(entities)

        # Should have 20 unique companies
        assert len(resolved) == 20

        # Each should have 5 mentions
        for r in resolved:
            assert r.mention_count == 5

    def test_alias_collection(self):
        """Test that all aliases are collected correctly."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="apple", entity_type="company"),
            ExtractedEntity(text="APPLE", entity_type="company"),
            ExtractedEntity(text="Apple Inc", entity_type="company"),
        ]

        resolver = CompositeResolver()
        resolved = resolver.resolve(entities)

        # Find the Apple cluster
        apple_cluster = next((r for r in resolved if "Apple" in r.aliases), None)

        if apple_cluster:
            # Should have at least the exact matches
            assert "Apple" in apple_cluster.aliases
            assert "apple" in apple_cluster.aliases
            assert "APPLE" in apple_cluster.aliases
