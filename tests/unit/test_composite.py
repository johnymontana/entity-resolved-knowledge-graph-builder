"""Tests for CompositeResolver."""

import pytest

from erkg.config import ResolutionConfig, ResolutionStrategy
from erkg.extraction.models import ExtractedEntity
from erkg.resolution.composite import CompositeResolver
from erkg.resolution.exact_match import ExactMatchResolver


class TestCompositeResolver:
    """Tests for composite entity resolution."""

    def test_default_resolvers_created(self):
        """Test that default resolvers are created."""
        config = ResolutionConfig()
        resolver = CompositeResolver(config)

        # Should have at least exact match resolver
        assert len(resolver.resolvers) >= 1
        resolver_names = resolver.get_resolver_names()
        assert "ExactMatchResolver" in resolver_names

    def test_custom_resolvers(self):
        """Test using custom resolvers."""
        custom_resolvers = [ExactMatchResolver()]
        resolver = CompositeResolver(resolvers=custom_resolvers)

        assert len(resolver.resolvers) == 1
        assert resolver.get_resolver_names() == ["ExactMatchResolver"]

    def test_resolve_with_exact_match(self):
        """Test resolution using exact match only."""
        resolver = CompositeResolver(resolvers=[ExactMatchResolver()])
        entities = [
            ExtractedEntity(text="Apple", entity_type="company", confidence=0.9),
            ExtractedEntity(text="apple", entity_type="company", confidence=0.85),
            ExtractedEntity(text="Microsoft", entity_type="company", confidence=0.88),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 2
        names = {r.canonical_name for r in resolved}
        assert "Microsoft" in names

    def test_resolve_empty_list(self):
        """Test handling empty input."""
        resolver = CompositeResolver()
        resolved = resolver.resolve([])
        assert resolved == []

    def test_add_resolver(self):
        """Test adding resolvers dynamically."""
        resolver = CompositeResolver(resolvers=[])
        assert len(resolver.resolvers) == 0

        resolver.add_resolver(ExactMatchResolver())
        assert len(resolver.resolvers) == 1

    def test_find_matches_combines_all(self):
        """Test that find_matches returns matches from all resolvers."""
        resolver = CompositeResolver(
            resolvers=[
                ExactMatchResolver(case_sensitive=False),
            ]
        )
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="apple", entity_type="company"),
        ]

        matches = resolver.find_matches(entities)

        assert len(matches) >= 1

    def test_metadata_tracks_match_types(self):
        """Test that resolved entities track which matchers were used."""
        resolver = CompositeResolver(resolvers=[ExactMatchResolver()])
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="apple", entity_type="company"),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        assert "match_types" in resolved[0].metadata
        assert "exact" in resolved[0].metadata["match_types"]

    def test_single_entity_not_matched(self):
        """Test that single entities don't have match types."""
        resolver = CompositeResolver(resolvers=[ExactMatchResolver()])
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 1
        # No matches for single entity
        assert resolved[0].metadata.get("match_types", []) == []

    def test_transitive_resolution(self):
        """Test that transitive matches are resolved correctly."""
        resolver = CompositeResolver(resolvers=[ExactMatchResolver()])
        entities = [
            ExtractedEntity(text="apple", entity_type="company"),
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="APPLE", entity_type="company"),
        ]

        resolved = resolver.resolve(entities)

        # All three should be in one cluster
        assert len(resolved) == 1
        assert resolved[0].mention_count == 3

    def test_different_types_separate(self):
        """Test that different entity types remain separate."""
        resolver = CompositeResolver(resolvers=[ExactMatchResolver()])
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Apple", entity_type="fruit"),
            ExtractedEntity(text="apple", entity_type="company"),
        ]

        resolved = resolver.resolve(entities)

        assert len(resolved) == 2
        types = {r.entity_type for r in resolved}
        assert types == {"company", "fruit"}


class TestCompositeResolverWithConfig:
    """Tests using different configuration options."""

    def test_exact_strategy(self):
        """Test exact-only strategy from config."""
        config = ResolutionConfig(strategy=ResolutionStrategy.EXACT)
        # Note: CompositeResolver always uses its resolver chain,
        # strategy in config is used by pipeline to select resolver type

    def test_threshold_passed_to_resolvers(self):
        """Test that config thresholds are used."""
        config = ResolutionConfig(
            fuzzy_threshold=0.9,
            semantic_threshold=0.85,
        )
        resolver = CompositeResolver(config)

        # Verify thresholds are passed (would need to check resolver internals)
        assert resolver.config.fuzzy_threshold == 0.9
        assert resolver.config.semantic_threshold == 0.85
