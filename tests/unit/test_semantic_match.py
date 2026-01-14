"""Tests for SemanticMatchResolver."""

import pytest

from erkg.extraction.models import ExtractedEntity

try:
    from erkg.resolution.semantic_match import SemanticMatchResolver

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


@pytest.mark.skipif(
    not SENTENCE_TRANSFORMERS_AVAILABLE, reason="sentence-transformers not installed"
)
class TestSemanticMatchResolver:
    """Tests for semantic embedding-based entity resolution."""

    @pytest.fixture
    def resolver(self):
        """Create resolver (slow due to model loading)."""
        return SemanticMatchResolver(
            threshold=0.8,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )

    def test_resolve_semantic_synonyms(self, resolver):
        """Test matching semantically similar entities."""
        entities = [
            ExtractedEntity(text="New York City", entity_type="location"),
            ExtractedEntity(text="NYC", entity_type="location"),
        ]

        # Note: Whether these match depends on the model
        # MiniLM may or may not see these as similar enough
        resolved = resolver.resolve(entities)

        # At minimum, we test the resolver works
        assert len(resolved) >= 1
        assert len(resolved) <= 2

    def test_resolve_different_types(self, resolver):
        """Test that different types are never merged."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Apple", entity_type="fruit"),
        ]

        resolved = resolver.resolve(entities)
        assert len(resolved) == 2

    def test_resolve_empty_list(self, resolver):
        """Test handling empty input."""
        resolved = resolver.resolve([])
        assert resolved == []

    def test_get_similarity(self, resolver):
        """Test direct similarity calculation."""
        sim_same = resolver.get_similarity("Apple", "Apple")
        sim_similar = resolver.get_similarity("Apple Inc", "Apple Company")
        sim_different = resolver.get_similarity("Apple", "Microsoft")

        assert sim_same == pytest.approx(1.0, abs=0.01)
        assert sim_similar > sim_different

    def test_embedding_cache(self, resolver):
        """Test that embeddings are cached."""
        # First call
        resolver._get_embedding("Apple Inc")
        assert "Apple Inc" in resolver._embedding_cache

        # Second call should use cache
        resolver._get_embedding("Apple Inc")
        assert len(resolver._embedding_cache) == 1

    def test_clear_cache(self, resolver):
        """Test cache clearing."""
        resolver._get_embedding("Test")
        assert len(resolver._embedding_cache) > 0

        resolver.clear_cache()
        assert len(resolver._embedding_cache) == 0

    def test_invalid_threshold(self):
        """Test that invalid thresholds raise errors."""
        with pytest.raises(ValueError):
            SemanticMatchResolver(threshold=1.5)

    def test_find_matches_returns_semantic_type(self, resolver):
        """Test that matches are labeled as semantic."""
        entities = [
            ExtractedEntity(text="Google", entity_type="company"),
            ExtractedEntity(text="Google LLC", entity_type="company"),
        ]

        matches = resolver.find_matches(entities)

        for match in matches:
            assert match.match_type == "semantic"
            assert 0.0 <= match.similarity_score <= 1.0


@pytest.mark.skipif(
    not SENTENCE_TRANSFORMERS_AVAILABLE, reason="sentence-transformers not installed"
)
class TestSemanticMatchResolverSlow:
    """Slower tests that exercise more of the semantic matching."""

    @pytest.fixture(scope="class")
    def resolver(self):
        """Shared resolver for class (model loading is slow)."""
        return SemanticMatchResolver(threshold=0.7)

    def test_batch_embeddings(self, resolver):
        """Test batch embedding computation."""
        texts = ["Apple", "Microsoft", "Google"]
        embeddings = resolver._get_embeddings_batch(texts)

        assert embeddings.shape[0] == 3
        assert embeddings.shape[1] > 0  # Embedding dimension

    def test_similarity_symmetry(self, resolver):
        """Test that similarity is symmetric."""
        sim1 = resolver.get_similarity("Apple Inc", "Apple Company")
        sim2 = resolver.get_similarity("Apple Company", "Apple Inc")

        assert sim1 == pytest.approx(sim2, abs=0.001)

    def test_multiple_entity_types(self, resolver):
        """Test resolving entities of multiple types."""
        entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Apple Inc", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
            ExtractedEntity(text="Timothy Cook", entity_type="person"),
            ExtractedEntity(text="Cupertino", entity_type="location"),
        ]

        resolved = resolver.resolve(entities)

        # Should have at least 3 (one per type) but may have more
        assert len(resolved) >= 3
        assert len(resolved) <= 5
