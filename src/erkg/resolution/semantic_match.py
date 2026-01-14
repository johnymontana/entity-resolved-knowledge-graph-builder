"""Semantic embedding-based entity resolver."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from erkg.extraction.models import ExtractedEntity
from erkg.resolution.base import EntityResolver, ResolutionMatch, ResolvedEntity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore

try:
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    cosine_similarity = None  # type: ignore


class SemanticMatchResolver(EntityResolver):
    """Resolves entities using semantic embedding similarity.

    Uses sentence transformers to create embeddings and cosine
    similarity to find semantically similar entities.

    Attributes:
        threshold: Minimum cosine similarity (0-1) for matching.
        model_name: Name of sentence-transformers model to use.

    Example:
        >>> resolver = SemanticMatchResolver(threshold=0.8)
        >>> entities = [
        ...     ExtractedEntity(text="NYC", entity_type="location"),
        ...     ExtractedEntity(text="New York City", entity_type="location"),
        ... ]
        >>> resolved = resolver.resolve(entities)
        >>> # May merge if embeddings are similar enough
    """

    def __init__(
        self,
        threshold: float = 0.8,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """Initialize the resolver.

        Args:
            threshold: Minimum cosine similarity (0-1) for matching.
            model_name: Sentence transformer model name.
        """
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required for semantic matching. "
                "Install it with: pip install sentence-transformers"
            )
        if cosine_similarity is None:
            raise ImportError(
                "scikit-learn is required for semantic matching. "
                "Install it with: pip install scikit-learn"
            )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        self.threshold = threshold
        self.model_name = model_name
        self._model: Optional[Any] = None
        self._embedding_cache: Dict[str, np.ndarray] = {}

    @property
    def model(self) -> Any:
        """Lazy-load the sentence transformer model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text, using cache for efficiency."""
        if text not in self._embedding_cache:
            self._embedding_cache[text] = self.model.encode(text)
        return self._embedding_cache[text]

    def _get_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for multiple texts efficiently."""
        # Check which texts need encoding
        uncached = [t for t in texts if t not in self._embedding_cache]

        if uncached:
            embeddings = self.model.encode(uncached)
            for text, emb in zip(uncached, embeddings):
                self._embedding_cache[text] = emb

        # Return embeddings in order
        return np.array([self._embedding_cache[t] for t in texts])

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._embedding_cache.clear()

    def find_matches(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolutionMatch]:
        """Find semantically similar entity pairs.

        Args:
            entities: List of extracted entities.

        Returns:
            List of ResolutionMatch objects for matching pairs.
        """
        matches: List[ResolutionMatch] = []

        # Group by entity type
        by_type: Dict[str, List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            by_type[entity.entity_type].append(entity)

        for entity_type, type_entities in by_type.items():
            if len(type_entities) < 2:
                continue

            # Get embeddings for all entities of this type
            texts = [e.text for e in type_entities]
            embeddings = self._get_embeddings_batch(texts)

            # Compute pairwise similarity matrix
            sim_matrix = cosine_similarity(embeddings)

            # Find pairs above threshold
            for i in range(len(type_entities)):
                for j in range(i + 1, len(type_entities)):
                    if sim_matrix[i, j] >= self.threshold:
                        # Clamp similarity to [0, 1] to handle floating-point precision
                        similarity = max(0.0, min(1.0, float(sim_matrix[i, j])))
                        matches.append(
                            ResolutionMatch(
                                entity1=type_entities[i],
                                entity2=type_entities[j],
                                similarity_score=similarity,
                                match_type="semantic",
                            )
                        )

        return matches

    def resolve(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolvedEntity]:
        """Resolve entities by merging semantically similar ones.

        Args:
            entities: List of extracted entities.

        Returns:
            List of resolved entities after merging.
        """
        if not entities:
            return []

        # Union-Find for clustering
        parent: Dict[int, int] = {id(e): id(e) for e in entities}

        def find(x: int) -> int:
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # Find and union matches
        matches = self.find_matches(entities)
        for match in matches:
            union(id(match.entity1), id(match.entity2))

        # Group by cluster
        clusters: Dict[int, List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            clusters[find(id(entity))].append(entity)

        # Create resolved entities
        resolved: List[ResolvedEntity] = []
        for cluster_entities in clusters.values():
            entity_type = cluster_entities[0].entity_type
            canonical = self._select_canonical_name(cluster_entities)
            aliases = self._collect_aliases(cluster_entities)
            avg_confidence = self._calculate_average_confidence(cluster_entities)

            resolved.append(
                ResolvedEntity(
                    canonical_name=canonical,
                    entity_type=entity_type,
                    aliases=aliases,
                    mention_count=len(cluster_entities),
                    confidence=avg_confidence,
                    source_entities=cluster_entities,
                )
            )

        return resolved

    def get_similarity(self, text1: str, text2: str) -> float:
        """Get the semantic similarity between two texts.

        Args:
            text1: First text.
            text2: Second text.

        Returns:
            Cosine similarity between embeddings (0-1).
        """
        emb1 = self._get_embedding(text1).reshape(1, -1)
        emb2 = self._get_embedding(text2).reshape(1, -1)
        return float(cosine_similarity(emb1, emb2)[0, 0])
