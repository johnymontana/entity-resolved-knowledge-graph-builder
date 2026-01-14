"""Fuzzy string matching entity resolver using RapidFuzz."""

from collections import defaultdict
from typing import Callable, Dict, List, Set, Tuple

from erkg.extraction.models import ExtractedEntity
from erkg.resolution.base import EntityResolver, ResolutionMatch, ResolvedEntity

try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None  # type: ignore


class FuzzyMatchResolver(EntityResolver):
    """Resolves entities using fuzzy string matching.

    Uses RapidFuzz library for efficient fuzzy string comparison.
    Entities with similarity above the threshold are merged.

    Attributes:
        threshold: Minimum similarity score (0-1) to consider a match.
        scorer: RapidFuzz scoring function to use.

    Example:
        >>> resolver = FuzzyMatchResolver(threshold=0.85)
        >>> entities = [
        ...     ExtractedEntity(text="Tim Cook", entity_type="person"),
        ...     ExtractedEntity(text="Timothy Cook", entity_type="person"),
        ... ]
        >>> resolved = resolver.resolve(entities)
        >>> len(resolved)  # Merged due to high similarity
        1
    """

    def __init__(
        self,
        threshold: float = 0.85,
        scorer: Callable[[str, str], float] | None = None,
    ):
        """Initialize the resolver.

        Args:
            threshold: Minimum similarity (0-1) for matching.
            scorer: RapidFuzz scorer function. Defaults to fuzz.WRatio.
        """
        if fuzz is None:
            raise ImportError(
                "rapidfuzz is required for fuzzy matching. Install it with: pip install rapidfuzz"
            )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        self.threshold = threshold
        self.scorer = scorer or fuzz.WRatio

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two strings."""
        # RapidFuzz returns 0-100, normalize to 0-1
        score = self.scorer(text1.lower(), text2.lower())
        return score / 100.0

    def find_matches(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolutionMatch]:
        """Find fuzzy matches between entities.

        Args:
            entities: List of extracted entities.

        Returns:
            List of ResolutionMatch objects for matching pairs.
        """
        matches: List[ResolutionMatch] = []
        seen_pairs: Set[Tuple[int, int]] = set()

        # Group by entity type first (only compare within same type)
        by_type: Dict[str, List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            by_type[entity.entity_type].append(entity)

        # Find matches within each type group
        for type_entities in by_type.values():
            for i, e1 in enumerate(type_entities):
                for e2 in type_entities[i + 1 :]:
                    pair_key = tuple(sorted([id(e1), id(e2)]))
                    if pair_key in seen_pairs:
                        continue

                    score = self._calculate_similarity(e1.text, e2.text)

                    if score >= self.threshold:
                        matches.append(
                            ResolutionMatch(
                                entity1=e1,
                                entity2=e2,
                                similarity_score=score,
                                match_type="fuzzy",
                            )
                        )
                        seen_pairs.add(pair_key)

        return matches

    def resolve(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolvedEntity]:
        """Resolve entities by merging fuzzy matches.

        Uses Union-Find algorithm for efficient clustering of matches.

        Args:
            entities: List of extracted entities.

        Returns:
            List of resolved entities after merging.
        """
        if not entities:
            return []

        # Union-Find data structure for clustering
        parent: Dict[int, int] = {id(e): id(e) for e in entities}
        entity_map: Dict[int, ExtractedEntity] = {id(e): e for e in entities}

        def find(x: int) -> int:
            if parent[x] != x:
                parent[x] = find(parent[x])  # Path compression
            return parent[x]

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # Find and union matches
        matches = self.find_matches(entities)
        for match in matches:
            union(id(match.entity1), id(match.entity2))

        # Group by cluster root
        clusters: Dict[int, List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            root = find(id(entity))
            clusters[root].append(entity)

        # Create resolved entities from clusters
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
