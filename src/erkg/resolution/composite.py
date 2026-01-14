"""Composite resolver that chains multiple resolution strategies."""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from erkg.config import ResolutionConfig
from erkg.extraction.models import ExtractedEntity
from erkg.resolution.base import EntityResolver, ResolutionMatch, ResolvedEntity
from erkg.resolution.exact_match import ExactMatchResolver
from erkg.resolution.fuzzy_match import FuzzyMatchResolver
from erkg.resolution.semantic_match import SemanticMatchResolver


class CompositeResolver(EntityResolver):
    """Chains multiple resolution strategies for comprehensive matching.

    Combines exact, fuzzy, and semantic matching to catch different
    types of entity duplicates. Earlier resolvers in the chain
    have priority (exact > fuzzy > semantic).

    Attributes:
        config: Resolution configuration.
        resolvers: List of resolvers to chain.

    Example:
        >>> config = ResolutionConfig(
        ...     fuzzy_threshold=0.85,
        ...     semantic_threshold=0.8,
        ... )
        >>> resolver = CompositeResolver(config)
        >>> resolved = resolver.resolve(entities)
    """

    def __init__(
        self,
        config: Optional[ResolutionConfig] = None,
        resolvers: Optional[List[EntityResolver]] = None,
    ):
        """Initialize the composite resolver.

        Args:
            config: Resolution configuration. Used to create default resolvers.
            resolvers: Custom list of resolvers to chain. If provided,
                config is only used for fallback values.
        """
        self.config = config or ResolutionConfig()

        if resolvers is not None:
            self.resolvers = resolvers
        else:
            # Default chain: exact -> fuzzy -> semantic
            self.resolvers = self._create_default_resolvers()

    def _create_default_resolvers(self) -> List[EntityResolver]:
        """Create the default resolver chain."""
        resolvers: List[EntityResolver] = [
            ExactMatchResolver(case_sensitive=False),
        ]

        # Add fuzzy resolver if available
        try:
            resolvers.append(FuzzyMatchResolver(threshold=self.config.fuzzy_threshold))
        except ImportError:
            pass  # RapidFuzz not available

        # Add semantic resolver if available
        try:
            resolvers.append(
                SemanticMatchResolver(
                    threshold=self.config.semantic_threshold,
                    model_name=self.config.embedding_model,
                )
            )
        except ImportError:
            pass  # sentence-transformers not available

        return resolvers

    def find_matches(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolutionMatch]:
        """Find matches using all resolvers in the chain.

        Args:
            entities: List of extracted entities.

        Returns:
            Combined list of matches from all resolvers.
        """
        all_matches: List[ResolutionMatch] = []
        seen_pairs: Set[Tuple[int, int]] = set()

        for resolver in self.resolvers:
            matches = resolver.find_matches(entities)
            for match in matches:
                pair_key = tuple(sorted([id(match.entity1), id(match.entity2)]))
                if pair_key not in seen_pairs:
                    all_matches.append(match)
                    seen_pairs.add(pair_key)

        return all_matches

    def resolve(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolvedEntity]:
        """Resolve entities using all resolvers in sequence.

        Each resolver refines the results of the previous one.
        This cascading approach ensures that exact matches are
        handled first, then fuzzy matches, then semantic matches.

        Args:
            entities: List of extracted entities.

        Returns:
            List of resolved entities after all resolution stages.
        """
        if not entities:
            return []

        # Use Union-Find to cluster all matches across resolvers
        parent: Dict[int, int] = {id(e): id(e) for e in entities}
        entity_map: Dict[int, ExtractedEntity] = {id(e): e for e in entities}

        def find(x: int) -> int:
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # Gather all matches from all resolvers
        all_matches = self.find_matches(entities)

        # Union matched entities
        for match in all_matches:
            union(id(match.entity1), id(match.entity2))

        # Group by cluster root
        clusters: Dict[int, List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            root = find(id(entity))
            clusters[root].append(entity)

        # Create resolved entities
        resolved: List[ResolvedEntity] = []
        for cluster_entities in clusters.values():
            entity_type = cluster_entities[0].entity_type
            canonical = self._select_canonical_name(cluster_entities)
            aliases = self._collect_aliases(cluster_entities)
            avg_confidence = self._calculate_average_confidence(cluster_entities)

            # Track which match types contributed to this cluster
            match_types_used: Set[str] = set()
            cluster_ids = {id(e) for e in cluster_entities}
            for match in all_matches:
                if id(match.entity1) in cluster_ids or id(match.entity2) in cluster_ids:
                    match_types_used.add(match.match_type)

            resolved.append(
                ResolvedEntity(
                    canonical_name=canonical,
                    entity_type=entity_type,
                    aliases=aliases,
                    mention_count=len(cluster_entities),
                    confidence=avg_confidence,
                    source_entities=cluster_entities,
                    metadata={"match_types": list(match_types_used)},
                )
            )

        return resolved

    def add_resolver(self, resolver: EntityResolver) -> None:
        """Add a resolver to the chain.

        Args:
            resolver: Resolver to add.
        """
        self.resolvers.append(resolver)

    def get_resolver_names(self) -> List[str]:
        """Get names of resolvers in the chain."""
        return [type(r).__name__ for r in self.resolvers]
