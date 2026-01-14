"""Exact string matching entity resolver."""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from erkg.extraction.models import ExtractedEntity
from erkg.resolution.base import EntityResolver, ResolutionMatch, ResolvedEntity


class ExactMatchResolver(EntityResolver):
    """Resolves entities by exact normalized string matching.

    This resolver merges entities that have identical text after
    normalization (lowercasing and stripping whitespace).

    Attributes:
        case_sensitive: If True, matching is case-sensitive.

    Example:
        >>> resolver = ExactMatchResolver(case_sensitive=False)
        >>> entities = [
        ...     ExtractedEntity(text="Apple", entity_type="company"),
        ...     ExtractedEntity(text="apple", entity_type="company"),
        ...     ExtractedEntity(text="APPLE", entity_type="company"),
        ... ]
        >>> resolved = resolver.resolve(entities)
        >>> len(resolved)  # All three merge into one
        1
    """

    def __init__(self, case_sensitive: bool = False):
        """Initialize the resolver.

        Args:
            case_sensitive: If True, "Apple" and "apple" are different.
        """
        self.case_sensitive = case_sensitive

    def _normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        normalized = " ".join(text.strip().split())  # Collapse whitespace
        if not self.case_sensitive:
            normalized = normalized.lower()
        return normalized

    def _group_key(self, entity: ExtractedEntity) -> Tuple[str, str]:
        """Get the grouping key for an entity."""
        return (self._normalize(entity.text), entity.entity_type)

    def find_matches(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolutionMatch]:
        """Find exact matches between entities.

        Args:
            entities: List of extracted entities.

        Returns:
            List of ResolutionMatch objects for matching pairs.
        """
        matches: List[ResolutionMatch] = []
        seen_pairs: Set[Tuple[int, int]] = set()

        # Group by normalized name and type
        groups: Dict[Tuple[str, str], List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            key = self._group_key(entity)
            groups[key].append(entity)

        # Create matches for entities in the same group
        for group in groups.values():
            if len(group) < 2:
                continue

            for i, e1 in enumerate(group):
                for e2 in group[i + 1 :]:
                    pair_key = (id(e1), id(e2))
                    reverse_key = (id(e2), id(e1))

                    if pair_key not in seen_pairs and reverse_key not in seen_pairs:
                        matches.append(
                            ResolutionMatch(
                                entity1=e1,
                                entity2=e2,
                                similarity_score=1.0,
                                match_type="exact",
                            )
                        )
                        seen_pairs.add(pair_key)

        return matches

    def resolve(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolvedEntity]:
        """Resolve entities by merging exact matches.

        Args:
            entities: List of extracted entities.

        Returns:
            List of resolved entities after merging.
        """
        if not entities:
            return []

        # Group by normalized name and type
        groups: Dict[Tuple[str, str], List[ExtractedEntity]] = defaultdict(list)
        for entity in entities:
            key = self._group_key(entity)
            groups[key].append(entity)

        # Create resolved entities from groups
        resolved: List[ResolvedEntity] = []
        for (_, entity_type), group in groups.items():
            canonical = self._select_canonical_name(group)
            aliases = self._collect_aliases(group)
            avg_confidence = self._calculate_average_confidence(group)

            resolved.append(
                ResolvedEntity(
                    canonical_name=canonical,
                    entity_type=entity_type,
                    aliases=aliases,
                    mention_count=len(group),
                    confidence=avg_confidence,
                    source_entities=group,
                )
            )

        return resolved
