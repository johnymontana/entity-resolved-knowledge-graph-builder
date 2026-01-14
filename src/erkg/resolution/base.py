"""Base classes and interfaces for entity resolution."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from erkg.extraction.models import ExtractedEntity


@dataclass
class ResolvedEntity:
    """An entity after resolution, potentially merging multiple mentions.

    Attributes:
        canonical_name: The standardized/primary name for this entity.
        entity_type: The type/category of the entity.
        aliases: Set of all name variants that resolved to this entity.
        mention_count: Total number of mentions merged into this entity.
        confidence: Average confidence across all merged mentions.
        source_entities: Original extracted entities that were merged.
        metadata: Additional metadata about the resolved entity.
    """

    canonical_name: str
    entity_type: str
    aliases: Set[str]
    mention_count: int
    confidence: float
    source_entities: List[ExtractedEntity]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.canonical_name, self.entity_type))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ResolvedEntity):
            return False
        return self.canonical_name == other.canonical_name and self.entity_type == other.entity_type

    @property
    def normalized_name(self) -> str:
        """Get normalized version of canonical name."""
        return " ".join(self.canonical_name.lower().strip().split())


@dataclass
class ResolutionMatch:
    """Represents a match between two entities during resolution.

    Attributes:
        entity1: First entity in the match.
        entity2: Second entity in the match.
        similarity_score: Similarity score between 0 and 1.
        match_type: Type of matching used (e.g., "exact", "fuzzy", "semantic").
    """

    entity1: ExtractedEntity
    entity2: ExtractedEntity
    similarity_score: float
    match_type: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.similarity_score <= 1.0:
            raise ValueError("similarity_score must be between 0.0 and 1.0")


class EntityResolver(ABC):
    """Abstract base class for entity resolution strategies.

    Entity resolvers identify and merge duplicate or similar entities
    extracted from text. Different strategies can be used depending
    on the use case (exact matching, fuzzy matching, semantic similarity).

    Example:
        >>> resolver = ExactMatchResolver()
        >>> resolved = resolver.resolve(extracted_entities)
    """

    @abstractmethod
    def find_matches(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolutionMatch]:
        """Find matching entity pairs that should be merged.

        Args:
            entities: List of extracted entities to analyze.

        Returns:
            List of ResolutionMatch objects indicating which entities match.
        """
        pass

    @abstractmethod
    def resolve(
        self,
        entities: List[ExtractedEntity],
    ) -> List[ResolvedEntity]:
        """Resolve entities by merging duplicates.

        Args:
            entities: List of extracted entities to resolve.

        Returns:
            List of ResolvedEntity objects after merging duplicates.
        """
        pass

    def _select_canonical_name(self, entities: List[ExtractedEntity]) -> str:
        """Select the best canonical name from a group of matching entities.

        Strategy: Prefer the most frequently occurring form. If tied,
        prefer longer names (usually more specific/complete).

        Args:
            entities: List of entities to select canonical name from.

        Returns:
            The selected canonical name string.
        """
        if not entities:
            return ""

        name_counts: Dict[str, int] = {}
        for entity in entities:
            name_counts[entity.text] = name_counts.get(entity.text, 0) + 1

        # Sort by count (descending) then by length (descending) then alphabetically
        return max(
            name_counts.keys(),
            key=lambda x: (name_counts[x], len(x), x),
        )

    def _calculate_average_confidence(self, entities: List[ExtractedEntity]) -> float:
        """Calculate the average confidence across entities."""
        if not entities:
            return 0.0
        return sum(e.confidence for e in entities) / len(entities)

    def _collect_aliases(self, entities: List[ExtractedEntity]) -> Set[str]:
        """Collect all unique text variants from entities."""
        return {e.text for e in entities}
