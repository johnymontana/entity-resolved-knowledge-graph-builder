"""Data models for extracted entities and relations."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Span:
    """Character span indicating entity position in source text."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("start must be non-negative")
        if self.end < self.start:
            raise ValueError("end must be >= start")

    def overlaps(self, other: "Span") -> bool:
        """Check if this span overlaps with another span."""
        return not (self.end <= other.start or other.end <= self.start)

    def contains(self, other: "Span") -> bool:
        """Check if this span fully contains another span."""
        return self.start <= other.start and self.end >= other.end

    def __len__(self) -> int:
        """Return the length of the span."""
        return self.end - self.start


@dataclass
class ExtractedEntity:
    """An entity extracted from text."""

    text: str
    entity_type: str
    confidence: float = 1.0
    span: Optional[Span] = None
    source_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")

    @property
    def normalized_text(self) -> str:
        """Normalize text for comparison (lowercase, stripped, whitespace collapsed)."""
        return " ".join(self.text.lower().strip().split())

    def __hash__(self) -> int:
        return hash((self.text, self.entity_type, self.span.start if self.span else None))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtractedEntity):
            return False
        return (
            self.text == other.text
            and self.entity_type == other.entity_type
            and self.span == other.span
        )


@dataclass
class ExtractedRelation:
    """A relation extracted between two entities."""

    head_entity: ExtractedEntity
    tail_entity: ExtractedEntity
    relation_type: str
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")

    @property
    def as_triple(self) -> tuple[str, str, str]:
        """Return the relation as a (head, relation, tail) triple."""
        return (self.head_entity.text, self.relation_type, self.tail_entity.text)

    def __hash__(self) -> int:
        return hash(
            (
                self.head_entity.text,
                self.relation_type,
                self.tail_entity.text,
            )
        )


@dataclass
class ExtractionResult:
    """Complete extraction result from a text document."""

    source_text: str
    entities: List[ExtractedEntity]
    relations: List[ExtractedRelation]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def entity_count(self) -> int:
        """Total number of extracted entities."""
        return len(self.entities)

    @property
    def relation_count(self) -> int:
        """Total number of extracted relations."""
        return len(self.relations)

    def entities_by_type(self) -> Dict[str, List[ExtractedEntity]]:
        """Group entities by their type."""
        by_type: Dict[str, List[ExtractedEntity]] = {}
        for entity in self.entities:
            if entity.entity_type not in by_type:
                by_type[entity.entity_type] = []
            by_type[entity.entity_type].append(entity)
        return by_type

    def relations_by_type(self) -> Dict[str, List[ExtractedRelation]]:
        """Group relations by their type."""
        by_type: Dict[str, List[ExtractedRelation]] = {}
        for relation in self.relations:
            if relation.relation_type not in by_type:
                by_type[relation.relation_type] = []
            by_type[relation.relation_type].append(relation)
        return by_type

    def get_entities_of_type(self, entity_type: str) -> List[ExtractedEntity]:
        """Get all entities of a specific type."""
        return [e for e in self.entities if e.entity_type == entity_type]

    def get_relations_involving(self, entity_text: str) -> List[ExtractedRelation]:
        """Get all relations involving a specific entity."""
        return [
            r
            for r in self.relations
            if r.head_entity.text == entity_text or r.tail_entity.text == entity_text
        ]
