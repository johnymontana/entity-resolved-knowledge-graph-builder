"""GLiNER2 wrapper for entity and relation extraction."""

import logging
from typing import Any, Dict, List, Optional, Union

from erkg.config import GLiNER2Config
from erkg.extraction.models import (
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
    Span,
)

logger = logging.getLogger(__name__)


class EntityRelationExtractor:
    """Wrapper around GLiNER2 for entity and relation extraction.

    This class provides a unified interface for extracting entities and
    relations from text using GLiNER2 models.

    Example:
        >>> config = GLiNER2Config()
        >>> extractor = EntityRelationExtractor(config)
        >>> entities = extractor.extract_entities(
        ...     "Apple CEO Tim Cook announced iPhone 15.",
        ...     ["company", "person", "product"]
        ... )
    """

    def __init__(self, config: Optional[GLiNER2Config] = None):
        """Initialize the extractor.

        Args:
            config: GLiNER2 configuration. If None, uses defaults.
        """
        self.config = config or GLiNER2Config()
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Lazy-load the GLiNER2 model."""
        if self._model is None:
            try:
                from gliner2 import GLiNER2
            except ImportError as e:
                raise ImportError(
                    "gliner2 is required for entity extraction. "
                    "Install it with: pip install gliner2"
                ) from e

            if self.config.use_api:
                logger.info("Loading GLiNER2 from API")
                self._model = GLiNER2.from_api()
            else:
                logger.info(f"Loading GLiNER2 model: {self.config.model_name}")
                self._model = GLiNER2.from_pretrained(self.config.model_name)

        return self._model

    def extract_entities(
        self,
        text: str,
        entity_types: Union[List[str], Dict[str, str]],
    ) -> List[ExtractedEntity]:
        """Extract entities from text.

        Args:
            text: Input text to process.
            entity_types: Either a list of entity type names or a dict
                mapping type names to descriptions for better accuracy.

        Returns:
            List of ExtractedEntity objects.

        Example:
            >>> # With simple list
            >>> entities = extractor.extract_entities(text, ["person", "company"])
            >>>
            >>> # With descriptions for better accuracy
            >>> entities = extractor.extract_entities(text, {
            ...     "person": "Names of people, executives, celebrities",
            ...     "company": "Business organizations and corporations"
            ... })
        """
        if not text or not text.strip():
            return []

        result = self.model.extract_entities(
            text,
            entity_types,
            include_confidence=self.config.include_confidence,
            include_spans=self.config.include_spans,
        )

        entities = []
        entities_dict = result.get("entities", {})

        for entity_type, items in entities_dict.items():
            for item in items:
                entity = self._parse_entity(item, entity_type, text)
                if entity and entity.confidence >= self.config.confidence_threshold:
                    entities.append(entity)

        return entities

    def _parse_entity(
        self,
        item: Union[str, Dict[str, Any]],
        entity_type: str,
        source_text: str,
    ) -> Optional[ExtractedEntity]:
        """Parse a single entity from GLiNER2 output."""
        if isinstance(item, str):
            return ExtractedEntity(
                text=item,
                entity_type=entity_type,
                confidence=1.0,
                source_text=source_text,
            )
        elif isinstance(item, dict):
            span = None
            if "start" in item and "end" in item:
                span = Span(start=item["start"], end=item["end"])

            return ExtractedEntity(
                text=item.get("text", ""),
                entity_type=entity_type,
                confidence=item.get("confidence", 1.0),
                span=span,
                source_text=source_text,
            )
        return None

    def extract_relations(
        self,
        text: str,
        relation_types: Union[List[str], Dict[str, str]],
    ) -> List[ExtractedRelation]:
        """Extract relations from text.

        Args:
            text: Input text to process.
            relation_types: Either a list of relation type names or a dict
                mapping type names to descriptions.

        Returns:
            List of ExtractedRelation objects.

        Example:
            >>> relations = extractor.extract_relations(text, {
            ...     "works_for": "Employment relationship",
            ...     "located_in": "Geographic containment"
            ... })
        """
        if not text or not text.strip():
            return []

        result = self.model.extract_relations(
            text,
            relation_types,
            include_confidence=self.config.include_confidence,
            include_spans=self.config.include_spans,
        )

        relations = []
        relations_dict = result.get("relations", result.get("relation_extraction", {}))

        for rel_type, tuples in relations_dict.items():
            for item in tuples:
                relation = self._parse_relation(item, rel_type, text)
                if relation and relation.confidence >= self.config.confidence_threshold:
                    relations.append(relation)

        return relations

    def _parse_relation(
        self,
        item: Union[tuple, Dict[str, Any]],
        relation_type: str,
        source_text: str,
    ) -> Optional[ExtractedRelation]:
        """Parse a single relation from GLiNER2 output."""
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            head_text, tail_text = item[0], item[1]
            head = ExtractedEntity(
                text=head_text,
                entity_type="unknown",
                source_text=source_text,
            )
            tail = ExtractedEntity(
                text=tail_text,
                entity_type="unknown",
                source_text=source_text,
            )
            return ExtractedRelation(
                head_entity=head,
                tail_entity=tail,
                relation_type=relation_type,
                confidence=1.0,
            )
        elif isinstance(item, dict):
            head_data = item.get("head", {})
            tail_data = item.get("tail", {})

            head = ExtractedEntity(
                text=head_data.get("text", ""),
                entity_type=head_data.get("type", "unknown"),
                confidence=head_data.get("confidence", 1.0),
                source_text=source_text,
            )
            tail = ExtractedEntity(
                text=tail_data.get("text", ""),
                entity_type=tail_data.get("type", "unknown"),
                confidence=tail_data.get("confidence", 1.0),
                source_text=source_text,
            )

            confidence = min(head.confidence, tail.confidence)
            if "confidence" in item:
                confidence = item["confidence"]

            return ExtractedRelation(
                head_entity=head,
                tail_entity=tail,
                relation_type=relation_type,
                confidence=confidence,
            )
        return None

    def extract(
        self,
        text: str,
        entity_types: Union[List[str], Dict[str, str]],
        relation_types: Union[List[str], Dict[str, str]],
    ) -> ExtractionResult:
        """Extract both entities and relations from text.

        Args:
            text: Input text to process.
            entity_types: Entity types to extract.
            relation_types: Relation types to extract.

        Returns:
            ExtractionResult containing entities and relations.
        """
        entities = self.extract_entities(text, entity_types)
        relations = self.extract_relations(text, relation_types)

        return ExtractionResult(
            source_text=text,
            entities=entities,
            relations=relations,
        )

    def batch_extract_entities(
        self,
        texts: List[str],
        entity_types: Union[List[str], Dict[str, str]],
    ) -> List[List[ExtractedEntity]]:
        """Extract entities from multiple texts.

        Args:
            texts: List of input texts.
            entity_types: Entity types to extract.

        Returns:
            List of entity lists, one per input text.
        """
        results = []
        for text in texts:
            results.append(self.extract_entities(text, entity_types))
        return results

    def batch_extract(
        self,
        texts: List[str],
        entity_types: Union[List[str], Dict[str, str]],
        relation_types: Union[List[str], Dict[str, str]],
    ) -> List[ExtractionResult]:
        """Extract entities and relations from multiple texts.

        Args:
            texts: List of input texts.
            entity_types: Entity types to extract.
            relation_types: Relation types to extract.

        Returns:
            List of ExtractionResult objects, one per input text.
        """
        results = []
        for text in texts:
            results.append(self.extract(text, entity_types, relation_types))
        return results
