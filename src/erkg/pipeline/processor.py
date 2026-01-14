"""End-to-end pipeline for knowledge graph construction."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from erkg.config import ERKGConfig, ResolutionStrategy
from erkg.extraction.extractor import EntityRelationExtractor
from erkg.extraction.models import ExtractionResult
from erkg.extraction.schemas import SCHEMA_REGISTRY, DomainSchema
from erkg.graph.client import Neo4jClient
from erkg.graph.reader import KnowledgeGraphReader
from erkg.graph.writer import KnowledgeGraphWriter
from erkg.resolution.base import EntityResolver, ResolvedEntity
from erkg.resolution.composite import CompositeResolver
from erkg.resolution.exact_match import ExactMatchResolver
from erkg.resolution.fuzzy_match import FuzzyMatchResolver
from erkg.resolution.semantic_match import SemanticMatchResolver

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result from processing a document through the pipeline.

    Attributes:
        source_text: The original input text.
        extraction_result: Raw extraction results from GLiNER2.
        resolved_entities: Entities after resolution/deduplication.
        entity_name_map: Mapping from original mentions to canonical names.
        graph_stats: Statistics about what was written to the graph.
    """

    source_text: str
    extraction_result: ExtractionResult
    resolved_entities: List[ResolvedEntity]
    entity_name_map: Dict[str, str]
    graph_stats: Dict[str, int] = field(default_factory=dict)

    @property
    def entities_extracted(self) -> int:
        """Number of raw entities extracted."""
        return len(self.extraction_result.entities)

    @property
    def entities_resolved(self) -> int:
        """Number of entities after resolution."""
        return len(self.resolved_entities)

    @property
    def relations_extracted(self) -> int:
        """Number of relations extracted."""
        return len(self.extraction_result.relations)

    @property
    def merge_ratio(self) -> float:
        """Ratio of entities merged (1.0 = no merging, 0.5 = half merged)."""
        if self.entities_extracted == 0:
            return 1.0
        return self.entities_resolved / self.entities_extracted


class KnowledgeGraphPipeline:
    """End-to-end pipeline for building knowledge graphs from text.

    Orchestrates entity extraction, entity resolution, and graph writing.

    Example:
        >>> config = ERKGConfig()
        >>> with KnowledgeGraphPipeline(config) as pipeline:
        ...     pipeline.set_schema("news")
        ...     result = pipeline.process_text(article)
        ...     print(f"Extracted {result.entities_resolved} entities")
    """

    def __init__(
        self,
        config: Optional[ERKGConfig] = None,
        schema: Optional[DomainSchema] = None,
    ):
        """Initialize the pipeline.

        Args:
            config: Pipeline configuration.
            schema: Domain schema for extraction.
        """
        self.config = config or ERKGConfig()
        self.schema = schema

        # Initialize components
        self.extractor = EntityRelationExtractor(self.config.gliner2)
        self.resolver = self._create_resolver()
        self.neo4j_client = Neo4jClient(self.config.neo4j)
        self.graph_writer = KnowledgeGraphWriter(self.neo4j_client)
        self.graph_reader = KnowledgeGraphReader(self.neo4j_client)

        self._initialized = False

    def _create_resolver(self) -> EntityResolver:
        """Create the appropriate resolver based on config."""
        strategy = self.config.resolution.strategy

        if strategy == ResolutionStrategy.EXACT:
            return ExactMatchResolver()
        elif strategy == ResolutionStrategy.FUZZY:
            return FuzzyMatchResolver(threshold=self.config.resolution.fuzzy_threshold)
        elif strategy == ResolutionStrategy.SEMANTIC:
            return SemanticMatchResolver(
                threshold=self.config.resolution.semantic_threshold,
                model_name=self.config.resolution.embedding_model,
            )
        else:  # COMPOSITE
            return CompositeResolver(self.config.resolution)

    def set_schema(self, schema: Union[str, DomainSchema]) -> None:
        """Set the extraction schema.

        Args:
            schema: Either a schema name (e.g., "news") or DomainSchema object.

        Raises:
            KeyError: If schema name is not found.
        """
        if isinstance(schema, str):
            if schema not in SCHEMA_REGISTRY:
                available = ", ".join(SCHEMA_REGISTRY.keys())
                raise KeyError(f"Schema '{schema}' not found. Available: {available}")
            self.schema = SCHEMA_REGISTRY[schema]
        else:
            self.schema = schema

        logger.info(f"Set schema: {self.schema.name}")

    def set_resolver(self, resolver: EntityResolver) -> None:
        """Replace the default resolver with a custom one.

        Args:
            resolver: Custom entity resolver to use.
        """
        self.resolver = resolver
        logger.info(f"Set resolver: {type(resolver).__name__}")

    def initialize_graph(self) -> None:
        """Set up graph schema and indexes.

        Should be called before processing if the graph is new.
        """
        if not self.neo4j_client.verify_connectivity():
            raise ConnectionError("Cannot connect to Neo4j database")

        self.graph_writer.create_indexes()
        self._initialized = True
        logger.info("Graph initialized with indexes")

    def process_text(
        self,
        text: str,
        write_to_graph: bool = True,
    ) -> PipelineResult:
        """Process a single text through the full pipeline.

        Args:
            text: Input text to process.
            write_to_graph: If True, write results to Neo4j.

        Returns:
            PipelineResult with extraction and resolution results.

        Raises:
            ValueError: If no schema is set.
        """
        if self.schema is None:
            raise ValueError(
                "Schema must be set before processing. Use pipeline.set_schema('news') or similar."
            )

        # Step 1: Extract entities and relations
        logger.info("Extracting entities and relations...")
        extraction_result = self.extractor.extract(
            text,
            entity_types=self.schema.entity_types,
            relation_types=self.schema.relation_types,
        )
        logger.info(
            f"Extracted {len(extraction_result.entities)} entities, "
            f"{len(extraction_result.relations)} relations"
        )

        # Step 2: Resolve/deduplicate entities
        logger.info("Resolving entities...")
        resolved_entities = self.resolver.resolve(extraction_result.entities)
        logger.info(
            f"Resolved to {len(resolved_entities)} unique entities "
            f"(merged {len(extraction_result.entities) - len(resolved_entities)})"
        )

        # Build mapping from original mentions to canonical names
        entity_name_map: Dict[str, str] = {}
        for resolved in resolved_entities:
            for alias in resolved.aliases:
                entity_name_map[alias] = resolved.canonical_name

        # Step 3: Write to graph
        graph_stats: Dict[str, int] = {
            "entities_written": 0,
            "relations_written": 0,
        }

        if write_to_graph:
            logger.info("Writing to knowledge graph...")
            self.graph_writer.write_entities(resolved_entities)
            graph_stats["entities_written"] = len(resolved_entities)

            relations_written = self.graph_writer.write_relations(
                extraction_result.relations,
                entity_name_map,
            )
            graph_stats["relations_written"] = relations_written

        return PipelineResult(
            source_text=text,
            extraction_result=extraction_result,
            resolved_entities=resolved_entities,
            entity_name_map=entity_name_map,
            graph_stats=graph_stats,
        )

    def process_batch(
        self,
        texts: List[str],
        write_to_graph: bool = True,
    ) -> List[PipelineResult]:
        """Process multiple texts through the pipeline.

        Args:
            texts: List of input texts.
            write_to_graph: If True, write results to Neo4j.

        Returns:
            List of PipelineResult objects.
        """
        results = []
        for i, text in enumerate(texts):
            logger.info(f"Processing document {i + 1}/{len(texts)}")
            result = self.process_text(text, write_to_graph)
            results.append(result)

        # Log summary
        total_entities = sum(r.entities_extracted for r in results)
        total_resolved = sum(r.entities_resolved for r in results)
        total_relations = sum(r.relations_extracted for r in results)

        logger.info(
            f"Batch complete: {len(texts)} documents, "
            f"{total_entities} entities → {total_resolved} after resolution, "
            f"{total_relations} relations"
        )

        return results

    def process_with_cross_document_resolution(
        self,
        texts: List[str],
        write_to_graph: bool = True,
    ) -> tuple[List[PipelineResult], List[ResolvedEntity]]:
        """Process texts with entity resolution across all documents.

        Unlike process_batch which resolves per-document, this method
        collects all entities and resolves them together.

        Args:
            texts: List of input texts.
            write_to_graph: If True, write results to Neo4j.

        Returns:
            Tuple of (per-document results, globally resolved entities).
        """
        if self.schema is None:
            raise ValueError("Schema must be set before processing")

        # Extract from all documents
        all_entities = []
        all_relations = []
        per_doc_results = []

        for text in texts:
            extraction = self.extractor.extract(
                text,
                entity_types=self.schema.entity_types,
                relation_types=self.schema.relation_types,
            )
            all_entities.extend(extraction.entities)
            all_relations.extend(extraction.relations)

            # Create placeholder result
            per_doc_results.append(
                PipelineResult(
                    source_text=text,
                    extraction_result=extraction,
                    resolved_entities=[],  # Will be updated
                    entity_name_map={},  # Will be updated
                )
            )

        # Global resolution
        logger.info(f"Resolving {len(all_entities)} entities across {len(texts)} documents")
        global_resolved = self.resolver.resolve(all_entities)
        logger.info(f"Resolved to {len(global_resolved)} unique entities")

        # Build global name map
        global_name_map: Dict[str, str] = {}
        for resolved in global_resolved:
            for alias in resolved.aliases:
                global_name_map[alias] = resolved.canonical_name

        # Update per-document results with resolved entities
        for result in per_doc_results:
            doc_resolved = []
            for entity in result.extraction_result.entities:
                canonical = global_name_map.get(entity.text)
                if canonical:
                    # Find the global resolved entity
                    for resolved in global_resolved:
                        if resolved.canonical_name == canonical:
                            if resolved not in doc_resolved:
                                doc_resolved.append(resolved)
                            break

            result.resolved_entities = doc_resolved
            result.entity_name_map = {
                e.text: global_name_map.get(e.text, e.text)
                for e in result.extraction_result.entities
            }

        # Write to graph
        if write_to_graph:
            self.graph_writer.write_entities(global_resolved)
            self.graph_writer.write_relations(all_relations, global_name_map)

        return per_doc_results, global_resolved

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get current graph statistics."""
        return self.graph_reader.get_graph_stats()

    def close(self) -> None:
        """Clean up resources."""
        self.neo4j_client.close()
        logger.info("Pipeline closed")

    def __enter__(self) -> "KnowledgeGraphPipeline":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_val: Any,
        exc_tb: Any,
    ) -> None:
        self.close()
