"""Knowledge graph writer for persisting entities and relations to Neo4j."""

import logging
import re
from typing import Any, Dict, List, Optional

from erkg.extraction.models import ExtractedRelation
from erkg.graph.client import Neo4jClient
from erkg.resolution.base import ResolvedEntity

logger = logging.getLogger(__name__)


class KnowledgeGraphWriter:
    """Writes resolved entities and relations to Neo4j.

    Handles entity node creation, relationship creation, and
    index management for the knowledge graph.

    Example:
        >>> client = Neo4jClient(config)
        >>> writer = KnowledgeGraphWriter(client)
        >>> writer.create_indexes()
        >>> writer.write_entities(resolved_entities)
        >>> writer.write_relations(relations, entity_name_map)
    """

    def __init__(
        self,
        client: Neo4jClient,
        batch_size: int = 1000,
    ):
        """Initialize the writer.

        Args:
            client: Neo4j client for database operations.
            batch_size: Number of items to process in each batch.
        """
        self.client = client
        self.batch_size = batch_size

    def create_indexes(self, vector_dimensions: int = 384) -> None:
        """Create necessary indexes for efficient queries.

        Args:
            vector_dimensions: Dimension of embedding vectors.
        """
        with self.client.session() as session:
            # Unique constraint on entity name
            try:
                session.run("""
                    CREATE CONSTRAINT entity_name IF NOT EXISTS
                    FOR (e:Entity) REQUIRE e.name IS UNIQUE
                """)
                logger.info("Created entity name constraint")
            except Exception as e:
                logger.debug(f"Constraint may already exist: {e}")

            # Index on entity type
            try:
                session.run("""
                    CREATE INDEX entity_type IF NOT EXISTS
                    FOR (e:Entity) ON (e.type)
                """)
                logger.info("Created entity type index")
            except Exception as e:
                logger.debug(f"Index may already exist: {e}")

            # Vector index for embeddings
            try:
                session.run(f"""
                    CREATE VECTOR INDEX entity_embedding IF NOT EXISTS
                    FOR (e:Entity) ON (e.embedding)
                    OPTIONS {{indexConfig: {{
                        `vector.dimensions`: {vector_dimensions},
                        `vector.similarity_function`: 'cosine'
                    }}}}
                """)
                logger.info("Created vector index for embeddings")
            except Exception as e:
                logger.debug(f"Vector index may already exist or not supported: {e}")

    def write_entity(
        self,
        entity: ResolvedEntity,
        embedding: Optional[List[float]] = None,
    ) -> Optional[str]:
        """Write a single resolved entity to the graph.

        Args:
            entity: Resolved entity to write.
            embedding: Optional embedding vector for semantic search.

        Returns:
            Element ID of the created/updated node, or None on failure.
        """
        with self.client.session() as session:
            # Build the query dynamically based on whether embedding is provided
            if embedding:
                result = session.run(
                    """
                    MERGE (e:Entity {name: $name})
                    SET e.type = $type,
                        e.aliases = $aliases,
                        e.mention_count = $mention_count,
                        e.confidence = $confidence,
                        e.embedding = $embedding
                    RETURN elementId(e) as id
                """,
                    {
                        "name": entity.canonical_name,
                        "type": entity.entity_type,
                        "aliases": list(entity.aliases),
                        "mention_count": entity.mention_count,
                        "confidence": entity.confidence,
                        "embedding": embedding,
                    },
                )
            else:
                result = session.run(
                    """
                    MERGE (e:Entity {name: $name})
                    SET e.type = $type,
                        e.aliases = $aliases,
                        e.mention_count = $mention_count,
                        e.confidence = $confidence
                    RETURN elementId(e) as id
                """,
                    {
                        "name": entity.canonical_name,
                        "type": entity.entity_type,
                        "aliases": list(entity.aliases),
                        "mention_count": entity.mention_count,
                        "confidence": entity.confidence,
                    },
                )

            record = result.single()
            return record["id"] if record else None

    def write_entities(
        self,
        entities: List[ResolvedEntity],
        embeddings: Optional[Dict[str, List[float]]] = None,
    ) -> List[Optional[str]]:
        """Write multiple entities to the graph.

        Args:
            entities: List of resolved entities.
            embeddings: Optional dict mapping canonical names to embeddings.

        Returns:
            List of element IDs for created/updated nodes.
        """
        ids: List[Optional[str]] = []
        embeddings = embeddings or {}

        for entity in entities:
            embedding = embeddings.get(entity.canonical_name)
            entity_id = self.write_entity(entity, embedding)
            ids.append(entity_id)

        logger.info(f"Wrote {len(entities)} entities to graph")
        return ids

    def write_entities_batch(
        self,
        entities: List[ResolvedEntity],
    ) -> int:
        """Batch write entities using UNWIND for efficiency.

        Args:
            entities: List of resolved entities.

        Returns:
            Number of entities written.
        """
        if not entities:
            return 0

        entity_data = [
            {
                "name": e.canonical_name,
                "type": e.entity_type,
                "aliases": list(e.aliases),
                "mention_count": e.mention_count,
                "confidence": e.confidence,
            }
            for e in entities
        ]

        with self.client.session() as session:
            result = session.run(
                """
                UNWIND $entities AS entity
                MERGE (e:Entity {name: entity.name})
                SET e.type = entity.type,
                    e.aliases = entity.aliases,
                    e.mention_count = entity.mention_count,
                    e.confidence = entity.confidence
                RETURN count(e) as count
            """,
                {"entities": entity_data},
            )

            record = result.single()
            count = record["count"] if record else 0
            logger.info(f"Batch wrote {count} entities")
            return count

    @staticmethod
    def _sanitize_relationship_type(rel_type: str) -> str:
        """Sanitize relationship type for Cypher.

        Converts to uppercase, replaces spaces/special chars with underscores.
        """
        # Replace non-alphanumeric with underscore
        sanitized = re.sub(r"[^a-zA-Z0-9_]", "_", rel_type)
        # Collapse multiple underscores
        sanitized = re.sub(r"_+", "_", sanitized)
        # Remove leading/trailing underscores
        sanitized = sanitized.strip("_")
        # Uppercase
        return sanitized.upper() or "RELATED_TO"

    def write_relation(
        self,
        head_name: str,
        tail_name: str,
        relation_type: str,
        confidence: float = 1.0,
        properties: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Write a relation between two entities.

        Args:
            head_name: Name of the head entity.
            tail_name: Name of the tail entity.
            relation_type: Type of relationship.
            confidence: Confidence score for the relation.
            properties: Additional properties for the relationship.

        Returns:
            True if relation was created, False otherwise.
        """
        props = properties.copy() if properties else {}
        props["confidence"] = confidence

        rel_type = self._sanitize_relationship_type(relation_type)

        with self.client.session() as session:
            # Use parameterized query with dynamic relationship type
            # Note: relationship type must be in query string, not parameters
            query = f"""
                MATCH (head:Entity {{name: $head_name}})
                MATCH (tail:Entity {{name: $tail_name}})
                MERGE (head)-[r:{rel_type}]->(tail)
                SET r += $props
                RETURN r
            """

            result = session.run(
                query,
                {
                    "head_name": head_name,
                    "tail_name": tail_name,
                    "props": props,
                },
            )

            return result.single() is not None

    def write_relations(
        self,
        relations: List[ExtractedRelation],
        entity_name_map: Dict[str, str],
    ) -> int:
        """Write multiple relations to the graph.

        Maps entity mentions to their canonical names before writing.

        Args:
            relations: List of extracted relations.
            entity_name_map: Mapping from original text to canonical name.

        Returns:
            Number of relations written.
        """
        count = 0

        for relation in relations:
            # Map entity mentions to canonical names
            head_name = entity_name_map.get(
                relation.head_entity.text,
                relation.head_entity.text,
            )
            tail_name = entity_name_map.get(
                relation.tail_entity.text,
                relation.tail_entity.text,
            )

            success = self.write_relation(
                head_name=head_name,
                tail_name=tail_name,
                relation_type=relation.relation_type,
                confidence=relation.confidence,
            )

            if success:
                count += 1

        logger.info(f"Wrote {count} relations to graph")
        return count

    def clear_graph(self) -> int:
        """Remove all nodes and relationships.

        WARNING: This is destructive and cannot be undone.

        Returns:
            Number of nodes deleted.
        """
        with self.client.session() as session:
            result = session.run("""
                MATCH (n)
                WITH n LIMIT 10000
                DETACH DELETE n
                RETURN count(n) as count
            """)
            record = result.single()
            count = record["count"] if record else 0

            # Repeat until all deleted
            while count > 0:
                result = session.run("""
                    MATCH (n)
                    WITH n LIMIT 10000
                    DETACH DELETE n
                    RETURN count(n) as count
                """)
                record = result.single()
                batch_count = record["count"] if record else 0
                count = batch_count

        logger.warning("Cleared all nodes and relationships from graph")
        return count

    def get_entity_count(self) -> int:
        """Get the total number of entities in the graph."""
        with self.client.session() as session:
            result = session.run("MATCH (e:Entity) RETURN count(e) as count")
            record = result.single()
            return record["count"] if record else 0

    def get_relation_count(self) -> int:
        """Get the total number of relationships in the graph."""
        with self.client.session() as session:
            result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
            record = result.single()
            return record["count"] if record else 0
