"""Knowledge graph reader for querying entities and relations."""

import logging
from typing import Any, Dict, List, Optional

from erkg.graph.client import Neo4jClient

logger = logging.getLogger(__name__)


class KnowledgeGraphReader:
    """Reads and queries the knowledge graph.

    Provides methods for retrieving entities, relations, and
    performing similarity searches.

    Example:
        >>> client = Neo4jClient(config)
        >>> reader = KnowledgeGraphReader(client)
        >>> entity = reader.get_entity("Apple")
        >>> relations = reader.get_entity_relations("Tim Cook")
    """

    def __init__(self, client: Neo4jClient):
        """Initialize the reader.

        Args:
            client: Neo4j client for database operations.
        """
        self.client = client

    def get_entity(self, name: str) -> Optional[Dict[str, Any]]:
        """Get an entity by its canonical name.

        Args:
            name: Canonical name of the entity.

        Returns:
            Entity data as dict, or None if not found.
        """
        with self.client.session() as session:
            result = session.run(
                """
                MATCH (e:Entity {name: $name})
                RETURN e {.*} as entity
            """,
                {"name": name},
            )

            record = result.single()
            return dict(record["entity"]) if record else None

    def find_entity_by_alias(self, alias: str) -> Optional[Dict[str, Any]]:
        """Find an entity that has the given alias.

        Args:
            alias: Alias to search for.

        Returns:
            Entity data as dict, or None if not found.
        """
        with self.client.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE $alias IN e.aliases OR e.name = $alias
                RETURN e {.*} as entity
            """,
                {"alias": alias},
            )

            record = result.single()
            return dict(record["entity"]) if record else None

    def find_entities_by_type(
        self,
        entity_type: str,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Find all entities of a given type.

        Args:
            entity_type: Type of entities to find.
            limit: Maximum number of results.

        Returns:
            List of entity data dicts.
        """
        with self.client.session() as session:
            result = session.run(
                """
                MATCH (e:Entity {type: $type})
                RETURN e {.*} as entity
                ORDER BY e.mention_count DESC
                LIMIT $limit
            """,
                {"type": entity_type, "limit": limit},
            )

            return [dict(record["entity"]) for record in result]

    def search_entities(
        self,
        query: str,
        entity_type: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search entities by name (case-insensitive contains).

        Args:
            query: Search query string.
            entity_type: Optional type filter.
            limit: Maximum results.

        Returns:
            List of matching entities.
        """
        with self.client.session() as session:
            if entity_type:
                result = session.run(
                    """
                    MATCH (e:Entity {type: $type})
                    WHERE toLower(e.name) CONTAINS toLower($query)
                       OR any(alias IN e.aliases WHERE toLower(alias) CONTAINS toLower($query))
                    RETURN e {.*} as entity
                    ORDER BY e.mention_count DESC
                    LIMIT $limit
                """,
                    {"query": query, "type": entity_type, "limit": limit},
                )
            else:
                result = session.run(
                    """
                    MATCH (e:Entity)
                    WHERE toLower(e.name) CONTAINS toLower($query)
                       OR any(alias IN e.aliases WHERE toLower(alias) CONTAINS toLower($query))
                    RETURN e {.*} as entity
                    ORDER BY e.mention_count DESC
                    LIMIT $limit
                """,
                    {"query": query, "limit": limit},
                )

            return [dict(record["entity"]) for record in result]

    def find_similar_entities(
        self,
        embedding: List[float],
        top_k: int = 10,
        threshold: float = 0.8,
        entity_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Find semantically similar entities using vector search.

        Requires vector index to be created on entity embeddings.

        Args:
            embedding: Query embedding vector.
            top_k: Number of results to return.
            threshold: Minimum similarity threshold.
            entity_type: Optional type filter.

        Returns:
            List of entities with similarity scores.
        """
        with self.client.session() as session:
            if entity_type:
                result = session.run(
                    """
                    CALL db.index.vector.queryNodes(
                        'entity_embedding', $top_k, $embedding
                    ) YIELD node, score
                    WHERE score >= $threshold AND node.type = $type
                    RETURN node {.*, similarity: score} as entity
                    ORDER BY score DESC
                """,
                    {
                        "embedding": embedding,
                        "top_k": top_k,
                        "threshold": threshold,
                        "type": entity_type,
                    },
                )
            else:
                result = session.run(
                    """
                    CALL db.index.vector.queryNodes(
                        'entity_embedding', $top_k, $embedding
                    ) YIELD node, score
                    WHERE score >= $threshold
                    RETURN node {.*, similarity: score} as entity
                    ORDER BY score DESC
                """,
                    {
                        "embedding": embedding,
                        "top_k": top_k,
                        "threshold": threshold,
                    },
                )

            return [dict(record["entity"]) for record in result]

    def get_entity_relations(
        self,
        entity_name: str,
        direction: str = "both",
        relation_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get all relations for an entity.

        Args:
            entity_name: Name of the entity.
            direction: "outgoing", "incoming", or "both".
            relation_type: Optional filter for relation type.

        Returns:
            List of relation data with connected entities.
        """
        if direction == "outgoing":
            pattern = "(e)-[r]->(other)"
        elif direction == "incoming":
            pattern = "(e)<-[r]-(other)"
        else:
            pattern = "(e)-[r]-(other)"

        type_filter = f"AND type(r) = '{relation_type}'" if relation_type else ""

        with self.client.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity {{name: $name}})
                MATCH {pattern}
                WHERE other:Entity {type_filter}
                RETURN type(r) as relation_type,
                       other.name as other_entity,
                       other.type as other_type,
                       r {{.*}} as relation_props,
                       CASE
                           WHEN startNode(r) = e THEN 'outgoing'
                           ELSE 'incoming'
                       END as direction
            """,
                {"name": entity_name},
            )

            return [dict(record) for record in result]

    def get_path_between_entities(
        self,
        entity1_name: str,
        entity2_name: str,
        max_hops: int = 3,
    ) -> List[Dict[str, Any]]:
        """Find shortest paths between two entities.

        Args:
            entity1_name: Name of first entity.
            entity2_name: Name of second entity.
            max_hops: Maximum path length.

        Returns:
            List of paths with nodes and relationships.
        """
        with self.client.session() as session:
            result = session.run(
                f"""
                MATCH (e1:Entity {{name: $name1}}), (e2:Entity {{name: $name2}})
                MATCH path = shortestPath((e1)-[*1..{max_hops}]-(e2))
                RETURN [node IN nodes(path) | node.name] as entities,
                       [rel IN relationships(path) | type(rel)] as relations,
                       length(path) as path_length
            """,
                {"name1": entity1_name, "name2": entity2_name},
            )

            return [dict(record) for record in result]

    def get_entity_neighborhood(
        self,
        entity_name: str,
        depth: int = 1,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """Get the neighborhood graph around an entity.

        Args:
            entity_name: Center entity name.
            depth: How many hops to explore.
            limit: Maximum nodes to return.

        Returns:
            Dict with nodes and relationships.
        """
        with self.client.session() as session:
            result = session.run(
                f"""
                MATCH (center:Entity {{name: $name}})
                CALL apoc.path.subgraphAll(center, {{
                    maxLevel: {depth},
                    limit: {limit}
                }}) YIELD nodes, relationships
                RETURN [n IN nodes | n {{.*}}] as nodes,
                       [r IN relationships | {{
                           type: type(r),
                           source: startNode(r).name,
                           target: endNode(r).name,
                           properties: r {{.*}}
                       }}] as relationships
            """,
                {"name": entity_name},
            )

            record = result.single()
            if record:
                return {
                    "nodes": [dict(n) for n in record["nodes"]],
                    "relationships": record["relationships"],
                }

            # Fallback if APOC not available
            result = session.run(
                f"""
                MATCH (center:Entity {{name: $name}})
                OPTIONAL MATCH (center)-[r]-(neighbor:Entity)
                WITH center, collect(DISTINCT neighbor) as neighbors,
                     collect(DISTINCT r) as rels
                RETURN [center] + neighbors as nodes,
                       [r IN rels | {{
                           type: type(r),
                           source: startNode(r).name,
                           target: endNode(r).name
                       }}] as relationships
            """,
                {"name": entity_name},
            )

            record = result.single()
            if record:
                return {
                    "nodes": [dict(n) for n in record["nodes"] if n],
                    "relationships": record["relationships"],
                }

            return {"nodes": [], "relationships": []}

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph.

        Returns:
            Dict with entity count, relation count, type distributions.
        """
        with self.client.session() as session:
            # Entity stats
            entity_result = session.run("""
                MATCH (e:Entity)
                RETURN count(e) as entity_count,
                       collect(DISTINCT e.type) as entity_types
            """)
            entity_record = entity_result.single()

            # Relation stats
            relation_result = session.run("""
                MATCH ()-[r]->()
                RETURN count(r) as relation_count,
                       collect(DISTINCT type(r)) as relation_types
            """)
            relation_record = relation_result.single()

            # Type distribution
            type_dist_result = session.run("""
                MATCH (e:Entity)
                RETURN e.type as type, count(e) as count
                ORDER BY count DESC
            """)
            type_distribution = {record["type"]: record["count"] for record in type_dist_result}

            return {
                "entity_count": entity_record["entity_count"] if entity_record else 0,
                "entity_types": entity_record["entity_types"] if entity_record else [],
                "relation_count": relation_record["relation_count"] if relation_record else 0,
                "relation_types": relation_record["relation_types"] if relation_record else [],
                "type_distribution": type_distribution,
            }

    def get_top_entities(
        self,
        limit: int = 10,
        entity_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get entities with highest mention counts.

        Args:
            limit: Maximum results.
            entity_type: Optional type filter.

        Returns:
            List of top entities.
        """
        with self.client.session() as session:
            if entity_type:
                result = session.run(
                    """
                    MATCH (e:Entity {type: $type})
                    RETURN e {.*} as entity
                    ORDER BY e.mention_count DESC
                    LIMIT $limit
                """,
                    {"type": entity_type, "limit": limit},
                )
            else:
                result = session.run(
                    """
                    MATCH (e:Entity)
                    RETURN e {.*} as entity
                    ORDER BY e.mention_count DESC
                    LIMIT $limit
                """,
                    {"limit": limit},
                )

            return [dict(record["entity"]) for record in result]

    def get_most_connected_entities(
        self,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Get entities with most relationships.

        Args:
            limit: Maximum results.

        Returns:
            List of most connected entities with relationship counts.
        """
        with self.client.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                OPTIONAL MATCH (e)-[r]-()
                WITH e, count(r) as rel_count
                RETURN e {.*, relationship_count: rel_count} as entity
                ORDER BY rel_count DESC
                LIMIT $limit
            """,
                {"limit": limit},
            )

            return [dict(record["entity"]) for record in result]
