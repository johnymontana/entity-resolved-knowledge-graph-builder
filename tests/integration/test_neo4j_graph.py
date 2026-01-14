"""Integration tests for Neo4j graph operations.

These tests require a running Neo4j instance.
Configure via .env file or environment variables: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
"""

import os

import pytest

from erkg.config import Neo4jConfig
from erkg.extraction.models import ExtractedEntity, ExtractedRelation
from erkg.graph.client import Neo4jClient
from erkg.graph.reader import KnowledgeGraphReader
from erkg.graph.writer import KnowledgeGraphWriter
from erkg.resolution.base import ResolvedEntity


def _neo4j_configured() -> bool:
    """Check if Neo4j is configured via env vars or .env file."""
    # Check environment variable first
    if os.environ.get("NEO4J_URI"):
        return True
    # Check if .env file provides configuration
    try:
        config = Neo4jConfig()
        return bool(config.password)  # Password must be set for real connection
    except Exception:
        return False


# Skip all tests if Neo4j is not configured
pytestmark = pytest.mark.skipif(
    not _neo4j_configured(),
    reason="Neo4j not configured (set NEO4J_URI or create .env file)",
)


def make_resolved_entity(
    canonical_name: str,
    entity_type: str,
    aliases: set = None,
    mention_count: int = 1,
    confidence: float = 0.9,
) -> ResolvedEntity:
    """Helper to create a ResolvedEntity with required fields."""
    if aliases is None:
        aliases = {canonical_name}
    source_entity = ExtractedEntity(text=canonical_name, entity_type=entity_type)
    return ResolvedEntity(
        canonical_name=canonical_name,
        entity_type=entity_type,
        aliases=aliases,
        mention_count=mention_count,
        confidence=confidence,
        source_entities=[source_entity],
    )


@pytest.fixture
def neo4j_config() -> Neo4jConfig:
    """Get Neo4j configuration from .env file or environment."""
    return Neo4jConfig()


@pytest.fixture
def neo4j_client(neo4j_config: Neo4jConfig) -> Neo4jClient:
    """Create a Neo4j client."""
    client = Neo4jClient(neo4j_config)
    yield client
    client.close()


@pytest.fixture
def graph_writer(neo4j_client: Neo4jClient) -> KnowledgeGraphWriter:
    """Create a graph writer."""
    return KnowledgeGraphWriter(neo4j_client)


@pytest.fixture
def graph_reader(neo4j_client: Neo4jClient) -> KnowledgeGraphReader:
    """Create a graph reader."""
    return KnowledgeGraphReader(neo4j_client)


@pytest.fixture(autouse=True)
def cleanup_test_data(neo4j_client: Neo4jClient):
    """Clean up test data before and after each test."""
    # Clean before
    with neo4j_client.session() as session:
        session.run("MATCH (n:Entity) WHERE n.name STARTS WITH 'TEST_' DETACH DELETE n")

    yield

    # Clean after
    with neo4j_client.session() as session:
        session.run("MATCH (n:Entity) WHERE n.name STARTS WITH 'TEST_' DETACH DELETE n")


class TestNeo4jConnection:
    """Test Neo4j connectivity."""

    def test_connection_works(self, neo4j_client: Neo4jClient):
        """Test that we can connect to Neo4j."""
        assert neo4j_client.verify_connectivity()

    def test_session_can_run_query(self, neo4j_client: Neo4jClient):
        """Test that we can run a basic query."""
        with neo4j_client.session() as session:
            result = session.run("RETURN 1 as num")
            record = result.single()
            assert record["num"] == 1


class TestGraphWriter:
    """Test graph write operations."""

    def test_write_single_entity(self, graph_writer: KnowledgeGraphWriter):
        """Test writing a single entity."""
        entity = make_resolved_entity(
            canonical_name="TEST_Apple",
            entity_type="company",
            aliases={"TEST_Apple", "TEST_apple"},
            mention_count=2,
            confidence=0.95,
        )

        entity_id = graph_writer.write_entity(entity)
        assert entity_id is not None

    def test_write_multiple_entities(self, graph_writer: KnowledgeGraphWriter):
        """Test writing multiple entities."""
        entities = [
            make_resolved_entity(
                canonical_name="TEST_Microsoft",
                entity_type="company",
                confidence=0.9,
            ),
            make_resolved_entity(
                canonical_name="TEST_Google",
                entity_type="company",
                confidence=0.88,
            ),
        ]

        ids = graph_writer.write_entities(entities)
        assert len(ids) == 2
        assert all(id is not None for id in ids)

    def test_write_entities_batch(self, graph_writer: KnowledgeGraphWriter):
        """Test batch writing entities."""
        entities = [
            make_resolved_entity(
                canonical_name=f"TEST_Company_{i}",
                entity_type="company",
                confidence=0.85,
            )
            for i in range(10)
        ]

        count = graph_writer.write_entities_batch(entities)
        assert count == 10

    def test_write_relation(self, graph_writer: KnowledgeGraphWriter):
        """Test writing a relation between entities."""
        # First create the entities
        entities = [
            make_resolved_entity(
                canonical_name="TEST_Tim_Cook",
                entity_type="person",
            ),
            make_resolved_entity(
                canonical_name="TEST_Apple_Corp",
                entity_type="company",
            ),
        ]
        graph_writer.write_entities(entities)

        # Now write the relation
        success = graph_writer.write_relation(
            head_name="TEST_Tim_Cook",
            tail_name="TEST_Apple_Corp",
            relation_type="works_for",
            confidence=0.85,
        )
        assert success

    def test_write_relations_with_entity_map(self, graph_writer: KnowledgeGraphWriter):
        """Test writing relations with entity name mapping."""
        # Create entities
        entities = [
            make_resolved_entity(
                canonical_name="TEST_Elon_Musk",
                entity_type="person",
                aliases={"TEST_Elon_Musk", "TEST_elon"},
                mention_count=2,
            ),
            make_resolved_entity(
                canonical_name="TEST_Tesla",
                entity_type="company",
            ),
        ]
        graph_writer.write_entities(entities)

        # Create relation using original mention text
        head_entity = ExtractedEntity(text="TEST_elon", entity_type="person")
        tail_entity = ExtractedEntity(text="TEST_Tesla", entity_type="company")
        relations = [
            ExtractedRelation(
                head_entity=head_entity,
                tail_entity=tail_entity,
                relation_type="founded",
                confidence=0.8,
            )
        ]

        entity_name_map = {
            "TEST_elon": "TEST_Elon_Musk",
            "TEST_Tesla": "TEST_Tesla",
        }

        count = graph_writer.write_relations(relations, entity_name_map)
        assert count == 1

    def test_entity_count(self, graph_writer: KnowledgeGraphWriter):
        """Test getting entity count."""
        initial_count = graph_writer.get_entity_count()

        entity = make_resolved_entity(
            canonical_name="TEST_Count_Entity",
            entity_type="test",
        )
        graph_writer.write_entity(entity)

        new_count = graph_writer.get_entity_count()
        assert new_count == initial_count + 1


class TestGraphReader:
    """Test graph read operations."""

    def test_get_entity(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test finding an entity by name."""
        # Create entity
        entity = make_resolved_entity(
            canonical_name="TEST_Find_Me",
            entity_type="test",
            aliases={"TEST_Find_Me", "TEST_FindMe"},
            mention_count=2,
            confidence=0.95,
        )
        graph_writer.write_entity(entity)

        # Find it
        found = graph_reader.get_entity("TEST_Find_Me")
        assert found is not None
        assert found["name"] == "TEST_Find_Me"
        assert found["type"] == "test"

    def test_get_entity_not_found(self, graph_reader: KnowledgeGraphReader):
        """Test that missing entity returns None."""
        found = graph_reader.get_entity("TEST_NonExistent_Entity_12345")
        assert found is None

    def test_find_entities_by_type(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test finding entities by type."""
        # Create multiple entities of same type
        entities = [
            make_resolved_entity(
                canonical_name=f"TEST_TypeTest_{i}",
                entity_type="test_type_query",
            )
            for i in range(3)
        ]
        graph_writer.write_entities(entities)

        # Find by type
        found = graph_reader.find_entities_by_type("test_type_query")
        assert len(found) >= 3
        assert all(e["type"] == "test_type_query" for e in found)

    def test_get_entity_relations(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test getting entity relations."""
        # Create entities with relationship
        entities = [
            make_resolved_entity(
                canonical_name="TEST_Rel_Center",
                entity_type="test",
            ),
            make_resolved_entity(
                canonical_name="TEST_Rel_Connected",
                entity_type="test",
            ),
        ]
        graph_writer.write_entities(entities)
        graph_writer.write_relation(
            "TEST_Rel_Center",
            "TEST_Rel_Connected",
            "connected_to",
        )

        # Get relations
        relations = graph_reader.get_entity_relations("TEST_Rel_Center")
        assert len(relations) >= 1
        other_entities = [r["other_entity"] for r in relations]
        assert "TEST_Rel_Connected" in other_entities

    def test_find_entity_by_alias(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test finding an entity by alias."""
        entity = make_resolved_entity(
            canonical_name="TEST_Main_Name",
            entity_type="test",
            aliases={"TEST_Main_Name", "TEST_Alias_Name"},
        )
        graph_writer.write_entity(entity)

        # Find by alias
        found = graph_reader.find_entity_by_alias("TEST_Alias_Name")
        assert found is not None
        assert found["name"] == "TEST_Main_Name"

    def test_search_entities(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test searching entities by name."""
        entity = make_resolved_entity(
            canonical_name="TEST_Searchable_Company",
            entity_type="company",
        )
        graph_writer.write_entity(entity)

        # Search
        results = graph_reader.search_entities("Searchable")
        assert len(results) >= 1
        assert any(r["name"] == "TEST_Searchable_Company" for r in results)


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_full_write_read_cycle(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test complete write and read cycle."""
        # Create a small graph
        entities = [
            make_resolved_entity(
                canonical_name="TEST_E2E_Apple",
                entity_type="company",
                aliases={"TEST_E2E_Apple", "TEST_E2E_AAPL"},
                mention_count=3,
                confidence=0.95,
            ),
            make_resolved_entity(
                canonical_name="TEST_E2E_Tim_Cook",
                entity_type="person",
                mention_count=2,
                confidence=0.9,
            ),
            make_resolved_entity(
                canonical_name="TEST_E2E_iPhone",
                entity_type="product",
                confidence=0.85,
            ),
        ]
        graph_writer.write_entities(entities)

        # Add relationships
        graph_writer.write_relation("TEST_E2E_Tim_Cook", "TEST_E2E_Apple", "ceo_of")
        graph_writer.write_relation("TEST_E2E_Apple", "TEST_E2E_iPhone", "produces")

        # Verify entities exist
        apple = graph_reader.get_entity("TEST_E2E_Apple")
        assert apple is not None
        assert apple["type"] == "company"
        assert "TEST_E2E_AAPL" in apple.get("aliases", [])

        # Verify relationships
        apple_relations = graph_reader.get_entity_relations("TEST_E2E_Apple")
        other_entities = [r["other_entity"] for r in apple_relations]
        assert "TEST_E2E_Tim_Cook" in other_entities or "TEST_E2E_iPhone" in other_entities

    def test_graph_stats(
        self,
        graph_writer: KnowledgeGraphWriter,
        graph_reader: KnowledgeGraphReader,
    ):
        """Test getting graph statistics."""
        # Create some entities
        entities = [make_resolved_entity(f"TEST_Stats_{i}", "stat_type") for i in range(5)]
        graph_writer.write_entities(entities)

        # Get stats
        stats = graph_reader.get_graph_stats()
        assert stats["entity_count"] >= 5
        assert "stat_type" in stats["type_distribution"]
