"""Tests for domain schemas."""

import pytest

from erkg.extraction.schemas import (
    BUSINESS_SCHEMA,
    ENTERTAINMENT_SCHEMA,
    LEGAL_SCHEMA,
    MEDICAL_SCHEMA,
    NEWS_SCHEMA,
    SCHEMA_REGISTRY,
    SCIENTIFIC_SCHEMA,
    DomainSchema,
    get_schema,
    list_schemas,
)


class TestDomainSchema:
    """Tests for DomainSchema dataclass."""

    def test_schema_creation(self):
        """Test creating a custom schema."""
        schema = DomainSchema(
            name="custom",
            entity_types={"product": "Consumer products"},
            relation_types={"produced_by": "Manufacturing relationship"},
        )

        assert schema.name == "custom"
        assert "product" in schema.entity_types
        assert "produced_by" in schema.relation_types

    def test_entity_type_names(self):
        """Test getting entity type names."""
        schema = DomainSchema(
            name="test",
            entity_types={"a": "desc a", "b": "desc b"},
            relation_types={},
        )

        assert set(schema.entity_type_names) == {"a", "b"}

    def test_relation_type_names(self):
        """Test getting relation type names."""
        schema = DomainSchema(
            name="test",
            entity_types={},
            relation_types={"x": "desc x", "y": "desc y"},
        )

        assert set(schema.relation_type_names) == {"x", "y"}

    def test_schema_is_frozen(self):
        """Test that schema is immutable."""
        schema = DomainSchema(
            name="test",
            entity_types={"a": "b"},
            relation_types={"x": "y"},
        )

        with pytest.raises(Exception):  # FrozenInstanceError
            schema.name = "changed"


class TestNewsSchema:
    """Tests for NEWS_SCHEMA."""

    def test_has_required_entity_types(self):
        """Test news schema has expected entity types."""
        assert "person" in NEWS_SCHEMA.entity_types
        assert "organization" in NEWS_SCHEMA.entity_types
        assert "location" in NEWS_SCHEMA.entity_types
        assert "event" in NEWS_SCHEMA.entity_types
        assert "date" in NEWS_SCHEMA.entity_types

    def test_has_required_relation_types(self):
        """Test news schema has expected relation types."""
        assert "works_for" in NEWS_SCHEMA.relation_types
        assert "located_in" in NEWS_SCHEMA.relation_types

    def test_entity_descriptions_not_empty(self):
        """Test that all entity types have descriptions."""
        for entity_type, description in NEWS_SCHEMA.entity_types.items():
            assert description, f"Empty description for {entity_type}"


class TestScientificSchema:
    """Tests for SCIENTIFIC_SCHEMA."""

    def test_has_required_entity_types(self):
        """Test scientific schema has expected entity types."""
        assert "author" in SCIENTIFIC_SCHEMA.entity_types
        assert "institution" in SCIENTIFIC_SCHEMA.entity_types
        assert "method" in SCIENTIFIC_SCHEMA.entity_types
        assert "dataset" in SCIENTIFIC_SCHEMA.entity_types

    def test_has_required_relation_types(self):
        """Test scientific schema has expected relation types."""
        assert "affiliated_with" in SCIENTIFIC_SCHEMA.relation_types
        assert "uses_method" in SCIENTIFIC_SCHEMA.relation_types


class TestBusinessSchema:
    """Tests for BUSINESS_SCHEMA."""

    def test_has_required_entity_types(self):
        """Test business schema has expected entity types."""
        assert "company" in BUSINESS_SCHEMA.entity_types
        assert "person" in BUSINESS_SCHEMA.entity_types
        assert "product" in BUSINESS_SCHEMA.entity_types

    def test_has_required_relation_types(self):
        """Test business schema has expected relation types."""
        assert "ceo_of" in BUSINESS_SCHEMA.relation_types
        assert "acquired" in BUSINESS_SCHEMA.relation_types


class TestEntertainmentSchema:
    """Tests for ENTERTAINMENT_SCHEMA."""

    def test_has_required_entity_types(self):
        """Test entertainment schema has expected entity types."""
        assert "actor" in ENTERTAINMENT_SCHEMA.entity_types
        assert "director" in ENTERTAINMENT_SCHEMA.entity_types
        assert "film" in ENTERTAINMENT_SCHEMA.entity_types

    def test_has_required_relation_types(self):
        """Test entertainment schema has expected relation types."""
        assert "acted_in" in ENTERTAINMENT_SCHEMA.relation_types
        assert "directed" in ENTERTAINMENT_SCHEMA.relation_types


class TestSchemaRegistry:
    """Tests for schema registry functions."""

    def test_registry_contains_all_schemas(self):
        """Test registry contains all defined schemas."""
        assert "news" in SCHEMA_REGISTRY
        assert "scientific" in SCHEMA_REGISTRY
        assert "business" in SCHEMA_REGISTRY
        assert "entertainment" in SCHEMA_REGISTRY
        assert "medical" in SCHEMA_REGISTRY
        assert "legal" in SCHEMA_REGISTRY

    def test_get_schema_valid(self):
        """Test getting a valid schema by name."""
        schema = get_schema("news")
        assert schema == NEWS_SCHEMA

    def test_get_schema_invalid(self):
        """Test getting an invalid schema raises error."""
        with pytest.raises(KeyError, match="not found"):
            get_schema("nonexistent")

    def test_list_schemas(self):
        """Test listing all available schemas."""
        schemas = list_schemas()
        assert isinstance(schemas, list)
        assert "news" in schemas
        assert "business" in schemas

    def test_registry_values_are_schemas(self):
        """Test all registry values are DomainSchema instances."""
        for name, schema in SCHEMA_REGISTRY.items():
            assert isinstance(schema, DomainSchema)
            assert schema.name == name
