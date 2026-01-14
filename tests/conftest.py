"""Pytest fixtures for ERKG tests."""

import pytest

from erkg.config import (
    ERKGConfig,
    GLiNER2Config,
    Neo4jConfig,
    ResolutionConfig,
    ResolutionStrategy,
)
from erkg.extraction.models import ExtractedEntity, ExtractedRelation, Span
from erkg.extraction.schemas import NEWS_SCHEMA, SCIENTIFIC_SCHEMA

# =============================================================================
# Sample Texts
# =============================================================================


@pytest.fixture
def sample_text() -> str:
    """Simple sample text for testing."""
    return "Apple CEO Tim Cook announced the iPhone 15 in Cupertino yesterday."


@pytest.fixture
def sample_news_article() -> str:
    """Sample news article text."""
    return """
    Microsoft CEO Satya Nadella announced new AI features for Azure at the
    Build conference in Seattle. The company's partnership with OpenAI continues
    to drive innovation. Microsoft stock rose 3% following the announcement.
    """


@pytest.fixture
def sample_scientific_abstract() -> str:
    """Sample scientific abstract."""
    return """
    We present BERT, a language model developed at Google AI. The model achieves
    state-of-the-art results on the GLUE benchmark with 92.4% accuracy. BERT is
    pre-trained on Wikipedia and BooksCorpus.
    """


# =============================================================================
# Configuration Fixtures
# =============================================================================


@pytest.fixture
def gliner2_config() -> GLiNER2Config:
    """GLiNER2 configuration for testing."""
    return GLiNER2Config(
        model_name="fastino/gliner2-base-v1",
        confidence_threshold=0.5,
        include_confidence=True,
        include_spans=True,
    )


@pytest.fixture
def resolution_config() -> ResolutionConfig:
    """Resolution configuration for testing."""
    return ResolutionConfig(
        strategy=ResolutionStrategy.COMPOSITE,
        fuzzy_threshold=0.85,
        semantic_threshold=0.8,
    )


@pytest.fixture
def neo4j_config() -> Neo4jConfig:
    """Neo4j configuration for testing (mock)."""
    return Neo4jConfig(
        uri="bolt://localhost:7687",
        username="neo4j",
        password="test_password",
        database="neo4j",
    )


@pytest.fixture
def erkg_config(
    gliner2_config: GLiNER2Config,
    resolution_config: ResolutionConfig,
    neo4j_config: Neo4jConfig,
) -> ERKGConfig:
    """Complete ERKG configuration for testing."""
    return ERKGConfig(
        gliner2=gliner2_config,
        resolution=resolution_config,
        neo4j=neo4j_config,
    )


# =============================================================================
# Entity Fixtures
# =============================================================================


@pytest.fixture
def sample_entities() -> list[ExtractedEntity]:
    """List of sample extracted entities."""
    return [
        ExtractedEntity(
            text="Apple",
            entity_type="company",
            confidence=0.95,
            span=Span(0, 5),
        ),
        ExtractedEntity(
            text="Tim Cook",
            entity_type="person",
            confidence=0.92,
            span=Span(10, 18),
        ),
        ExtractedEntity(
            text="apple",  # Duplicate with different case
            entity_type="company",
            confidence=0.88,
        ),
        ExtractedEntity(
            text="Timothy Cook",  # Variant name
            entity_type="person",
            confidence=0.85,
        ),
        ExtractedEntity(
            text="Cupertino",
            entity_type="location",
            confidence=0.91,
            span=Span(50, 59),
        ),
        ExtractedEntity(
            text="iPhone 15",
            entity_type="product",
            confidence=0.94,
            span=Span(35, 44),
        ),
    ]


@pytest.fixture
def company_entities() -> list[ExtractedEntity]:
    """Sample company entities for resolution testing."""
    return [
        ExtractedEntity(text="Apple", entity_type="company", confidence=0.95),
        ExtractedEntity(text="apple", entity_type="company", confidence=0.90),
        ExtractedEntity(text="APPLE", entity_type="company", confidence=0.88),
        ExtractedEntity(text="Apple Inc", entity_type="company", confidence=0.92),
        ExtractedEntity(text="Apple Inc.", entity_type="company", confidence=0.91),
        ExtractedEntity(text="Microsoft", entity_type="company", confidence=0.96),
        ExtractedEntity(text="MSFT", entity_type="company", confidence=0.85),
        ExtractedEntity(text="Google", entity_type="company", confidence=0.94),
        ExtractedEntity(text="Alphabet", entity_type="company", confidence=0.89),
    ]


@pytest.fixture
def person_entities() -> list[ExtractedEntity]:
    """Sample person entities for resolution testing."""
    return [
        ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.95),
        ExtractedEntity(text="Timothy Cook", entity_type="person", confidence=0.90),
        ExtractedEntity(text="T. Cook", entity_type="person", confidence=0.85),
        ExtractedEntity(text="Satya Nadella", entity_type="person", confidence=0.93),
        ExtractedEntity(text="Nadella", entity_type="person", confidence=0.88),
        ExtractedEntity(text="Sundar Pichai", entity_type="person", confidence=0.92),
    ]


@pytest.fixture
def sample_relations() -> list[ExtractedRelation]:
    """Sample extracted relations."""
    tim_cook = ExtractedEntity(text="Tim Cook", entity_type="person", confidence=0.95)
    apple = ExtractedEntity(text="Apple", entity_type="company", confidence=0.96)
    cupertino = ExtractedEntity(text="Cupertino", entity_type="location", confidence=0.91)

    return [
        ExtractedRelation(
            head_entity=tim_cook,
            tail_entity=apple,
            relation_type="works_for",
            confidence=0.88,
        ),
        ExtractedRelation(
            head_entity=apple,
            tail_entity=cupertino,
            relation_type="located_in",
            confidence=0.85,
        ),
    ]


# =============================================================================
# Schema Fixtures
# =============================================================================


@pytest.fixture
def news_schema():
    """News domain schema."""
    return NEWS_SCHEMA


@pytest.fixture
def scientific_schema():
    """Scientific domain schema."""
    return SCIENTIFIC_SCHEMA


# =============================================================================
# Ground Truth Fixtures
# =============================================================================


@pytest.fixture
def ground_truth_clusters() -> list[set[str]]:
    """Ground truth clusters for resolution evaluation."""
    return [
        {"Apple", "apple", "APPLE", "Apple Inc", "Apple Inc."},
        {"Tim Cook", "Timothy Cook", "T. Cook"},
        {"Microsoft", "MSFT", "Microsoft Corporation"},
        {"Google", "Alphabet", "Google LLC"},
    ]


@pytest.fixture
def ner_ground_truth() -> list[list[dict]]:
    """Ground truth NER annotations for evaluation."""
    return [
        [
            {"label": "company", "start": 0, "end": 5, "text": "Apple"},
            {"label": "person", "start": 10, "end": 18, "text": "Tim Cook"},
            {"label": "product", "start": 35, "end": 44, "text": "iPhone 15"},
            {"label": "location", "start": 48, "end": 57, "text": "Cupertino"},
        ]
    ]
