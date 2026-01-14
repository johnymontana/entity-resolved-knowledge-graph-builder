"""Tests for configuration module."""

import os

import pytest

from erkg.config import (
    ERKGConfig,
    GLiNER2Config,
    Neo4jConfig,
    ResolutionConfig,
    ResolutionStrategy,
)


class TestNeo4jConfig:
    """Tests for Neo4j configuration."""

    def test_default_values(self, monkeypatch):
        """Test default configuration values."""
        # Clear environment variables that might override defaults
        monkeypatch.delenv("NEO4J_URI", raising=False)
        monkeypatch.delenv("NEO4J_USERNAME", raising=False)
        monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
        monkeypatch.delenv("NEO4J_DATABASE", raising=False)

        # Create config without loading .env file
        config = Neo4jConfig(_env_file=None)

        assert config.uri == "bolt://localhost:7687"
        assert config.username == "neo4j"
        assert config.database == "neo4j"

    def test_custom_values(self):
        """Test custom configuration values."""
        config = Neo4jConfig(
            uri="bolt://custom:7687",
            username="custom_user",
            password="custom_pass",
            database="custom_db",
        )

        assert config.uri == "bolt://custom:7687"
        assert config.username == "custom_user"
        assert config.password == "custom_pass"
        assert config.database == "custom_db"


class TestGLiNER2Config:
    """Tests for GLiNER2 configuration."""

    def test_default_values(self):
        """Test default configuration values."""
        config = GLiNER2Config()

        assert config.model_name == "fastino/gliner2-base-v1"
        assert config.use_api is False
        assert config.confidence_threshold == 0.5
        assert config.include_spans is True
        assert config.include_confidence is True

    def test_custom_values(self):
        """Test custom configuration values."""
        config = GLiNER2Config(
            model_name="custom/model",
            confidence_threshold=0.7,
            batch_size=16,
        )

        assert config.model_name == "custom/model"
        assert config.confidence_threshold == 0.7
        assert config.batch_size == 16

    def test_invalid_confidence_threshold(self):
        """Test that invalid confidence threshold raises error."""
        with pytest.raises(ValueError):
            GLiNER2Config(confidence_threshold=1.5)

        with pytest.raises(ValueError):
            GLiNER2Config(confidence_threshold=-0.1)


class TestResolutionConfig:
    """Tests for resolution configuration."""

    def test_default_values(self):
        """Test default configuration values."""
        config = ResolutionConfig()

        assert config.strategy == ResolutionStrategy.COMPOSITE
        assert config.fuzzy_threshold == 0.85
        assert config.semantic_threshold == 0.8

    def test_strategy_enum(self):
        """Test resolution strategy enum values."""
        assert ResolutionStrategy.EXACT.value == "exact"
        assert ResolutionStrategy.FUZZY.value == "fuzzy"
        assert ResolutionStrategy.SEMANTIC.value == "semantic"
        assert ResolutionStrategy.COMPOSITE.value == "composite"

    def test_custom_thresholds(self):
        """Test custom threshold values."""
        config = ResolutionConfig(
            fuzzy_threshold=0.9,
            semantic_threshold=0.75,
        )

        assert config.fuzzy_threshold == 0.9
        assert config.semantic_threshold == 0.75


class TestERKGConfig:
    """Tests for main ERKG configuration."""

    def test_default_nested_configs(self):
        """Test that nested configs have defaults."""
        config = ERKGConfig()

        assert config.neo4j is not None
        assert config.gliner2 is not None
        assert config.resolution is not None
        assert config.extraction is not None

    def test_custom_nested_configs(self):
        """Test custom nested configuration."""
        config = ERKGConfig(
            neo4j=Neo4jConfig(uri="bolt://custom:7687"),
            gliner2=GLiNER2Config(confidence_threshold=0.7),
        )

        assert config.neo4j.uri == "bolt://custom:7687"
        assert config.gliner2.confidence_threshold == 0.7

    def test_from_env(self, monkeypatch):
        """Test loading configuration from environment."""
        # Note: This test would require setting env vars
        config = ERKGConfig.from_env()
        assert config is not None


class TestConfigValidation:
    """Tests for configuration validation."""

    def test_threshold_bounds(self):
        """Test that thresholds are validated."""
        # Valid thresholds
        config = ResolutionConfig(fuzzy_threshold=0.0)
        assert config.fuzzy_threshold == 0.0

        config = ResolutionConfig(fuzzy_threshold=1.0)
        assert config.fuzzy_threshold == 1.0

        # Invalid thresholds
        with pytest.raises(ValueError):
            ResolutionConfig(fuzzy_threshold=-0.1)

        with pytest.raises(ValueError):
            ResolutionConfig(fuzzy_threshold=1.1)

    def test_batch_size_positive(self):
        """Test that batch size must be positive."""
        config = GLiNER2Config(batch_size=1)
        assert config.batch_size == 1

        with pytest.raises(ValueError):
            GLiNER2Config(batch_size=0)
