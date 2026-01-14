"""Configuration management for ERKG using Pydantic settings."""

from enum import Enum
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ResolutionStrategy(str, Enum):
    """Available entity resolution strategies."""

    EXACT = "exact"
    FUZZY = "fuzzy"
    SEMANTIC = "semantic"
    COMPOSITE = "composite"


class Neo4jConfig(BaseSettings):
    """Neo4j database connection configuration."""

    model_config = SettingsConfigDict(
        env_prefix="NEO4J_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    uri: str = Field(default="bolt://localhost:7687", description="Neo4j connection URI")
    username: str = Field(default="neo4j", description="Neo4j username")
    password: str = Field(default="", description="Neo4j password")
    database: str = Field(default="neo4j", description="Neo4j database name")


class GLiNER2Config(BaseSettings):
    """GLiNER2 model configuration."""

    model_config = SettingsConfigDict(
        env_prefix="GLINER2_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_name: str = Field(
        default="fastino/gliner2-base-v1",
        description="HuggingFace model name for GLiNER2",
    )
    use_api: bool = Field(
        default=False,
        description="Use GLiNER2 API instead of local model",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="API key for GLiNER2 API (PIONEER_API_KEY)",
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for extracted entities",
    )
    include_spans: bool = Field(
        default=True,
        description="Include character spans in extraction results",
    )
    include_confidence: bool = Field(
        default=True,
        description="Include confidence scores in extraction results",
    )
    batch_size: int = Field(
        default=8,
        ge=1,
        description="Batch size for batch extraction",
    )


class ResolutionConfig(BaseSettings):
    """Entity resolution configuration."""

    model_config = SettingsConfigDict(
        env_prefix="RESOLUTION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    strategy: ResolutionStrategy = Field(
        default=ResolutionStrategy.COMPOSITE,
        description="Entity resolution strategy to use",
    )
    fuzzy_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Similarity threshold for fuzzy matching",
    )
    semantic_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Similarity threshold for semantic matching",
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence transformer model for semantic matching",
    )


class ExtractionConfig(BaseSettings):
    """Extraction pipeline configuration."""

    model_config = SettingsConfigDict(
        env_prefix="EXTRACTION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for extracted entities",
    )


class ERKGConfig(BaseSettings):
    """Main configuration for Entity-Resolved Knowledge Graph Builder."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    gliner2: GLiNER2Config = Field(default_factory=GLiNER2Config)
    resolution: ResolutionConfig = Field(default_factory=ResolutionConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)

    @classmethod
    def from_env(cls) -> "ERKGConfig":
        """Create configuration from environment variables."""
        return cls(
            neo4j=Neo4jConfig(),
            gliner2=GLiNER2Config(),
            resolution=ResolutionConfig(),
            extraction=ExtractionConfig(),
        )
