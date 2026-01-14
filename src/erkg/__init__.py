"""
Entity-Resolved Knowledge Graph Builder (ERKG)

A Python library for building entity-resolved knowledge graphs using GLiNER2
for entity and relationship extraction with Neo4j for graph storage.
"""

from erkg.config import ERKGConfig
from erkg.pipeline.processor import KnowledgeGraphPipeline

__version__ = "0.1.0"
__all__ = ["ERKGConfig", "KnowledgeGraphPipeline", "__version__"]
