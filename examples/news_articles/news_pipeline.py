#!/usr/bin/env python3
"""
News Articles Knowledge Graph Example

This example demonstrates how to:
1. Extract entities (people, organizations, locations) from news articles
2. Resolve duplicate entities across articles
3. Build a knowledge graph in Neo4j
4. Query the resulting graph

Usage:
    python -m examples.news_articles.news_pipeline

Requirements:
    - Neo4j database running (or set NEO4J_URI, NEO4J_PASSWORD env vars)
    - gliner2 package installed
"""

import logging
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from erkg.config import ERKGConfig
from erkg.extraction.schemas import NEWS_SCHEMA
from erkg.pipeline.processor import KnowledgeGraphPipeline
from examples.news_articles.sample_data import TECH_NEWS_ARTICLES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_news_pipeline(write_to_graph: bool = False) -> None:
    """Run the news article processing pipeline.

    Args:
        write_to_graph: If True, write results to Neo4j.
    """
    logger.info("=" * 60)
    logger.info("News Articles Knowledge Graph Builder")
    logger.info("=" * 60)

    # Create configuration
    config = ERKGConfig()

    # Use the pipeline
    with KnowledgeGraphPipeline(config) as pipeline:
        # Set up for news domain
        pipeline.set_schema(NEWS_SCHEMA)

        # Initialize graph if writing
        if write_to_graph:
            pipeline.initialize_graph()

        # Process articles with cross-document resolution
        logger.info(f"\nProcessing {len(TECH_NEWS_ARTICLES)} tech news articles...")

        results, global_entities = pipeline.process_with_cross_document_resolution(
            TECH_NEWS_ARTICLES,
            write_to_graph=write_to_graph,
        )

        # Print summary
        print("\n" + "=" * 60)
        print("EXTRACTION RESULTS")
        print("=" * 60)

        for i, result in enumerate(results):
            print(f"\n--- Article {i + 1} ---")
            print(f"Text preview: {result.source_text[:100].strip()}...")
            print(f"Entities extracted: {result.entities_extracted}")
            print(f"Relations extracted: {result.relations_extracted}")

            # Show extracted entities
            if result.extraction_result.entities:
                print("\nEntities:")
                for entity in result.extraction_result.entities[:5]:
                    print(f"  - {entity.text} ({entity.entity_type}) [{entity.confidence:.2f}]")
                if len(result.extraction_result.entities) > 5:
                    print(f"  ... and {len(result.extraction_result.entities) - 5} more")

            # Show extracted relations
            if result.extraction_result.relations:
                print("\nRelations:")
                for rel in result.extraction_result.relations[:3]:
                    print(
                        f"  - {rel.head_entity.text} --[{rel.relation_type}]--> {rel.tail_entity.text}"
                    )
                if len(result.extraction_result.relations) > 3:
                    print(f"  ... and {len(result.extraction_result.relations) - 3} more")

        # Print global resolution summary
        print("\n" + "=" * 60)
        print("ENTITY RESOLUTION SUMMARY")
        print("=" * 60)

        total_extracted = sum(r.entities_extracted for r in results)
        print(f"\nTotal entities extracted: {total_extracted}")
        print(f"Unique entities after resolution: {len(global_entities)}")
        print(f"Entities merged: {total_extracted - len(global_entities)}")

        # Group by type
        by_type: dict[str, list] = {}
        for entity in global_entities:
            if entity.entity_type not in by_type:
                by_type[entity.entity_type] = []
            by_type[entity.entity_type].append(entity)

        print("\n--- Resolved Entities by Type ---")
        for entity_type, entities in sorted(by_type.items()):
            print(f"\n{entity_type.upper()} ({len(entities)}):")
            for entity in sorted(entities, key=lambda e: -e.mention_count)[:10]:
                aliases = ", ".join(sorted(entity.aliases - {entity.canonical_name}))
                alias_str = f" (aliases: {aliases})" if aliases else ""
                print(f"  - {entity.canonical_name} [mentions: {entity.mention_count}]{alias_str}")
            if len(entities) > 10:
                print(f"  ... and {len(entities) - 10} more")

        # Graph statistics
        if write_to_graph:
            print("\n" + "=" * 60)
            print("GRAPH STATISTICS")
            print("=" * 60)

            stats = pipeline.get_graph_stats()
            print(f"\nTotal entities in graph: {stats['entity_count']}")
            print(f"Total relations in graph: {stats['relation_count']}")
            print(f"Entity types: {', '.join(stats['entity_types'])}")
            print(f"Relation types: {', '.join(stats['relation_types'])}")

            # Query example
            print("\n--- Most Connected Entities ---")
            top_entities = pipeline.graph_reader.get_most_connected_entities(5)
            for entity in top_entities:
                print(
                    f"  - {entity['name']} ({entity['type']}): {entity.get('relationship_count', 0)} connections"
                )


def run_demo_without_gliner() -> None:
    """Run a demo that shows the structure without requiring GLiNER2."""
    print("=" * 60)
    print("News Articles Knowledge Graph Demo (Mock Mode)")
    print("=" * 60)
    print("\nThis demo shows the expected output structure.")
    print("Install gliner2 to run with actual extraction.\n")

    from erkg.config import ResolutionConfig
    from erkg.extraction.models import ExtractedEntity, ExtractedRelation, Span
    from erkg.resolution.composite import CompositeResolver

    # Create mock entities as if extracted from articles
    mock_entities = [
        ExtractedEntity("Tim Cook", "person", 0.95, Span(0, 8)),
        ExtractedEntity("Apple", "organization", 0.98, Span(10, 15)),
        ExtractedEntity("Timothy Cook", "person", 0.88, Span(0, 12)),  # Variant
        ExtractedEntity("Cupertino", "location", 0.92, Span(50, 59)),
        ExtractedEntity("Satya Nadella", "person", 0.96, Span(0, 13)),
        ExtractedEntity("Microsoft", "organization", 0.97, Span(20, 29)),
        ExtractedEntity("Seattle", "location", 0.91, Span(60, 67)),
        ExtractedEntity("Elon Musk", "person", 0.94, Span(0, 9)),
        ExtractedEntity("Tesla", "organization", 0.96, Span(15, 20)),
        ExtractedEntity("Austin", "location", 0.89, Span(50, 56)),
        ExtractedEntity("Apple Inc", "organization", 0.93, Span(10, 19)),  # Variant
        ExtractedEntity("MSFT", "organization", 0.85, Span(20, 24)),  # Variant
    ]

    # Demonstrate resolution
    resolver = CompositeResolver(ResolutionConfig())
    resolved = resolver.resolve(mock_entities)

    print(f"Input entities: {len(mock_entities)}")
    print(f"After resolution: {len(resolved)}")
    print("\nResolved entities:")

    for entity in sorted(resolved, key=lambda e: -e.mention_count):
        aliases = entity.aliases - {entity.canonical_name}
        alias_str = f" (aliases: {', '.join(sorted(aliases))})" if aliases else ""
        print(f"  - {entity.canonical_name} ({entity.entity_type}){alias_str}")


def main() -> None:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process news articles and build a knowledge graph"
    )
    parser.add_argument(
        "--write-to-graph",
        action="store_true",
        help="Write results to Neo4j database",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode without requiring GLiNER2",
    )

    args = parser.parse_args()

    if args.demo:
        run_demo_without_gliner()
    else:
        try:
            run_news_pipeline(write_to_graph=args.write_to_graph)
        except ImportError as e:
            if "gliner2" in str(e):
                print(f"\nError: {e}")
                print("\nTo run the full pipeline, install gliner2:")
                print("  pip install gliner2")
                print("\nOr run the demo mode:")
                print("  python -m examples.news_articles.news_pipeline --demo")
            else:
                raise


if __name__ == "__main__":
    main()
