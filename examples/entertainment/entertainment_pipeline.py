#!/usr/bin/env python3
"""
Entertainment Knowledge Graph Example

This example demonstrates extracting entertainment entities from reviews:
- Actors, directors, and other creative talent
- Films and TV shows
- Studios and production companies
- Awards and nominations

Usage:
    python -m examples.entertainment.entertainment_pipeline
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from erkg.config import ERKGConfig
from erkg.extraction.schemas import ENTERTAINMENT_SCHEMA
from erkg.pipeline.processor import KnowledgeGraphPipeline
from examples.entertainment.sample_data import ALL_ENTERTAINMENT_DATA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_entertainment_pipeline(write_to_graph: bool = False) -> None:
    """Run the entertainment processing pipeline."""
    logger.info("=" * 60)
    logger.info("Entertainment Knowledge Graph Builder")
    logger.info("=" * 60)

    config = ERKGConfig()

    with KnowledgeGraphPipeline(config) as pipeline:
        pipeline.set_schema(ENTERTAINMENT_SCHEMA)

        if write_to_graph:
            pipeline.initialize_graph()

        logger.info(f"\nProcessing {len(ALL_ENTERTAINMENT_DATA)} entertainment documents...")

        results, global_entities = pipeline.process_with_cross_document_resolution(
            ALL_ENTERTAINMENT_DATA,
            write_to_graph=write_to_graph,
        )

        # Print results
        print("\n" + "=" * 60)
        print("ENTERTAINMENT KNOWLEDGE GRAPH SUMMARY")
        print("=" * 60)

        total_extracted = sum(r.entities_extracted for r in results)
        print(f"\nTotal entities extracted: {total_extracted}")
        print(f"Unique entities after resolution: {len(global_entities)}")

        # Show films
        print("\n--- Films & Shows ---")
        films = [e for e in global_entities if e.entity_type in ("film", "tv_show")]
        for entity in sorted(films, key=lambda e: -e.mention_count)[:15]:
            print(
                f"  - {entity.canonical_name} ({entity.entity_type}) [mentions: {entity.mention_count}]"
            )

        # Show actors
        print("\n--- Actors ---")
        actors = [e for e in global_entities if e.entity_type == "actor"]
        for entity in sorted(actors, key=lambda e: -e.mention_count)[:15]:
            print(f"  - {entity.canonical_name} [mentions: {entity.mention_count}]")

        # Show directors
        print("\n--- Directors ---")
        directors = [e for e in global_entities if e.entity_type == "director"]
        for entity in sorted(directors, key=lambda e: -e.mention_count)[:10]:
            print(f"  - {entity.canonical_name} [mentions: {entity.mention_count}]")

        # Show studios
        print("\n--- Studios ---")
        studios = [e for e in global_entities if e.entity_type == "studio"]
        for entity in sorted(studios, key=lambda e: -e.mention_count)[:10]:
            print(f"  - {entity.canonical_name}")

        # Show awards
        print("\n--- Awards ---")
        awards = [e for e in global_entities if e.entity_type == "award"]
        for entity in awards[:10]:
            print(f"  - {entity.canonical_name}")

        # Show sample relations
        print("\n--- Key Relations ---")
        all_relations = []
        for result in results:
            all_relations.extend(result.extraction_result.relations)

        for rel in all_relations[:15]:
            print(f"  {rel.head_entity.text} --[{rel.relation_type}]--> {rel.tail_entity.text}")

        if len(all_relations) > 15:
            print(f"  ... and {len(all_relations) - 15} more relations")


def main() -> None:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process entertainment content and build a knowledge graph"
    )
    parser.add_argument(
        "--write-to-graph",
        action="store_true",
        help="Write results to Neo4j database",
    )

    args = parser.parse_args()

    try:
        run_entertainment_pipeline(write_to_graph=args.write_to_graph)
    except ImportError as e:
        if "gliner2" in str(e):
            print(f"\nError: {e}")
            print("Install gliner2 to run: pip install gliner2")
        else:
            raise


if __name__ == "__main__":
    main()
