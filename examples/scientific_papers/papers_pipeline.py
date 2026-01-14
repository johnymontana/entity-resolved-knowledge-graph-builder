#!/usr/bin/env python3
"""
Scientific Papers Knowledge Graph Example

This example demonstrates extracting research entities from paper abstracts:
- Authors and institutions
- Methods and models
- Datasets and benchmarks
- Performance metrics

Usage:
    python -m examples.scientific_papers.papers_pipeline
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from erkg.config import ERKGConfig
from erkg.extraction.schemas import SCIENTIFIC_SCHEMA
from erkg.pipeline.processor import KnowledgeGraphPipeline
from examples.scientific_papers.sample_data import ALL_PAPER_ABSTRACTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_papers_pipeline(write_to_graph: bool = False) -> None:
    """Run the scientific papers processing pipeline."""
    logger.info("=" * 60)
    logger.info("Scientific Papers Knowledge Graph Builder")
    logger.info("=" * 60)

    config = ERKGConfig()

    with KnowledgeGraphPipeline(config) as pipeline:
        pipeline.set_schema(SCIENTIFIC_SCHEMA)

        if write_to_graph:
            pipeline.initialize_graph()

        logger.info(f"\nProcessing {len(ALL_PAPER_ABSTRACTS)} paper abstracts...")

        results, global_entities = pipeline.process_with_cross_document_resolution(
            ALL_PAPER_ABSTRACTS,
            write_to_graph=write_to_graph,
        )

        # Print results
        print("\n" + "=" * 60)
        print("RESEARCH KNOWLEDGE GRAPH SUMMARY")
        print("=" * 60)

        # Count by type
        type_counts: dict[str, int] = {}
        for entity in global_entities:
            type_counts[entity.entity_type] = type_counts.get(entity.entity_type, 0) + 1

        print("\n--- Entity Distribution ---")
        for entity_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  {entity_type}: {count}")

        # Show key entities
        print("\n--- Key Methods/Models ---")
        methods = [e for e in global_entities if e.entity_type in ("method", "tool")]
        for entity in sorted(methods, key=lambda e: -e.mention_count)[:10]:
            print(f"  - {entity.canonical_name} (mentions: {entity.mention_count})")

        print("\n--- Institutions ---")
        institutions = [e for e in global_entities if e.entity_type == "institution"]
        for entity in sorted(institutions, key=lambda e: -e.mention_count)[:10]:
            print(f"  - {entity.canonical_name}")

        print("\n--- Datasets/Benchmarks ---")
        datasets = [e for e in global_entities if e.entity_type in ("dataset", "metric")]
        for entity in sorted(datasets, key=lambda e: -e.mention_count)[:10]:
            print(f"  - {entity.canonical_name}")

        # Show sample relations
        print("\n--- Sample Relations ---")
        all_relations = []
        for result in results:
            all_relations.extend(result.extraction_result.relations)

        for rel in all_relations[:10]:
            print(f"  {rel.head_entity.text} --[{rel.relation_type}]--> {rel.tail_entity.text}")

        if len(all_relations) > 10:
            print(f"  ... and {len(all_relations) - 10} more relations")


def main() -> None:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process scientific papers and build a knowledge graph"
    )
    parser.add_argument(
        "--write-to-graph",
        action="store_true",
        help="Write results to Neo4j database",
    )

    args = parser.parse_args()

    try:
        run_papers_pipeline(write_to_graph=args.write_to_graph)
    except ImportError as e:
        if "gliner2" in str(e):
            print(f"\nError: {e}")
            print("Install gliner2 to run: pip install gliner2")
        else:
            raise


if __name__ == "__main__":
    main()
