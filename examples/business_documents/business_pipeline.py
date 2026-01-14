#!/usr/bin/env python3
"""
Business Documents Knowledge Graph Example

This example demonstrates extracting business entities from corporate documents:
- Companies and executives
- Financial metrics and valuations
- Products and acquisitions
- Industry relationships

Usage:
    python -m examples.business_documents.business_pipeline
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from erkg.config import ERKGConfig
from erkg.extraction.schemas import BUSINESS_SCHEMA
from erkg.pipeline.processor import KnowledgeGraphPipeline
from examples.business_documents.sample_data import ALL_BUSINESS_DOCUMENTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_business_pipeline(write_to_graph: bool = False) -> None:
    """Run the business documents processing pipeline."""
    logger.info("=" * 60)
    logger.info("Business Documents Knowledge Graph Builder")
    logger.info("=" * 60)

    config = ERKGConfig()

    with KnowledgeGraphPipeline(config) as pipeline:
        pipeline.set_schema(BUSINESS_SCHEMA)

        if write_to_graph:
            pipeline.initialize_graph()

        logger.info(f"\nProcessing {len(ALL_BUSINESS_DOCUMENTS)} business documents...")

        results, global_entities = pipeline.process_with_cross_document_resolution(
            ALL_BUSINESS_DOCUMENTS,
            write_to_graph=write_to_graph,
        )

        # Print results
        print("\n" + "=" * 60)
        print("BUSINESS KNOWLEDGE GRAPH SUMMARY")
        print("=" * 60)

        total_extracted = sum(r.entities_extracted for r in results)
        print(f"\nTotal entities extracted: {total_extracted}")
        print(f"Unique entities after resolution: {len(global_entities)}")

        # Show companies
        print("\n--- Companies ---")
        companies = [e for e in global_entities if e.entity_type == "company"]
        for entity in sorted(companies, key=lambda e: -e.mention_count)[:15]:
            aliases = entity.aliases - {entity.canonical_name}
            alias_str = f" (aka: {', '.join(sorted(aliases))})" if aliases else ""
            print(f"  - {entity.canonical_name} [mentions: {entity.mention_count}]{alias_str}")

        # Show executives
        print("\n--- Executives ---")
        people = [e for e in global_entities if e.entity_type == "person"]
        for entity in sorted(people, key=lambda e: -e.mention_count)[:10]:
            print(f"  - {entity.canonical_name} [mentions: {entity.mention_count}]")

        # Show financial metrics
        print("\n--- Financial Metrics ---")
        metrics = [e for e in global_entities if e.entity_type == "financial_metric"]
        for entity in metrics[:10]:
            print(f"  - {entity.canonical_name}")

        # Show products
        print("\n--- Products ---")
        products = [e for e in global_entities if e.entity_type == "product"]
        for entity in products[:10]:
            print(f"  - {entity.canonical_name}")

        # Show sample relations
        print("\n--- Key Relations ---")
        all_relations = []
        for result in results:
            all_relations.extend(result.extraction_result.relations)

        for rel in all_relations[:15]:
            print(f"  {rel.head_entity.text} --[{rel.relation_type}]--> {rel.tail_entity.text}")

        if write_to_graph:
            print("\n--- Graph Statistics ---")
            stats = pipeline.get_graph_stats()
            print(f"Entities in graph: {stats['entity_count']}")
            print(f"Relations in graph: {stats['relation_count']}")


def main() -> None:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Process business documents and build a knowledge graph"
    )
    parser.add_argument(
        "--write-to-graph",
        action="store_true",
        help="Write results to Neo4j database",
    )

    args = parser.parse_args()

    try:
        run_business_pipeline(write_to_graph=args.write_to_graph)
    except ImportError as e:
        if "gliner2" in str(e):
            print(f"\nError: {e}")
            print("Install gliner2 to run: pip install gliner2")
        else:
            raise


if __name__ == "__main__":
    main()
