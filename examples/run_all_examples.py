#!/usr/bin/env python3
"""
Run all domain examples to demonstrate the ERKG pipeline.

Usage:
    python examples/run_all_examples.py
    python examples/run_all_examples.py --write-to-graph
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run all example pipelines."""
    parser = argparse.ArgumentParser(description="Run all ERKG domain examples")
    parser.add_argument(
        "--write-to-graph",
        action="store_true",
        help="Write results to Neo4j database",
    )
    parser.add_argument(
        "--domain",
        choices=["news", "scientific", "business", "entertainment", "all"],
        default="all",
        help="Which domain to run (default: all)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("ENTITY-RESOLVED KNOWLEDGE GRAPH BUILDER - EXAMPLES")
    print("=" * 70)

    try:
        if args.domain in ("news", "all"):
            print("\n" + "-" * 70)
            print("DOMAIN: News Articles")
            print("-" * 70)
            from examples.news_articles.news_pipeline import run_news_pipeline

            run_news_pipeline(write_to_graph=args.write_to_graph)

        if args.domain in ("scientific", "all"):
            print("\n" + "-" * 70)
            print("DOMAIN: Scientific Papers")
            print("-" * 70)
            from examples.scientific_papers.papers_pipeline import run_papers_pipeline

            run_papers_pipeline(write_to_graph=args.write_to_graph)

        if args.domain in ("business", "all"):
            print("\n" + "-" * 70)
            print("DOMAIN: Business Documents")
            print("-" * 70)
            from examples.business_documents.business_pipeline import run_business_pipeline

            run_business_pipeline(write_to_graph=args.write_to_graph)

        if args.domain in ("entertainment", "all"):
            print("\n" + "-" * 70)
            print("DOMAIN: Entertainment")
            print("-" * 70)
            from examples.entertainment.entertainment_pipeline import run_entertainment_pipeline

            run_entertainment_pipeline(write_to_graph=args.write_to_graph)

        print("\n" + "=" * 70)
        print("All examples completed successfully!")
        print("=" * 70)

    except ImportError as e:
        if "gliner2" in str(e):
            print(f"\nError: {e}")
            print("\nTo run the examples, install gliner2:")
            print("  pip install gliner2")
            print("\nOr run the news example in demo mode:")
            print("  python -m examples.news_articles.news_pipeline --demo")
        else:
            raise


if __name__ == "__main__":
    main()
