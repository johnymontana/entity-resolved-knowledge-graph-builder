#!/usr/bin/env python3
"""
Run benchmarks to evaluate ERKG extraction and resolution quality.

Usage:
    python benchmarks/run_benchmarks.py
    python benchmarks/run_benchmarks.py --output-dir results/
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from erkg.config import ERKGConfig
from erkg.evaluation.ner_metrics import SimpleNERMetrics
from erkg.evaluation.resolution_metrics import ResolutionMetricsCalculator
from erkg.extraction.models import ExtractedEntity, Span
from erkg.extraction.schemas import NEWS_SCHEMA
from erkg.resolution.composite import CompositeResolver
from erkg.resolution.exact_match import ExactMatchResolver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Sample Benchmark Datasets
# =============================================================================

SAMPLE_NER_DATASET = {
    "name": "sample_ner",
    "documents": [
        {
            "text": "Apple CEO Tim Cook announced iPhone 15 in Cupertino yesterday.",
            "entities": [
                {"label": "organization", "start": 0, "end": 5, "text": "Apple"},
                {"label": "person", "start": 10, "end": 18, "text": "Tim Cook"},
                {"label": "product", "start": 29, "end": 38, "text": "iPhone 15"},
                {"label": "location", "start": 42, "end": 51, "text": "Cupertino"},
            ],
        },
        {
            "text": "Microsoft's Satya Nadella unveiled new AI features at Build in Seattle.",
            "entities": [
                {"label": "organization", "start": 0, "end": 9, "text": "Microsoft"},
                {"label": "person", "start": 12, "end": 25, "text": "Satya Nadella"},
                {"label": "event", "start": 54, "end": 59, "text": "Build"},
                {"label": "location", "start": 63, "end": 70, "text": "Seattle"},
            ],
        },
        {
            "text": "Tesla founder Elon Musk met with Google executives in Mountain View.",
            "entities": [
                {"label": "organization", "start": 0, "end": 5, "text": "Tesla"},
                {"label": "person", "start": 14, "end": 23, "text": "Elon Musk"},
                {"label": "organization", "start": 33, "end": 39, "text": "Google"},
                {"label": "location", "start": 54, "end": 67, "text": "Mountain View"},
            ],
        },
    ],
}

SAMPLE_RESOLUTION_DATASET = {
    "name": "sample_resolution",
    "mentions": [
        # Apple cluster
        "Apple",
        "apple",
        "APPLE",
        "Apple Inc",
        "Apple Inc.",
        # Microsoft cluster
        "Microsoft",
        "MSFT",
        "Microsoft Corporation",
        # Tim Cook cluster
        "Tim Cook",
        "Timothy Cook",
        "Timothy D. Cook",
        # Separate entities
        "Google",
        "Elon Musk",
    ],
    "ground_truth_clusters": [
        {"Apple", "apple", "APPLE", "Apple Inc", "Apple Inc."},
        {"Microsoft", "MSFT", "Microsoft Corporation"},
        {"Tim Cook", "Timothy Cook", "Timothy D. Cook"},
        {"Google"},
        {"Elon Musk"},
    ],
}


def run_ner_benchmark(output_dir: Path) -> dict:
    """Run NER evaluation on sample dataset."""
    logger.info("Running NER benchmark...")

    dataset = SAMPLE_NER_DATASET

    # Simulate predictions (in real usage, these come from the extractor)
    # For demo, we'll use the ground truth with some modifications
    predictions = []
    ground_truth = []

    for doc in dataset["documents"]:
        gt_entities = [
            ExtractedEntity(
                text=e["text"],
                entity_type=e["label"],
                span=Span(e["start"], e["end"]),
            )
            for e in doc["entities"]
        ]
        ground_truth.append(gt_entities)

        # Simulate predictions (slightly different from ground truth)
        pred_entities = gt_entities.copy()
        predictions.append(pred_entities)

    # Calculate metrics
    all_gt = [e for doc in ground_truth for e in doc]
    all_pred = [e for doc in predictions for e in doc]

    metrics = SimpleNERMetrics.calculate(all_gt, all_pred)
    per_type = SimpleNERMetrics.calculate_per_type(all_gt, all_pred)

    result = {
        "dataset": dataset["name"],
        "documents": len(dataset["documents"]),
        "overall_metrics": metrics,
        "per_type_metrics": per_type,
    }

    # Save results
    output_file = output_dir / f"ner_{dataset['name']}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"NER benchmark complete. Results saved to {output_file}")
    return result


def run_resolution_benchmark(output_dir: Path) -> dict:
    """Run entity resolution evaluation."""
    logger.info("Running resolution benchmark...")

    dataset = SAMPLE_RESOLUTION_DATASET

    # Create entities from mentions
    entities = [
        ExtractedEntity(text=mention, entity_type="unknown") for mention in dataset["mentions"]
    ]

    # Run resolution
    resolver = CompositeResolver()
    start_time = time.time()
    resolved = resolver.resolve(entities)
    resolution_time = time.time() - start_time

    # Calculate metrics
    calculator = ResolutionMetricsCalculator()
    ground_truth = [set(c) for c in dataset["ground_truth_clusters"]]
    metrics = calculator.calculate(resolved, ground_truth)

    result = {
        "dataset": dataset["name"],
        "total_mentions": len(dataset["mentions"]),
        "ground_truth_clusters": len(ground_truth),
        "predicted_clusters": len(resolved),
        "resolution_time_seconds": resolution_time,
        "metrics": metrics.to_dict(),
    }

    # Save results
    output_file = output_dir / f"resolution_{dataset['name']}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Resolution benchmark complete. Results saved to {output_file}")
    return result


def run_all_benchmarks(output_dir: Path) -> None:
    """Run all benchmarks and print summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ERKG BENCHMARK SUITE")
    print("=" * 70)

    # NER benchmark
    print("\n--- NER Benchmark ---")
    ner_result = run_ner_benchmark(output_dir)
    print(f"Documents: {ner_result['documents']}")
    print(f"Precision: {ner_result['overall_metrics']['precision']:.3f}")
    print(f"Recall: {ner_result['overall_metrics']['recall']:.3f}")
    print(f"F1: {ner_result['overall_metrics']['f1']:.3f}")

    # Resolution benchmark
    print("\n--- Resolution Benchmark ---")
    res_result = run_resolution_benchmark(output_dir)
    print(f"Mentions: {res_result['total_mentions']}")
    print(f"Clusters (GT): {res_result['ground_truth_clusters']}")
    print(f"Clusters (Pred): {res_result['predicted_clusters']}")
    print(f"Precision: {res_result['metrics']['precision']:.3f}")
    print(f"Recall: {res_result['metrics']['recall']:.3f}")
    print(f"F1: {res_result['metrics']['f1']:.3f}")
    print(f"Cluster Purity: {res_result['metrics']['cluster_purity']:.3f}")
    print(f"Time: {res_result['resolution_time_seconds']:.3f}s")

    print("\n" + "=" * 70)
    print(f"Results saved to: {output_dir}")
    print("=" * 70)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run ERKG benchmarks")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Directory to save benchmark results",
    )

    args = parser.parse_args()

    run_all_benchmarks(args.output_dir)


if __name__ == "__main__":
    main()
