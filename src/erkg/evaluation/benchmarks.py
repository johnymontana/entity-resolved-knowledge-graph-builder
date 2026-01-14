"""Benchmark runner for evaluating the knowledge graph pipeline."""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from erkg.evaluation.ner_metrics import NERMetrics, NERMetricsCalculator
from erkg.evaluation.resolution_metrics import (
    ResolutionMetrics,
    ResolutionMetricsCalculator,
)
from erkg.extraction.models import ExtractedEntity, Span
from erkg.extraction.schemas import DomainSchema
from erkg.pipeline.processor import KnowledgeGraphPipeline

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Results from running a benchmark.

    Attributes:
        dataset_name: Name of the benchmark dataset.
        ner_metrics: NER evaluation metrics.
        resolution_metrics: Entity resolution metrics.
        processing_time_seconds: Total processing time.
        documents_processed: Number of documents.
        entities_extracted: Total entities extracted.
        entities_resolved: Entities after resolution.
        relations_extracted: Total relations extracted.
    """

    dataset_name: str
    ner_metrics: Optional[NERMetrics]
    resolution_metrics: Optional[ResolutionMetrics]
    processing_time_seconds: float
    documents_processed: int
    entities_extracted: int
    entities_resolved: int
    relations_extracted: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "dataset_name": self.dataset_name,
            "ner_metrics": self.ner_metrics.to_dict() if self.ner_metrics else None,
            "resolution_metrics": (
                self.resolution_metrics.to_dict() if self.resolution_metrics else None
            ),
            "processing_time_seconds": self.processing_time_seconds,
            "documents_processed": self.documents_processed,
            "entities_extracted": self.entities_extracted,
            "entities_resolved": self.entities_resolved,
            "relations_extracted": self.relations_extracted,
            "metadata": self.metadata,
        }

    def summary(self) -> str:
        """Get human-readable summary."""
        lines = [
            f"Benchmark: {self.dataset_name}",
            f"Documents: {self.documents_processed}",
            f"Processing time: {self.processing_time_seconds:.2f}s",
            f"Entities: {self.entities_extracted} extracted → {self.entities_resolved} resolved",
            f"Relations: {self.relations_extracted}",
        ]

        if self.ner_metrics:
            lines.append(f"NER F1 (strict): {self.ner_metrics.strict_f1:.3f}")

        if self.resolution_metrics:
            lines.append(f"Resolution F1: {self.resolution_metrics.f1:.3f}")

        return "\n".join(lines)


@dataclass
class BenchmarkDataset:
    """A dataset for benchmarking.

    Attributes:
        name: Dataset name.
        texts: List of input texts.
        ner_annotations: Optional NER ground truth annotations.
        resolution_clusters: Optional entity resolution ground truth.
    """

    name: str
    texts: List[str]
    ner_annotations: Optional[List[List[Dict[str, Any]]]] = None
    resolution_clusters: Optional[List[set]] = None

    @classmethod
    def from_json(cls, path: Path) -> "BenchmarkDataset":
        """Load dataset from JSON file.

        Expected format:
        {
            "name": "dataset_name",
            "documents": [
                {
                    "text": "...",
                    "entities": [{"label": "person", "start": 0, "end": 5, "text": "..."}],
                }
            ],
            "resolution_clusters": [["mention1", "mention2"], ...]
        }
        """
        with open(path) as f:
            data = json.load(f)

        texts = [doc["text"] for doc in data["documents"]]
        ner_annotations = [doc.get("entities", []) for doc in data["documents"]]
        resolution_clusters = [set(cluster) for cluster in data.get("resolution_clusters", [])]

        return cls(
            name=data.get("name", path.stem),
            texts=texts,
            ner_annotations=ner_annotations if any(ner_annotations) else None,
            resolution_clusters=resolution_clusters if resolution_clusters else None,
        )


class BenchmarkRunner:
    """Run benchmarks on annotated datasets.

    Example:
        >>> runner = BenchmarkRunner(pipeline)
        >>> result = runner.run_ner_benchmark(
        ...     "conll2003",
        ...     texts,
        ...     annotations,
        ...     NEWS_SCHEMA,
        ... )
        >>> print(result.summary())
    """

    def __init__(
        self,
        pipeline: KnowledgeGraphPipeline,
        output_dir: Optional[Path] = None,
    ):
        """Initialize the runner.

        Args:
            pipeline: Knowledge graph pipeline to benchmark.
            output_dir: Directory to save results.
        """
        self.pipeline = pipeline
        self.output_dir = output_dir or Path("benchmark_results")

    def run_ner_benchmark(
        self,
        dataset_name: str,
        texts: List[str],
        annotations: List[List[Dict[str, Any]]],
        schema: DomainSchema,
    ) -> BenchmarkResult:
        """Run NER benchmark on annotated data.

        Args:
            dataset_name: Name of the benchmark dataset.
            texts: List of input texts.
            annotations: Ground truth annotations in format:
                [{"label": "person", "start": 0, "end": 5, "text": "..."}]
            schema: Domain schema for extraction.

        Returns:
            BenchmarkResult with NER metrics.
        """
        self.pipeline.set_schema(schema)

        start_time = time.time()

        # Process all texts
        results = []
        for text in texts:
            result = self.pipeline.process_text(text, write_to_graph=False)
            results.append(result)

        processing_time = time.time() - start_time

        # Prepare data for evaluation
        pred_entities = [r.extraction_result.entities for r in results]

        # Convert annotations to ExtractedEntity format
        true_entities = [
            [
                ExtractedEntity(
                    text=ann.get("text", ""),
                    entity_type=ann["label"],
                    span=Span(ann["start"], ann["end"]),
                )
                for ann in doc_annotations
            ]
            for doc_annotations in annotations
        ]

        # Calculate NER metrics
        try:
            ner_calculator = NERMetricsCalculator(list(schema.entity_types.keys()))
            ner_metrics = ner_calculator.calculate(true_entities, pred_entities)
        except ImportError:
            logger.warning("nervaluate not available, skipping NER metrics")
            ner_metrics = None

        # Aggregate stats
        total_extracted = sum(len(r.extraction_result.entities) for r in results)
        total_resolved = sum(len(r.resolved_entities) for r in results)
        total_relations = sum(len(r.extraction_result.relations) for r in results)

        benchmark_result = BenchmarkResult(
            dataset_name=dataset_name,
            ner_metrics=ner_metrics,
            resolution_metrics=None,
            processing_time_seconds=processing_time,
            documents_processed=len(texts),
            entities_extracted=total_extracted,
            entities_resolved=total_resolved,
            relations_extracted=total_relations,
        )

        self._save_result(benchmark_result)
        return benchmark_result

    def run_resolution_benchmark(
        self,
        dataset_name: str,
        texts: List[str],
        ground_truth_clusters: List[set],
        schema: DomainSchema,
    ) -> BenchmarkResult:
        """Run entity resolution benchmark.

        Args:
            dataset_name: Name of the benchmark dataset.
            texts: List of input texts.
            ground_truth_clusters: Ground truth entity clusters.
            schema: Domain schema for extraction.

        Returns:
            BenchmarkResult with resolution metrics.
        """
        self.pipeline.set_schema(schema)

        start_time = time.time()

        # Process with cross-document resolution
        results, global_resolved = self.pipeline.process_with_cross_document_resolution(
            texts, write_to_graph=False
        )

        processing_time = time.time() - start_time

        # Calculate resolution metrics
        calculator = ResolutionMetricsCalculator()
        resolution_metrics = calculator.calculate(global_resolved, ground_truth_clusters)

        # Aggregate stats
        total_extracted = sum(len(r.extraction_result.entities) for r in results)
        total_relations = sum(len(r.extraction_result.relations) for r in results)

        benchmark_result = BenchmarkResult(
            dataset_name=dataset_name,
            ner_metrics=None,
            resolution_metrics=resolution_metrics,
            processing_time_seconds=processing_time,
            documents_processed=len(texts),
            entities_extracted=total_extracted,
            entities_resolved=len(global_resolved),
            relations_extracted=total_relations,
        )

        self._save_result(benchmark_result)
        return benchmark_result

    def run_full_benchmark(
        self,
        dataset: BenchmarkDataset,
        schema: DomainSchema,
    ) -> BenchmarkResult:
        """Run full benchmark with both NER and resolution metrics.

        Args:
            dataset: Benchmark dataset with annotations.
            schema: Domain schema for extraction.

        Returns:
            BenchmarkResult with all available metrics.
        """
        self.pipeline.set_schema(schema)

        start_time = time.time()

        # Process with cross-document resolution
        results, global_resolved = self.pipeline.process_with_cross_document_resolution(
            dataset.texts, write_to_graph=False
        )

        processing_time = time.time() - start_time

        # NER metrics
        ner_metrics = None
        if dataset.ner_annotations:
            pred_entities = [r.extraction_result.entities for r in results]
            true_entities = [
                [
                    ExtractedEntity(
                        text=ann.get("text", ""),
                        entity_type=ann["label"],
                        span=Span(ann["start"], ann["end"]),
                    )
                    for ann in doc_annotations
                ]
                for doc_annotations in dataset.ner_annotations
            ]

            try:
                calculator = NERMetricsCalculator(list(schema.entity_types.keys()))
                ner_metrics = calculator.calculate(true_entities, pred_entities)
            except ImportError:
                pass

        # Resolution metrics
        resolution_metrics = None
        if dataset.resolution_clusters:
            calculator = ResolutionMetricsCalculator()
            resolution_metrics = calculator.calculate(global_resolved, dataset.resolution_clusters)

        # Aggregate
        total_extracted = sum(len(r.extraction_result.entities) for r in results)
        total_relations = sum(len(r.extraction_result.relations) for r in results)

        benchmark_result = BenchmarkResult(
            dataset_name=dataset.name,
            ner_metrics=ner_metrics,
            resolution_metrics=resolution_metrics,
            processing_time_seconds=processing_time,
            documents_processed=len(dataset.texts),
            entities_extracted=total_extracted,
            entities_resolved=len(global_resolved),
            relations_extracted=total_relations,
        )

        self._save_result(benchmark_result)
        return benchmark_result

    def _save_result(self, result: BenchmarkResult) -> None:
        """Save benchmark result to file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"{result.dataset_name}_{timestamp}.json"

        with open(output_file, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        logger.info(f"Saved benchmark results to {output_file}")

    def compare_results(
        self,
        results: List[BenchmarkResult],
    ) -> Dict[str, Any]:
        """Compare multiple benchmark results.

        Args:
            results: List of benchmark results to compare.

        Returns:
            Comparison summary.
        """
        comparison = {
            "datasets": [r.dataset_name for r in results],
            "processing_times": [r.processing_time_seconds for r in results],
        }

        # NER comparison
        ner_f1_scores = []
        for r in results:
            if r.ner_metrics:
                ner_f1_scores.append(r.ner_metrics.strict_f1)
            else:
                ner_f1_scores.append(None)
        comparison["ner_f1_scores"] = ner_f1_scores

        # Resolution comparison
        resolution_f1_scores = []
        for r in results:
            if r.resolution_metrics:
                resolution_f1_scores.append(r.resolution_metrics.f1)
            else:
                resolution_f1_scores.append(None)
        comparison["resolution_f1_scores"] = resolution_f1_scores

        return comparison
