"""Tests for evaluation metrics."""

import pytest

from erkg.evaluation.resolution_metrics import (
    ClusteringMetrics,
    ResolutionMetrics,
    ResolutionMetricsCalculator,
)
from erkg.extraction.models import ExtractedEntity, Span
from erkg.resolution.base import ResolvedEntity

try:
    from erkg.evaluation.ner_metrics import (
        NERMetrics,
        NERMetricsCalculator,
        SimpleNERMetrics,
    )

    NERVALUATE_AVAILABLE = True
except ImportError:
    NERVALUATE_AVAILABLE = False
    from erkg.evaluation.ner_metrics import SimpleNERMetrics


class TestSimpleNERMetrics:
    """Tests for simple NER metrics (no nervaluate dependency)."""

    def test_perfect_match(self):
        """Test metrics with perfect predictions."""
        true_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]
        pred_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]

        metrics = SimpleNERMetrics.calculate(true_entities, pred_entities)

        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0

    def test_no_matches(self):
        """Test metrics with no correct predictions."""
        true_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
        ]
        pred_entities = [
            ExtractedEntity(text="Microsoft", entity_type="company"),
        ]

        metrics = SimpleNERMetrics.calculate(true_entities, pred_entities)

        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 0.0
        assert metrics["f1"] == 0.0

    def test_partial_match(self):
        """Test metrics with partial matches."""
        true_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]
        pred_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Microsoft", entity_type="company"),
        ]

        metrics = SimpleNERMetrics.calculate(true_entities, pred_entities)

        assert metrics["precision"] == 0.5
        assert metrics["recall"] == 0.5
        assert metrics["f1"] == 0.5

    def test_empty_inputs(self):
        """Test metrics with empty inputs."""
        metrics = SimpleNERMetrics.calculate([], [])
        assert metrics["precision"] == 0.0
        assert metrics["recall"] == 0.0

    def test_per_type_metrics(self):
        """Test per-type metric calculation."""
        true_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Microsoft", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]
        pred_entities = [
            ExtractedEntity(text="Apple", entity_type="company"),
            ExtractedEntity(text="Tim Cook", entity_type="person"),
        ]

        per_type = SimpleNERMetrics.calculate_per_type(true_entities, pred_entities)

        assert "company" in per_type
        assert "person" in per_type
        assert per_type["company"]["precision"] == 1.0
        assert per_type["company"]["recall"] == 0.5
        assert per_type["person"]["f1"] == 1.0


@pytest.mark.skipif(not NERVALUATE_AVAILABLE, reason="nervaluate not installed")
class TestNERMetricsCalculator:
    """Tests for NER metrics using nervaluate."""

    def test_calculate_metrics(self):
        """Test calculating metrics from entities."""
        calculator = NERMetricsCalculator(["company", "person"])

        true_entities = [
            [
                ExtractedEntity(text="Apple", entity_type="company", span=Span(0, 5)),
                ExtractedEntity(text="Tim Cook", entity_type="person", span=Span(10, 18)),
            ]
        ]
        pred_entities = [
            [
                ExtractedEntity(text="Apple", entity_type="company", span=Span(0, 5)),
                ExtractedEntity(text="Tim Cook", entity_type="person", span=Span(10, 18)),
            ]
        ]

        metrics = calculator.calculate(true_entities, pred_entities)

        assert isinstance(metrics, NERMetrics)
        assert metrics.strict_f1 == 1.0

    def test_metrics_to_dict(self):
        """Test metrics conversion to dictionary."""
        metrics = NERMetrics(
            strict={"precision": 0.8, "recall": 0.7, "f1": 0.75},
            exact={"precision": 0.9, "recall": 0.8, "f1": 0.85},
            partial={"precision": 0.95, "recall": 0.9, "f1": 0.92},
            type_match={"precision": 0.85, "recall": 0.75, "f1": 0.80},
            per_entity_type={},
        )

        d = metrics.to_dict()
        assert "strict" in d
        assert d["strict"]["f1"] == 0.75


class TestResolutionMetricsCalculator:
    """Tests for entity resolution metrics."""

    def test_perfect_resolution(self):
        """Test metrics with perfect resolution."""
        calculator = ResolutionMetricsCalculator()

        resolved = [
            ResolvedEntity(
                canonical_name="Apple",
                entity_type="company",
                aliases={"Apple", "apple", "APPLE"},
                mention_count=3,
                confidence=0.9,
                source_entities=[],
            ),
        ]
        ground_truth = [{"Apple", "apple", "APPLE"}]

        metrics = calculator.calculate(resolved, ground_truth)

        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1 == 1.0
        assert metrics.cluster_purity == 1.0

    def test_split_cluster(self):
        """Test metrics when a cluster is incorrectly split."""
        calculator = ResolutionMetricsCalculator()

        # Ground truth: all three should be together
        ground_truth = [{"Apple", "apple", "APPLE"}]

        # Prediction: split into two clusters
        resolved = [
            ResolvedEntity(
                canonical_name="Apple",
                entity_type="company",
                aliases={"Apple"},
                mention_count=1,
                confidence=0.9,
                source_entities=[],
            ),
            ResolvedEntity(
                canonical_name="apple",
                entity_type="company",
                aliases={"apple", "APPLE"},
                mention_count=2,
                confidence=0.9,
                source_entities=[],
            ),
        ]

        metrics = calculator.calculate(resolved, ground_truth)

        # Should have some false negatives (missed pairs)
        assert metrics.recall < 1.0
        assert metrics.f1 < 1.0

    def test_merged_clusters(self):
        """Test metrics when clusters are incorrectly merged."""
        calculator = ResolutionMetricsCalculator()

        # Ground truth: separate clusters
        ground_truth = [{"Apple", "apple"}, {"Microsoft", "MSFT"}]

        # Prediction: all merged into one
        resolved = [
            ResolvedEntity(
                canonical_name="Apple",
                entity_type="company",
                aliases={"Apple", "apple", "Microsoft", "MSFT"},
                mention_count=4,
                confidence=0.9,
                source_entities=[],
            ),
        ]

        metrics = calculator.calculate(resolved, ground_truth)

        # Should have false positives (incorrect pairs)
        assert metrics.precision < 1.0
        assert metrics.cluster_purity < 1.0

    def test_empty_inputs(self):
        """Test with empty inputs."""
        calculator = ResolutionMetricsCalculator()
        metrics = calculator.calculate([], [])

        assert metrics.cluster_count == 0
        assert metrics.merge_rate == 0.0

    def test_metrics_summary(self):
        """Test metrics summary string."""
        metrics = ResolutionMetrics(
            precision=0.8,
            recall=0.75,
            f1=0.77,
            cluster_purity=0.9,
            cluster_count=5,
            merge_rate=2.5,
        )

        summary = metrics.summary()
        assert "Precision: 0.800" in summary
        assert "Recall: 0.750" in summary


class TestClusteringMetrics:
    """Tests for additional clustering metrics."""

    def test_rand_index_perfect(self):
        """Test Rand Index with perfect clustering."""
        pred = [0, 0, 1, 1]
        true = [0, 0, 1, 1]

        ri = ClusteringMetrics.rand_index(pred, true)
        assert ri == 1.0

    def test_rand_index_mismatch(self):
        """Test Rand Index with mismatched clustering."""
        pred = [0, 0, 0, 0]  # All same cluster
        true = [0, 0, 1, 1]  # Two clusters

        ri = ClusteringMetrics.rand_index(pred, true)
        assert ri < 1.0

    def test_rand_index_empty(self):
        """Test Rand Index with single element."""
        ri = ClusteringMetrics.rand_index([0], [0])
        assert ri == 1.0
