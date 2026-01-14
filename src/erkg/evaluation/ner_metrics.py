"""NER evaluation metrics using nervaluate."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from erkg.extraction.models import ExtractedEntity, Span

logger = logging.getLogger(__name__)

try:
    from nervaluate import Evaluator
except ImportError:
    Evaluator = None  # type: ignore


@dataclass
class NERMetrics:
    """Container for NER evaluation metrics.

    Attributes:
        strict: Metrics requiring exact boundary and correct type.
        exact: Metrics requiring exact boundary match only.
        partial: Metrics allowing overlapping spans.
        type_match: Metrics for correct entity type regardless of boundary.
        per_entity_type: Breakdown of metrics by entity type.
    """

    strict: Dict[str, float]
    exact: Dict[str, float]
    partial: Dict[str, float]
    type_match: Dict[str, float]
    per_entity_type: Dict[str, Dict[str, Dict[str, float]]]

    @property
    def strict_f1(self) -> float:
        """Get strict F1 score."""
        return self.strict.get("f1", 0.0)

    @property
    def exact_f1(self) -> float:
        """Get exact match F1 score."""
        return self.exact.get("f1", 0.0)

    @property
    def partial_f1(self) -> float:
        """Get partial match F1 score."""
        return self.partial.get("f1", 0.0)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "strict": self.strict,
            "exact": self.exact,
            "partial": self.partial,
            "type_match": self.type_match,
            "per_entity_type": self.per_entity_type,
        }

    def summary(self) -> str:
        """Get a human-readable summary."""
        lines = [
            "NER Metrics Summary:",
            f"  Strict   - P: {self.strict['precision']:.3f}, R: {self.strict['recall']:.3f}, F1: {self.strict['f1']:.3f}",
            f"  Exact    - P: {self.exact['precision']:.3f}, R: {self.exact['recall']:.3f}, F1: {self.exact['f1']:.3f}",
            f"  Partial  - P: {self.partial['precision']:.3f}, R: {self.partial['recall']:.3f}, F1: {self.partial['f1']:.3f}",
        ]
        return "\n".join(lines)


class NERMetricsCalculator:
    """Calculate NER evaluation metrics using nervaluate.

    Provides comprehensive NER evaluation including strict, exact,
    partial, and type-based matching scenarios.

    Example:
        >>> calculator = NERMetricsCalculator(["person", "organization"])
        >>> metrics = calculator.calculate(ground_truth, predictions)
        >>> print(f"F1: {metrics.strict_f1:.3f}")
    """

    def __init__(self, entity_types: List[str]):
        """Initialize the calculator.

        Args:
            entity_types: List of entity type names to evaluate.
        """
        if Evaluator is None:
            raise ImportError(
                "nervaluate is required for NER metrics. Install it with: pip install nervaluate"
            )

        self.entity_types = entity_types

    def entities_to_spans(
        self,
        entities: List[ExtractedEntity],
    ) -> List[Dict[str, Any]]:
        """Convert ExtractedEntity objects to nervaluate span format.

        Args:
            entities: List of extracted entities with spans.

        Returns:
            List of dicts with label, start, end keys.
        """
        spans = []
        for entity in entities:
            if entity.span:
                spans.append(
                    {
                        "label": entity.entity_type,
                        "start": entity.span.start,
                        "end": entity.span.end,
                    }
                )
        return spans

    def annotations_to_entities(
        self,
        annotations: List[Dict[str, Any]],
    ) -> List[ExtractedEntity]:
        """Convert annotation dicts to ExtractedEntity objects.

        Args:
            annotations: List of dicts with label, start, end, and optionally text.

        Returns:
            List of ExtractedEntity objects.
        """
        entities = []
        for ann in annotations:
            entities.append(
                ExtractedEntity(
                    text=ann.get("text", ""),
                    entity_type=ann["label"],
                    span=Span(ann["start"], ann["end"]),
                )
            )
        return entities

    def calculate(
        self,
        true_entities: List[List[ExtractedEntity]],
        pred_entities: List[List[ExtractedEntity]],
    ) -> NERMetrics:
        """Calculate NER metrics comparing true vs predicted entities.

        Args:
            true_entities: Ground truth entities per document.
            pred_entities: Predicted entities per document.

        Returns:
            NERMetrics with precision, recall, F1 for various scenarios.
        """
        # Convert to nervaluate format
        true_spans = [self.entities_to_spans(e) for e in true_entities]
        pred_spans = [self.entities_to_spans(e) for e in pred_entities]

        # Create evaluator (default loader expects list of dicts with label/start/end)
        evaluator = Evaluator(
            true_spans,
            pred_spans,
            tags=self.entity_types,
        )

        # Get results - new API returns dict with 'overall' and 'entities' keys
        results = evaluator.evaluate()
        overall = results["overall"]
        by_entity = results.get("entities", {})

        return NERMetrics(
            strict=self._extract_prf(overall["strict"]),
            exact=self._extract_prf(overall["exact"]),
            partial=self._extract_prf(overall["partial"]),
            type_match=self._extract_prf(overall["ent_type"]),
            per_entity_type={
                tag: {
                    "strict": self._extract_prf(metrics["strict"]),
                    "exact": self._extract_prf(metrics["exact"]),
                    "partial": self._extract_prf(metrics["partial"]),
                }
                for tag, metrics in by_entity.items()
            },
        )

    def calculate_from_annotations(
        self,
        true_annotations: List[List[Dict[str, Any]]],
        pred_entities: List[List[ExtractedEntity]],
    ) -> NERMetrics:
        """Calculate metrics from raw annotation format.

        Args:
            true_annotations: Ground truth as annotation dicts.
            pred_entities: Predicted ExtractedEntity objects.

        Returns:
            NERMetrics object.
        """
        true_entities = [self.annotations_to_entities(anns) for anns in true_annotations]
        return self.calculate(true_entities, pred_entities)

    def _extract_prf(self, metrics: Any) -> Dict[str, float]:
        """Extract precision, recall, F1 from metrics (EvaluationResult or dict)."""
        # Handle nervaluate EvaluationResult object or dict
        if hasattr(metrics, "precision"):
            # EvaluationResult object
            return {
                "precision": float(metrics.precision),
                "recall": float(metrics.recall),
                "f1": float(metrics.f1),
                "correct": int(metrics.correct),
                "incorrect": int(metrics.incorrect),
                "partial": int(metrics.partial),
                "missed": int(metrics.missed),
                "spurious": int(metrics.spurious),
            }
        else:
            # Dict fallback
            return {
                "precision": float(metrics.get("precision", 0.0)),
                "recall": float(metrics.get("recall", 0.0)),
                "f1": float(metrics.get("f1", 0.0)),
                "correct": int(metrics.get("correct", 0)),
                "incorrect": int(metrics.get("incorrect", 0)),
                "partial": int(metrics.get("partial", 0)),
                "missed": int(metrics.get("missed", 0)),
                "spurious": int(metrics.get("spurious", 0)),
            }


class SimpleNERMetrics:
    """Simple NER metrics without nervaluate dependency.

    Calculates basic precision, recall, and F1 using exact text matching.
    Use this as a fallback when nervaluate is not available.
    """

    @staticmethod
    def calculate(
        true_entities: List[ExtractedEntity],
        pred_entities: List[ExtractedEntity],
    ) -> Dict[str, float]:
        """Calculate simple metrics based on text matching.

        Args:
            true_entities: Ground truth entities.
            pred_entities: Predicted entities.

        Returns:
            Dict with precision, recall, f1.
        """
        true_set = {(e.normalized_text, e.entity_type) for e in true_entities}
        pred_set = {(e.normalized_text, e.entity_type) for e in pred_entities}

        true_positives = len(true_set & pred_set)
        false_positives = len(pred_set - true_set)
        false_negatives = len(true_set - pred_set)

        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }

    @staticmethod
    def calculate_per_type(
        true_entities: List[ExtractedEntity],
        pred_entities: List[ExtractedEntity],
    ) -> Dict[str, Dict[str, float]]:
        """Calculate metrics broken down by entity type.

        Args:
            true_entities: Ground truth entities.
            pred_entities: Predicted entities.

        Returns:
            Dict mapping entity types to their metrics.
        """
        # Get all types
        all_types = {e.entity_type for e in true_entities} | {e.entity_type for e in pred_entities}

        results = {}
        for entity_type in all_types:
            type_true = [e for e in true_entities if e.entity_type == entity_type]
            type_pred = [e for e in pred_entities if e.entity_type == entity_type]
            results[entity_type] = SimpleNERMetrics.calculate(type_true, type_pred)

        return results
