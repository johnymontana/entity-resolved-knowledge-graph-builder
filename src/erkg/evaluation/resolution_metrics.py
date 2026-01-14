"""Entity resolution evaluation metrics."""

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from erkg.resolution.base import ResolvedEntity


@dataclass
class ResolutionMetrics:
    """Metrics for evaluating entity resolution quality.

    Attributes:
        precision: Fraction of predicted matches that are correct.
        recall: Fraction of true matches that were found.
        f1: Harmonic mean of precision and recall.
        cluster_purity: Average purity of predicted clusters.
        cluster_count: Number of clusters produced.
        merge_rate: Average entities merged per cluster.
        true_positives: Correct match predictions.
        false_positives: Incorrect match predictions.
        false_negatives: Missed matches.
    """

    precision: float
    recall: float
    f1: float
    cluster_purity: float
    cluster_count: int
    merge_rate: float
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "cluster_purity": self.cluster_purity,
            "cluster_count": self.cluster_count,
            "merge_rate": self.merge_rate,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
        }

    def summary(self) -> str:
        """Get human-readable summary."""
        return (
            f"Resolution Metrics:\n"
            f"  Precision: {self.precision:.3f}\n"
            f"  Recall: {self.recall:.3f}\n"
            f"  F1: {self.f1:.3f}\n"
            f"  Cluster Purity: {self.cluster_purity:.3f}\n"
            f"  Clusters: {self.cluster_count}\n"
            f"  Merge Rate: {self.merge_rate:.2f}"
        )


class ResolutionMetricsCalculator:
    """Calculate entity resolution quality metrics.

    Evaluates how well the resolver groups entity mentions compared
    to ground truth clustering.

    Example:
        >>> calculator = ResolutionMetricsCalculator()
        >>> ground_truth = [{"Tim Cook", "Timothy Cook"}, {"Apple", "Apple Inc"}]
        >>> metrics = calculator.calculate(resolved_entities, ground_truth)
    """

    def calculate(
        self,
        resolved: List[ResolvedEntity],
        ground_truth_clusters: List[Set[str]],
    ) -> ResolutionMetrics:
        """Calculate resolution metrics against ground truth.

        Uses pairwise comparison: two mentions should be in the same
        cluster iff they refer to the same entity.

        Args:
            resolved: List of resolved entities from the system.
            ground_truth_clusters: List of sets, each containing entity
                mentions that should be in the same cluster.

        Returns:
            ResolutionMetrics with precision, recall, F1, and cluster metrics.
        """
        # Build predicted clusters from resolved entities
        predicted_clusters = [set(e.aliases) for e in resolved]

        # Get all pairwise decisions
        true_pairs = self._get_pairs(ground_truth_clusters)
        pred_pairs = self._get_pairs(predicted_clusters)

        # Calculate pairwise metrics
        true_positives = len(true_pairs & pred_pairs)
        false_positives = len(pred_pairs - true_pairs)
        false_negatives = len(true_pairs - pred_pairs)

        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 1.0  # No predictions = perfect precision
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 1.0  # No ground truth pairs = perfect recall
        )
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # Calculate cluster purity
        cluster_purity = self._calculate_purity(predicted_clusters, ground_truth_clusters)

        # Calculate merge rate
        total_mentions = sum(len(c) for c in predicted_clusters)
        merge_rate = total_mentions / len(predicted_clusters) if predicted_clusters else 0.0

        return ResolutionMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            cluster_purity=cluster_purity,
            cluster_count=len(predicted_clusters),
            merge_rate=merge_rate,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
        )

    def _get_pairs(
        self,
        clusters: List[Set[str]],
    ) -> Set[Tuple[str, str]]:
        """Get all pairs of mentions that are in the same cluster.

        Returns pairs in sorted order to ensure consistency.
        """
        pairs: Set[Tuple[str, str]] = set()
        for cluster in clusters:
            items = sorted(cluster)
            for i, a in enumerate(items):
                for b in items[i + 1 :]:
                    pairs.add((a, b))
        return pairs

    def _calculate_purity(
        self,
        predicted: List[Set[str]],
        ground_truth: List[Set[str]],
    ) -> float:
        """Calculate average cluster purity.

        Purity measures what fraction of each predicted cluster
        belongs to the dominant ground truth cluster.
        """
        if not predicted:
            return 0.0

        # Build ground truth lookup: mention -> cluster index
        mention_to_cluster: Dict[str, int] = {}
        for i, cluster in enumerate(ground_truth):
            for mention in cluster:
                mention_to_cluster[mention] = i

        purities = []
        for pred_cluster in predicted:
            if not pred_cluster:
                continue

            # Count mentions by ground truth cluster
            cluster_counts: Dict[int, int] = {}
            unmatched = 0

            for mention in pred_cluster:
                gt_cluster = mention_to_cluster.get(mention, -1)
                if gt_cluster == -1:
                    unmatched += 1
                else:
                    cluster_counts[gt_cluster] = cluster_counts.get(gt_cluster, 0) + 1

            # Purity is fraction belonging to majority ground truth cluster
            if cluster_counts:
                max_count = max(cluster_counts.values())
                purity = max_count / len(pred_cluster)
            else:
                # No matches to ground truth
                purity = 0.0 if len(pred_cluster) > 1 else 1.0

            purities.append(purity)

        return sum(purities) / len(purities) if purities else 0.0

    def calculate_from_labels(
        self,
        mentions: List[str],
        predicted_labels: List[int],
        ground_truth_labels: List[int],
    ) -> ResolutionMetrics:
        """Calculate metrics from cluster label assignments.

        Alternative interface using numeric cluster IDs instead of sets.

        Args:
            mentions: List of mention strings.
            predicted_labels: Cluster ID for each mention (predicted).
            ground_truth_labels: Cluster ID for each mention (ground truth).

        Returns:
            ResolutionMetrics object.
        """
        # Convert to cluster sets
        pred_clusters: Dict[int, Set[str]] = {}
        gt_clusters: Dict[int, Set[str]] = {}

        for mention, pred_label, gt_label in zip(mentions, predicted_labels, ground_truth_labels):
            if pred_label not in pred_clusters:
                pred_clusters[pred_label] = set()
            pred_clusters[pred_label].add(mention)

            if gt_label not in gt_clusters:
                gt_clusters[gt_label] = set()
            gt_clusters[gt_label].add(mention)

        return self.calculate(
            # Create dummy ResolvedEntity objects for the interface
            [
                ResolvedEntity(
                    canonical_name=next(iter(cluster)),
                    entity_type="unknown",
                    aliases=cluster,
                    mention_count=len(cluster),
                    confidence=1.0,
                    source_entities=[],
                )
                for cluster in pred_clusters.values()
            ],
            list(gt_clusters.values()),
        )


class ClusteringMetrics:
    """Additional clustering metrics for entity resolution evaluation."""

    @staticmethod
    def rand_index(
        predicted_labels: List[int],
        ground_truth_labels: List[int],
    ) -> float:
        """Calculate Rand Index for clustering agreement.

        Measures the percentage of pairs that are either in the same
        cluster in both or different clusters in both.
        """
        n = len(predicted_labels)
        if n < 2:
            return 1.0

        agreements = 0
        total_pairs = 0

        for i in range(n):
            for j in range(i + 1, n):
                pred_same = predicted_labels[i] == predicted_labels[j]
                gt_same = ground_truth_labels[i] == ground_truth_labels[j]

                if pred_same == gt_same:
                    agreements += 1
                total_pairs += 1

        return agreements / total_pairs if total_pairs > 0 else 1.0

    @staticmethod
    def normalized_mutual_information(
        predicted_labels: List[int],
        ground_truth_labels: List[int],
    ) -> float:
        """Calculate Normalized Mutual Information (NMI).

        Requires scikit-learn for computation.
        """
        try:
            from sklearn.metrics import normalized_mutual_info_score

            return float(normalized_mutual_info_score(ground_truth_labels, predicted_labels))
        except ImportError:
            # Fallback to simple implementation
            return ClusteringMetrics.rand_index(predicted_labels, ground_truth_labels)

    @staticmethod
    def adjusted_rand_index(
        predicted_labels: List[int],
        ground_truth_labels: List[int],
    ) -> float:
        """Calculate Adjusted Rand Index.

        Rand Index adjusted for chance.
        """
        try:
            from sklearn.metrics import adjusted_rand_score

            return float(adjusted_rand_score(ground_truth_labels, predicted_labels))
        except ImportError:
            # Fallback
            return ClusteringMetrics.rand_index(predicted_labels, ground_truth_labels)
