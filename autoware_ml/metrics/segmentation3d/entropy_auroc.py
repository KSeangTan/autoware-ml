# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Uncertainty usefulness, entropy as an error detector.

Uncertainty is only worth anything if it flags the model's own mistakes. This
measures how well per-point predictive entropy separates correct from
misclassified points, via the AUROC of entropy for the binary "is this point
wrong?" task. 0.5 means the uncertainty is meaningless, higher means it is a
usable error flag. Diagnostic only: it characterizes the uncertainty signal, it
does not rank accuracy.

Entropy is normalized to ``[0, 1]``, so the AUROC is computed from two
fixed-width histograms (wrong / correct) accumulated per frame. Memory stays
O(num_bins) instead of pooling every point of the test split, and the tie-aware
closed form over the bins quantizes entropy to ``1 / num_bins`` (an error of at
most one bin width in the separation, negligible at the default resolution).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy


def binned_auroc(positive_hist: np.ndarray, negative_hist: np.ndarray) -> float:
    """Tie-aware AUROC of a score for the positive class, from two histograms.

    Treats all values inside one bin as tied (the standard mid-rank convention):
    ``P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg)``.

    Args:
        positive_hist: Score histogram of the positive class.
        negative_hist: Score histogram of the negative class.

    Returns:
        The AUROC estimate in ``[0, 1]``.
    """
    num_positive = float(positive_hist.sum())
    num_negative = float(negative_hist.sum())
    if num_positive == 0.0 or num_negative == 0.0:
        return float("nan")
    negative_below = np.concatenate(([0.0], np.cumsum(negative_hist)[:-1]))
    wins = float(np.sum(positive_hist * negative_below))
    ties = float(np.sum(positive_hist * negative_hist))
    return (wins + 0.5 * ties) / (num_positive * num_negative)


@dataclass(frozen=True)
class EntropyStats(PointStats):
    """Entropy of the misclassified and of the correct points.

    Attributes:
        wrong_histogram: Misclassified points per entropy bin.
        correct_histogram: Correct points per entropy bin.
        wrong_entropy: Entropy summed over the misclassified points.
        correct_entropy: Entropy summed over the correct points.
    """

    wrong_histogram: Float64[np.ndarray, " num_bins"]
    correct_histogram: Float64[np.ndarray, " num_bins"]
    wrong_entropy: float
    correct_entropy: float


class UncertaintyUsefulness(PointMetric[EntropyStats]):
    """AUROC of entropy as a misclassification detector, plus mean entropy split."""

    stats_type = EntropyStats

    def __init__(
        self,
        num_bins: int = 8192,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the histogram resolution.

        Args:
            num_bins: Number of fixed-width entropy bins the AUROC is computed over.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.num_bins = int(num_bins)
        if self.num_bins < 2:
            raise ValueError("num_bins must be >= 2.")

    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> EntropyStats:
        """Count one frame, see :meth:`PointMetric.count`."""
        valid = taxonomy.valid_points(frame)
        entropy = frame.entropy[valid]
        wrong = frame.pred[valid] != frame.target[valid]
        bins = np.minimum((entropy * self.num_bins).astype(np.int64), self.num_bins - 1)
        return EntropyStats(
            wrong_histogram=np.bincount(bins[wrong], minlength=self.num_bins).astype(np.float64),
            correct_histogram=np.bincount(bins[~wrong], minlength=self.num_bins).astype(np.float64),
            wrong_entropy=float(entropy[wrong].sum(dtype=np.float64)),
            correct_entropy=float(entropy[~wrong].sum(dtype=np.float64)),
        )

    def report(self, stats: EntropyStats, taxonomy: PointTaxonomy) -> MetricReport:
        """Report the sums, see :meth:`PointMetric.report`."""
        wrong, correct = stats.wrong_histogram.sum(), stats.correct_histogram.sum()
        # Every key is always present, a bucket without errors reports NaN rather
        # than a key that comes and goes between epochs.
        report = MetricReport()
        report.record("entropy_auroc", binned_auroc(stats.wrong_histogram, stats.correct_histogram))
        report.record(
            "mean_entropy_wrong", float(stats.wrong_entropy / wrong) if wrong else float("nan")
        )
        report.record(
            "mean_entropy_correct",
            float(stats.correct_entropy / correct) if correct else float("nan"),
        )
        return report
