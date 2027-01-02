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

"""Segmentation calibration error.

A model that says "90% road" should be right about 90% of the time, and confident
wrong predictions are the dangerous ones. Expected Calibration Error bins points by
predicted confidence (max softmax) and sums the gap between confidence and
accuracy. Reported overall and macro-averaged per class, so the dominant road
class does not hide poor calibration on rare classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy


def _ece_from_bins(conf_sum: np.ndarray, correct_sum: np.ndarray, count: np.ndarray) -> float:
    """Expected calibration error from confidence bins.

    The count-weighted sum over the non-empty bins of the gap between accuracy and mean
    confidence, NaN when no bin holds a point.

    Args:
        conf_sum: Confidence summed per bin.
        correct_sum: Correct predictions summed per bin.
        count: Points per bin.

    Returns:
        The expected calibration error.
    """
    total = count.sum()
    if total == 0:
        return float("nan")
    nonempty = count > 0
    accuracy = correct_sum[nonempty] / count[nonempty]
    mean_conf = conf_sum[nonempty] / count[nonempty]
    weight = count[nonempty] / total
    return float(np.sum(weight * np.abs(accuracy - mean_conf)))


@dataclass(frozen=True)
class CalibrationStats(PointStats):
    """Points by predicted class and confidence bin.

    Attributes:
        confidence_sum: Confidence summed per class and bin.
        correct: Correct predictions per class and bin.
        points: Points per class and bin.
    """

    confidence_sum: Float64[np.ndarray, "num_classes num_bins"]
    correct: Float64[np.ndarray, "num_classes num_bins"]
    points: Float64[np.ndarray, "num_classes num_bins"]


class CalibrationError(PointMetric[CalibrationStats]):
    """Expected Calibration Error, overall and macro-averaged per class.

    Standard classwise ECE: the per-class rows bin by the point's **predicted**
    class (the class whose confidence was reported), the overall ECE over all
    points. A class the model never predicts contributes no row.
    """

    stats_type = CalibrationStats

    def __init__(
        self,
        num_bins: int = 15,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the bin count.

        Args:
            num_bins: Number of equal-width confidence bins.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.num_bins = int(num_bins)
        if self.num_bins < 1:
            raise ValueError("num_bins must be >= 1.")

    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> CalibrationStats:
        """Count one frame, see :meth:`PointMetric.count`."""
        valid = taxonomy.valid_points(frame)
        pred, confidence = frame.pred[valid], frame.confidence[valid]
        bins = np.clip((confidence * self.num_bins).astype(np.int64), 0, self.num_bins - 1)
        shape = (taxonomy.num_classes, self.num_bins)
        stats = CalibrationStats(np.zeros(shape), np.zeros(shape), np.zeros(shape))
        np.add.at(stats.confidence_sum, (pred, bins), confidence)
        np.add.at(stats.correct, (pred, bins), pred == frame.target[valid])
        np.add.at(stats.points, (pred, bins), 1.0)
        return stats

    def report(self, stats: CalibrationStats, taxonomy: PointTaxonomy) -> MetricReport:
        """Report the sums, see :meth:`PointMetric.report`."""
        overall = _ece_from_bins(
            stats.confidence_sum.sum(0), stats.correct.sum(0), stats.points.sum(0)
        )
        per_class = [
            _ece_from_bins(stats.confidence_sum[c], stats.correct[c], stats.points[c])
            for c in range(taxonomy.num_classes)
            if stats.points[c].sum() > 0
        ]
        macro = float(np.mean(per_class)) if per_class else float("nan")
        report = MetricReport()
        report.record("ece", overall)
        report.record("ece_macro", macro)
        return report
