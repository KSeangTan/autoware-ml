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

"""Confident-error rate.

An error the model is unsure about is recoverable, a confident error is what
triggers a hard brake or hides an obstacle. Over the misclassified points
(prediction disagrees with ground truth, no class partitioning), this reports the
fraction made at high confidence, i.e. low predictive entropy. Like the error-cluster rate, the area
comes from an attached lanelet ``RegionFilter``: on the road this is the
confident-phantom rate, whole-scene it characterizes the model overall.
"""

from __future__ import annotations

from dataclasses import dataclass

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy


@dataclass(frozen=True)
class ConfidentErrorStats(PointStats):
    """Misclassified points.

    Attributes:
        errors: Misclassified points.
        confident_errors: The ones of an entropy below the threshold.
    """

    errors: float
    confident_errors: float


class ConfidentErrorRate(PointMetric[ConfidentErrorStats]):
    """Fraction of misclassified points made at high confidence (low entropy)."""

    stats_type = ConfidentErrorStats

    def __init__(
        self,
        entropy_threshold: float = 0.3,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the confidence boundary.

        Args:
            entropy_threshold: Normalized-entropy value in ``[0, 1]`` below which an error
                counts as confident.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.entropy_threshold = float(entropy_threshold)
        if not 0.0 <= self.entropy_threshold <= 1.0:
            raise ValueError("entropy_threshold must be in [0, 1], the entropy is normalized.")

    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> ConfidentErrorStats:
        """Count one frame, see :meth:`PointMetric.count`."""
        wrong = taxonomy.valid_points(frame) & (frame.pred != frame.target)
        return ConfidentErrorStats(
            errors=float(wrong.sum()),
            confident_errors=float((frame.entropy[wrong] < self.entropy_threshold).sum()),
        )

    def report(self, stats: ConfidentErrorStats, taxonomy: PointTaxonomy) -> MetricReport:
        """Report the sums, see :meth:`PointMetric.report`."""
        report = MetricReport()
        report.record(
            "confident_error_rate",
            float(stats.confident_errors / stats.errors) if stats.errors else float("nan"),
        )
        report.record("confident_error_count", float(stats.confident_errors))
        return report
