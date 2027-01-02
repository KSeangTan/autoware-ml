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

"""Neighbourhood-tolerant error rate.

Point-wise ground-truth labels are not perfect, and for driving a handful of
flipped points do not matter as long as the right class is present right there. A
misclassified point counts as an error only when it is wrong *and* the model
predicted its true class on no point within ``radius``, a genuinely wrong region,
not annotation jitter at a class boundary. The tolerance only ever removes errors,
so this rate is always at most the strict error rate, and it equals it at
``radius = 0``.

Reported whole-scene and per class (over points whose ground truth is that
class). Run in a grouped suite (labels folded onto the behaviour taxonomy), the
per-class values become per-group and intra-group confusion counts as correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy
from autoware_ml.metrics.segmentation3d.spatial import tolerant_error_mask


@dataclass(frozen=True)
class TolerantErrorStats(PointStats):
    """Points the neighbourhood does not rescue.

    Attributes:
        points: Scored points per true class.
        errors: Misclassified points without a rescue per true class.
    """

    points: Float64[np.ndarray, " num_classes"]
    errors: Float64[np.ndarray, " num_classes"]


class NeighbourhoodTolerantErrorRate(PointMetric[TolerantErrorStats]):
    """Fraction of valid points that are wrong with no correct-class neighbour."""

    stats_type = TolerantErrorStats

    def __init__(
        self,
        radius: float = 0.2,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the rescue radius.

        Args:
            radius: Neighbourhood radius in meters within which a correct-class prediction
                rescues a wrong point. Zero disables the tolerance.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.radius = float(radius)
        if self.radius < 0.0:
            raise ValueError("radius must be >= 0, zero disables the tolerance.")

    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> TolerantErrorStats:
        """Count one frame, see :meth:`PointMetric.count`."""
        # Scored points are the ones the filter and the ignore index kept, a point is
        # wrong when the neighbourhood rescue still leaves it disagreeing with its target.
        valid = taxonomy.valid_points(frame)
        target = frame.target[valid]
        # The neighbourhood rescue uses every valid point's prediction, so the
        # mask is computed once over the whole frame and then counted per class.
        errors = tolerant_error_mask(frame.coord[valid], frame.pred[valid], target, self.radius)
        num_classes = taxonomy.num_classes
        return TolerantErrorStats(
            points=np.bincount(target, minlength=num_classes).astype(np.float64),
            errors=np.bincount(target[errors], minlength=num_classes).astype(np.float64),
        )

    def report(self, stats: TolerantErrorStats, taxonomy: PointTaxonomy) -> MetricReport:
        """Report the sums, see :meth:`PointMetric.report`."""
        points, errors = stats.points.sum(), stats.errors.sum()
        report = MetricReport()
        report.record("tolerant_error_rate", float(errors / points) if points else float("nan"))
        report.record("tolerant_error_count", float(errors))
        for index in range(taxonomy.num_classes):
            name = taxonomy.class_token(index)
            report.record(
                f"tolerant_error_rate_{name}",
                float(stats.errors[index] / stats.points[index])
                if stats.points[index]
                else float("nan"),
            )
            report.record(f"tolerant_error_count_{name}", float(stats.errors[index]))
        return report
