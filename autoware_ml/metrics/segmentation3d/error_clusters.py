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

"""Misclassification rate and error clusters.

An error is simply a point whose predicted class disagrees with the ground
truth. The *area* that makes an error dangerous (the road) is not this metric's
concern: attach a lanelet ``RegionFilter`` and the same metric reports errors on
the road, in the corridor, or whole-scene.

Besides the point rate, nearby error points are merged into spatial clusters
and each cluster counts as one phantom regardless of size: one stray point
and a ten-point blob both cause a single emergency stop, so they carry the same
penalty.

Reported whole-scene and per class (over points whose ground truth is that
class). Run in a grouped suite the per-class values become per-group with
intra-group confusion counted as correct, e.g. error clusters on
``grouped_flat_surface`` are phantom obstacles on the drivable area.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy
from autoware_ml.metrics.segmentation3d.spatial import cluster_counts


@dataclass(frozen=True)
class ErrorClusterStats(PointStats):
    """Misclassified points and their clusters.

    Attributes:
        frames: Frames with a scored point.
        points: Scored points per true class.
        errors: Misclassified points per true class.
        clusters: Error clusters among the points of every class.
        class_clusters: Error clusters among the points of one true class.
    """

    frames: float
    points: Float64[np.ndarray, " num_classes"]
    errors: Float64[np.ndarray, " num_classes"]
    clusters: float
    class_clusters: Float64[np.ndarray, " num_classes"]


class ErrorClusters(PointMetric[ErrorClusterStats]):
    """Misclassified-point rate plus the count of error clusters.

    The linking radius is fixed, so the cluster count is range dependent: the same
    phantom splits into more clusters the further out it sits, where the points that
    form it are further apart. Compare counts within a range bucket, not across them.
    """

    stats_type = ErrorClusterStats

    def __init__(
        self,
        cluster_radius: float = 0.5,
        min_cluster_points: int = 1,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the clustering parameters.

        Args:
            cluster_radius: Neighbour distance in meters merging error points into one
                cluster. Fixed, so see the class docstring on comparing across ranges.
            min_cluster_points: Smallest error cluster that counts.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.cluster_radius = float(cluster_radius)
        # Default 1: every error cluster counts once regardless of size. Raise it
        # only to deliberately ignore very small phantoms.
        self.min_cluster_points = int(min_cluster_points)
        if self.cluster_radius <= 0.0:
            raise ValueError("cluster_radius must be > 0.")
        if self.min_cluster_points < 1:
            raise ValueError("min_cluster_points must be >= 1.")

    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> ErrorClusterStats:
        """Count one frame, see :meth:`PointMetric.count`."""
        # Scored points are the ones the filter and the ignore index kept, a point is
        # wrong when its predicted class differs from its target.
        num_classes = taxonomy.num_classes
        valid = taxonomy.valid_points(frame)
        wrong = valid & (frame.pred != frame.target)
        # One neighbour search serves the whole-scene count and every class's.
        clusters, class_clusters = cluster_counts(
            frame.coord[wrong],
            frame.target[wrong],
            num_classes,
            self.cluster_radius,
            self.min_cluster_points,
        )
        return ErrorClusterStats(
            frames=float(valid.any()),
            points=np.bincount(frame.target[valid], minlength=num_classes).astype(np.float64),
            errors=np.bincount(frame.target[wrong], minlength=num_classes).astype(np.float64),
            clusters=float(clusters),
            class_clusters=class_clusters.astype(np.float64),
        )

    def report(self, stats: ErrorClusterStats, taxonomy: PointTaxonomy) -> MetricReport:
        """Report the sums, see :meth:`PointMetric.report`."""
        points, clusters = stats.points.sum(), float(stats.clusters)
        report = MetricReport()
        report.record("error_rate", float(stats.errors.sum() / points) if points else float("nan"))
        report.record("error_cluster_count", clusters)
        report.record(
            "error_clusters_per_frame",
            float(clusters / stats.frames) if stats.frames else float("nan"),
        )
        for index in range(taxonomy.num_classes):
            name = taxonomy.class_token(index)
            report.record(
                f"error_rate_{name}",
                float(stats.errors[index] / stats.points[index])
                if stats.points[index]
                else float("nan"),
            )
            report.record(f"error_cluster_count_{name}", float(stats.class_clusters[index]))
        return report
